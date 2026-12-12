#include "kvflow/trace.h"

#include <cstdio>
#include <cstring>
#include <sstream>

#include "kvflow/tier.h"

namespace kvflow {

const char* TraceTypeName(TraceType t) {
  switch (t) {
    case TraceType::Lookup: return "lookup";
    case TraceType::PageHit: return "page_hit";
    case TraceType::PageMiss: return "page_miss";
    case TraceType::Load: return "load";
    case TraceType::Store: return "store";
    case TraceType::Promote: return "promote";
    case TraceType::Evict: return "evict";
    case TraceType::Reject: return "reject";
    case TraceType::Io: return "io";
    case TraceType::Flush: return "flush";
    case TraceType::Error: return "error";
  }
  return "unknown";
}

TraceRing::TraceRing(uint32_t capacity, uint32_t sample_every, uint64_t start_ns)
    : capacity_(capacity), sample_every_(sample_every == 0 ? 1 : sample_every), start_ns_(start_ns) {
  if (capacity_ != 0) {
    slots_ = new TraceEvent[capacity_];
    published_ = new std::atomic<uint64_t>[capacity_];
    for (uint32_t i = 0; i < capacity_; ++i) {
      published_[i].store(0, std::memory_order_relaxed);
    }
  }
}

TraceRing::~TraceRing() {
  delete[] slots_;
  delete[] published_;
}

void TraceRing::Emit(TraceEvent& ev) {
  if (capacity_ == 0) return;
  uint64_t idx = cursor_.fetch_add(1, std::memory_order_relaxed);
  uint64_t seq = idx + 1;
  size_t i = static_cast<size_t>(idx % capacity_);
  published_[i].store(0, std::memory_order_release);  // in flight
  ev.seq = seq;
  ev.ts_us = (NowNs() - start_ns_) / 1000;
  slots_[i] = ev;
  published_[i].store(seq, std::memory_order_release);
}

void TraceRing::EmitSampled(TraceEvent& ev) {
  if (capacity_ == 0) return;
  uint64_t n = sample_counter_.fetch_add(1, std::memory_order_relaxed);
  if (sample_every_ > 1 && (n % sample_every_) != 0) return;
  Emit(ev);
}

uint64_t TraceRing::Dropped() const {
  uint64_t cursor = cursor_.load(std::memory_order_acquire);
  return cursor > capacity_ ? cursor - capacity_ : 0;
}

void TraceRing::Collect(uint64_t since, uint32_t limit, std::vector<TraceEvent>* out) const {
  out->clear();
  if (capacity_ == 0) return;
  uint64_t last = cursor_.load(std::memory_order_acquire);
  if (last == 0 || since >= last) return;

  uint64_t oldest = last > capacity_ ? last - capacity_ + 1 : 1;
  uint64_t from = since + 1;
  if (from < oldest) from = oldest;
  // Newest `limit` events when the caller asks for more than we can return.
  if (last - from + 1 > limit) from = last - limit + 1;

  out->reserve(static_cast<size_t>(last - from + 1));
  for (uint64_t seq = from; seq <= last; ++seq) {
    size_t i = static_cast<size_t>((seq - 1) % capacity_);
    if (published_[i].load(std::memory_order_acquire) != seq) continue;
    TraceEvent copy = slots_[i];
    if (published_[i].load(std::memory_order_acquire) != seq) continue;  // wrapped under us
    out->push_back(copy);
  }
}

namespace {

void AppendEscaped(std::ostringstream& o, const char* s) {
  o << '"';
  for (const char* p = s; *p != '\0'; ++p) {
    char c = *p;
    if (c == '"' || c == '\\') {
      o << '\\' << c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      o << ' ';
    } else {
      o << c;
    }
  }
  o << '"';
}

}  // namespace

std::string TraceEventsJson(const std::vector<TraceEvent>& events, uint64_t last_seq,
                            uint64_t dropped) {
  std::ostringstream o;
  o << "{\"schema\":1,\"events\":[";
  for (size_t i = 0; i < events.size(); ++i) {
    const TraceEvent& e = events[i];
    if (i != 0) o << ',';
    TraceType type = static_cast<TraceType>(e.type);
    o << "{\"seq\":" << e.seq << ",\"ts_us\":" << e.ts_us << ",\"type\":\""
      << TraceTypeName(type) << "\"";
    if (e.req[0] != '\0') {
      o << ",\"req\":";
      AppendEscaped(o, e.req);
    }
    switch (type) {
      case TraceType::Lookup:
        o << ",\"tokens\":" << e.a << ",\"pages\":" << e.b << ",\"matched_pages\":" << e.c
          << ",\"matched_tokens\":" << e.d << ",\"lat_us\":" << e.lat_us;
        break;
      case TraceType::PageHit:
        o << ",\"page\":" << e.a << ",\"key\":";
        AppendEscaped(o, e.key);
        o << ",\"tier\":\"" << TierName(static_cast<TierKind>(e.tier)) << "\",\"bytes\":"
          << e.bytes << ",\"lat_us\":" << e.lat_us;
        break;
      case TraceType::PageMiss:
        o << ",\"page\":" << e.a << ",\"key\":";
        AppendEscaped(o, e.key);
        break;
      case TraceType::Load:
      case TraceType::Store:
        o << ",\"pages\":" << e.a << ",\"bytes\":" << e.bytes << ",\"tiers\":";
        AppendEscaped(o, e.text);
        o << ",\"lat_us\":" << e.lat_us << ",\"async\":" << ((e.flags & 1) ? "true" : "false");
        break;
      case TraceType::Promote:
        o << ",\"key\":";
        AppendEscaped(o, e.key);
        o << ",\"from\":\"" << TierName(static_cast<TierKind>(e.tier_from)) << "\",\"to\":\""
          << TierName(static_cast<TierKind>(e.tier_to)) << "\",\"bytes\":" << e.bytes
          << ",\"lat_us\":" << e.lat_us;
        break;
      case TraceType::Evict:
      case TraceType::Reject:
        o << ",\"key\":";
        AppendEscaped(o, e.key);
        o << ",\"tier\":\"" << TierName(static_cast<TierKind>(e.tier)) << "\",\"reason\":";
        AppendEscaped(o, e.text);
        o << ",\"bytes\":" << e.bytes;
        break;
      case TraceType::Io:
        o << ",\"op\":\"" << (e.flags & 1 ? "write" : "read") << "\",\"tier\":\""
          << TierName(static_cast<TierKind>(e.tier)) << "\",\"bytes\":" << e.bytes
          << ",\"lat_us\":" << e.lat_us << ",\"engine\":";
        AppendEscaped(o, e.text);
        break;
      case TraceType::Flush:
        o << ",\"pending\":" << e.a << ",\"lat_us\":" << e.lat_us;
        break;
      case TraceType::Error:
        o << ",\"what\":";
        AppendEscaped(o, e.text);
        o << ",\"key\":";
        AppendEscaped(o, e.key);
        o << ",\"detail\":";
        AppendEscaped(o, e.req);
        break;
    }
    o << '}';
  }
  o << "],\"last_seq\":" << last_seq << ",\"dropped\":" << dropped << "}";
  return o.str();
}

}  // namespace kvflow
