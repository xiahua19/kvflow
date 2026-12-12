// Event trace.
//
// Events are fixed-size records written into a sequence-numbered circular
// buffer. Producers claim an index with one atomic add and publish the record
// by storing its sequence number last, so a reader either sees a complete
// record or skips it; nothing is ever locked. The buffer keeps the newest
// `capacity` events, which is what a dashboard polling `/api/trace` wants.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "kvflow/common.h"

namespace kvflow {

enum class TraceType : uint32_t {
  Lookup = 0,
  PageHit = 1,
  PageMiss = 2,
  Load = 3,
  Store = 4,
  Promote = 5,
  Evict = 6,
  Reject = 7,
  Io = 8,
  Flush = 9,
  Error = 10,
};

const char* TraceTypeName(TraceType t);

struct TraceEvent {
  uint64_t seq = 0;
  uint64_t ts_us = 0;
  uint32_t type = 0;
  uint32_t lat_us = 0;
  uint64_t bytes = 0;
  uint32_t a = 0;  // tokens / pages / page index, depending on type
  uint32_t b = 0;
  uint32_t c = 0;
  uint32_t d = 0;
  uint8_t tier = 0;
  uint8_t tier_from = 0;
  uint8_t tier_to = 0;
  uint8_t flags = 0;
  char req[24] = {0};
  char key[20] = {0};   // 16 hex characters
  char text[64] = {0};  // tier summary, engine name or error detail
};

class TraceRing {
 public:
  TraceRing(uint32_t capacity, uint32_t sample_every, uint64_t start_ns);
  ~TraceRing();

  bool enabled() const { return capacity_ != 0; }

  // Claims a sequence number and fills `ev.seq` / `ev.ts_us`.
  void Emit(TraceEvent& ev);
  // Emits only every `sample_every`-th call for high-volume event types.
  void EmitSampled(TraceEvent& ev);

  uint64_t LastSeq() const { return cursor_.load(std::memory_order_acquire); }
  uint64_t Dropped() const;
  uint32_t capacity() const { return capacity_; }

  // Copies events with seq > since into `out` (oldest first), up to `limit`.
  void Collect(uint64_t since, uint32_t limit, std::vector<TraceEvent>* out) const;

 private:
  uint32_t capacity_ = 0;
  uint32_t sample_every_ = 1;
  uint64_t start_ns_ = 0;
  TraceEvent* slots_ = nullptr;
  // Per-slot publication marker: 0 while a writer is filling the slot,
  // otherwise the sequence number of the record it holds.
  std::atomic<uint64_t>* published_ = nullptr;
  std::atomic<uint64_t> cursor_{0};
  std::atomic<uint64_t> sample_counter_{0};
};

std::string TraceEventsJson(const std::vector<TraceEvent>& events, uint64_t last_seq,
                            uint64_t dropped);

}  // namespace kvflow
