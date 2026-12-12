#include "kvflow/metrics.h"

#include <algorithm>
#include <cstdio>
#include <sstream>

namespace kvflow {

LatencyHist::LatencyHist() {
  for (int i = 0; i < kBuckets; ++i) buckets[i].store(0, std::memory_order_relaxed);
}

int LatencyHist::BucketOf(uint64_t us) {
  if (us < 16) return static_cast<int>(us);
  int e = 63 - __builtin_clzll(us);  // floor(log2(us)) >= 4
  int mant = static_cast<int>((us >> (e - 3)) & 7);
  int bucket = 16 + (e - 4) * 8 + mant;
  return bucket < kBuckets ? bucket : kBuckets - 1;
}

uint64_t LatencyHist::BucketUpper(int bucket) {
  if (bucket < 16) return static_cast<uint64_t>(bucket) + 1;
  int e = (bucket - 16) / 8 + 4;
  int mant = (bucket - 16) % 8;
  uint64_t hi = (8ull | static_cast<uint64_t>(mant)) << (e - 3);
  return hi;
}

void LatencyHist::Record(uint64_t us) {
  int b = BucketOf(us);
  buckets[b].fetch_add(1, std::memory_order_relaxed);
  count.fetch_add(1, std::memory_order_relaxed);
  uint64_t cur = max.load(std::memory_order_relaxed);
  while (us > cur && !max.compare_exchange_weak(cur, us, std::memory_order_relaxed)) {
  }
}

LatencyHist::Summary LatencyHist::Summarize() const {
  Summary s;
  uint64_t total = 0;
  uint64_t snap[kBuckets];
  for (int i = 0; i < kBuckets; ++i) {
    snap[i] = buckets[i].load(std::memory_order_relaxed);
    total += snap[i];
  }
  s.count = total;
  s.max = max.load(std::memory_order_relaxed);
  if (total == 0) return s;

  auto percentile = [&](double q) -> uint64_t {
    uint64_t target = static_cast<uint64_t>(q * static_cast<double>(total));
    if (target == 0) target = 1;
    uint64_t cum = 0;
    for (int i = 0; i < kBuckets; ++i) {
      cum += snap[i];
      if (cum >= target) return BucketUpper(i);
    }
    return s.max;
  };
  s.p50 = percentile(0.50);
  s.p90 = percentile(0.90);
  s.p99 = percentile(0.99);
  return s;
}

void Metrics::ObserveQueueDepth(uint64_t depth) {
  uint64_t cur = queue_depth_peak.load(std::memory_order_relaxed);
  while (depth > cur &&
         !queue_depth_peak.compare_exchange_weak(cur, depth, std::memory_order_relaxed)) {
  }
}

void Metrics::AddPending(int64_t delta) {
  if (delta >= 0) {
    pending_writes.fetch_add(static_cast<uint64_t>(delta), std::memory_order_relaxed);
  } else {
    uint64_t d = static_cast<uint64_t>(-delta);
    uint64_t cur = pending_writes.load(std::memory_order_relaxed);
    while (cur >= d &&
           !pending_writes.compare_exchange_weak(cur, cur - d, std::memory_order_relaxed)) {
    }
  }
}

std::string HistJson(const LatencyHist::Summary& s) {
  std::ostringstream o;
  o << "{\"count\":" << s.count << ",\"p50\":" << s.p50 << ",\"p90\":" << s.p90
    << ",\"p99\":" << s.p99 << ",\"max\":" << s.max << "}";
  return o.str();
}

std::string TierCountersJson(const TierCounters& c, const std::string& kind, bool enabled,
                             uint64_t capacity_bytes, uint64_t used_bytes, uint64_t pages) {
  std::ostringstream o;
  o << "{\"kind\":\"" << kind << "\",\"enabled\":" << (enabled ? "true" : "false")
    << ",\"capacity_bytes\":" << capacity_bytes << ",\"used_bytes\":" << used_bytes
    << ",\"pages\":" << pages << ",\"hits\":" << c.hits.load(std::memory_order_relaxed)
    << ",\"misses\":" << c.misses.load(std::memory_order_relaxed)
    << ",\"evictions\":" << c.evictions.load(std::memory_order_relaxed)
    << ",\"promote_in\":" << c.promote_in.load(std::memory_order_relaxed)
    << ",\"promote_out\":" << c.promote_out.load(std::memory_order_relaxed)
    << ",\"writes\":" << c.writes.load(std::memory_order_relaxed)
    << ",\"read_bytes\":" << c.read_bytes.load(std::memory_order_relaxed)
    << ",\"write_bytes\":" << c.write_bytes.load(std::memory_order_relaxed)
    << ",\"latency_us\":" << HistJson(c.latency.Summarize()) << "}";
  return o.str();
}

std::string Metrics::ToJson(uint64_t uptime_ms, const std::string& ns,
                            const std::string& layout_json, const std::string& config_json,
                            const std::string& tiers_json, const IoInfo& io,
                            const MemoryInfo& mem, const TreeStats& tree) const {
  std::ostringstream o;
  auto v = [](const std::atomic<uint64_t>& a) { return a.load(std::memory_order_relaxed); };

  o << "{\"schema\":1,\"ts_unix_ms\":" << NowUnixMs() << ",\"uptime_ms\":" << uptime_ms
    << ",\"namespace\":\"" << ns << "\",\"layout\":" << layout_json
    << ",\"config\":" << config_json << ",\"counters\":{";
  o << "\"lookups\":" << v(lookups) << ",\"lookup_pages_probed\":" << v(pages_probed)
    << ",\"lookup_pages_hit\":" << v(pages_hit) << ",\"lookup_pages_miss\":" << v(pages_miss)
    << ",\"lookup_tokens\":" << v(lookup_tokens) << ",\"matched_tokens\":" << v(matched_tokens)
    << ",\"store_pages\":" << v(store_pages) << ",\"store_bytes\":" << v(store_bytes)
    << ",\"load_pages\":" << v(load_pages) << ",\"load_bytes\":" << v(load_bytes)
    << ",\"promotions\":" << v(promotions) << ",\"evictions\":" << v(evictions)
    << ",\"rejected_no_room\":" << v(rejected_no_room)
    << ",\"rejected_missing_parent\":" << v(rejected_missing_parent)
    << ",\"rejected_checksum\":" << v(rejected_checksum)
    << ",\"io_read_ops\":" << v(io_read_ops) << ",\"io_write_ops\":" << v(io_write_ops)
    << ",\"io_read_bytes\":" << v(io_read_bytes) << ",\"io_write_bytes\":" << v(io_write_bytes)
    << ",\"queue_depth_peak\":" << v(queue_depth_peak) << ",\"pending_writes\":" << v(pending_writes)
    << "},\"tiers\":" << tiers_json << ",\"latency_us\":{\"lookup\":"
    << HistJson(lookup_latency.Summarize()) << ",\"load\":" << HistJson(load_latency.Summarize())
    << ",\"store\":" << HistJson(store_latency.Summarize()) << "}";

  o << ",\"io\":{\"engine\":\"" << io.engine << "\",\"uring_available\":"
    << (io.uring_available ? "true" : "false") << ",\"uring_enabled\":"
    << (io.uring_enabled ? "true" : "false") << ",\"registered_buffers\":"
    << (io.registered_buffers ? "true" : "false") << ",\"fixed_files\":"
    << (io.fixed_files ? "true" : "false") << ",\"o_direct\":" << (io.o_direct ? "true" : "false")
    << ",\"gds_available\":" << (io.gds_available ? "true" : "false") << ",\"gds_enabled\":"
    << (io.gds_enabled ? "true" : "false") << ",\"rdma_available\":"
    << (io.rdma_available ? "true" : "false") << ",\"rdma_mode\":\"" << io.rdma_mode
    << "\",\"workers\":" << io.workers << ",\"queue_depth\":" << io.queue_depth << "}";

  o << ",\"memory\":{\"hugepage_requested\":" << (mem.hugepage_requested ? "true" : "false")
    << ",\"hugepage_active\":" << (mem.hugepage_active ? "true" : "false")
    << ",\"arena_bytes\":" << mem.arena_bytes << ",\"arena_used_bytes\":" << mem.arena_used_bytes
    << ",\"slab_bytes\":" << mem.slab_bytes << ",\"slots_total\":" << mem.slots_total
    << ",\"slots_used\":" << mem.slots_used << ",\"mlocked\":" << (mem.mlocked ? "true" : "false")
    << ",\"free_list_reuse\":" << mem.free_list_reuse << "}";

  o << ",\"prefix_tree\":{\"pages\":" << tree.pages << ",\"leaves\":" << tree.leaves
    << ",\"max_depth\":" << tree.max_depth << ",\"roots\":" << tree.roots
    << ",\"avg_depth\":" << tree.avg_depth << ",\"tier_residency\":{\"gpu\":"
    << tree.residency[0] << ",\"host\":" << tree.residency[1] << ",\"ssd\":" << tree.residency[2]
    << ",\"remote\":" << tree.residency[3] << "}}}";
  return o.str();
}

}  // namespace kvflow
