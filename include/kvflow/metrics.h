// Counters, latency histograms and their JSON snapshot.
#pragma once

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/tier.h"

namespace kvflow {

// Log-linear histogram over microseconds: 16 exact buckets below 16 us and 8
// sub-buckets per power of two above it. Recording is a single atomic add, so
// it is safe on every hot path and costs nothing when nobody reads it.
struct LatencyHist {
  static constexpr int kBuckets = 256;

  LatencyHist();
  void Record(uint64_t us);
  struct Summary {
    uint64_t count = 0;
    uint64_t p50 = 0;
    uint64_t p90 = 0;
    uint64_t p99 = 0;
    uint64_t max = 0;
  };
  Summary Summarize() const;

  static int BucketOf(uint64_t us);
  static uint64_t BucketUpper(int bucket);

  std::atomic<uint64_t> buckets[kBuckets];
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> max{0};
};

struct TierCounters {
  std::atomic<uint64_t> hits{0};
  std::atomic<uint64_t> misses{0};
  std::atomic<uint64_t> evictions{0};
  std::atomic<uint64_t> promote_in{0};
  std::atomic<uint64_t> promote_out{0};
  std::atomic<uint64_t> writes{0};
  std::atomic<uint64_t> read_bytes{0};
  std::atomic<uint64_t> write_bytes{0};
  LatencyHist latency;
};

struct IoInfo {
  std::string engine = "none";
  bool uring_available = false;
  bool uring_enabled = false;
  bool registered_buffers = false;
  bool fixed_files = false;
  bool o_direct = false;
  bool gds_available = false;
  bool gds_enabled = false;
  bool rdma_available = false;
  std::string rdma_mode = "off";
  uint32_t workers = 0;
  uint32_t queue_depth = 0;
};

struct MemoryInfo {
  bool hugepage_requested = false;
  bool hugepage_active = false;
  uint64_t arena_bytes = 0;
  uint64_t arena_used_bytes = 0;
  uint64_t slab_bytes = 0;
  uint32_t slots_total = 0;
  uint32_t slots_used = 0;
  bool mlocked = false;
  uint64_t free_list_reuse = 0;
};

struct TreeStats {
  uint64_t pages = 0;
  uint64_t leaves = 0;
  uint64_t max_depth = 0;
  uint64_t roots = 0;
  double avg_depth = 0;
  uint64_t residency[kNumTiers] = {0, 0, 0, 0};
};

class Metrics {
 public:
  // Lookup path.
  std::atomic<uint64_t> lookups{0};
  std::atomic<uint64_t> pages_probed{0};
  std::atomic<uint64_t> pages_hit{0};
  std::atomic<uint64_t> pages_miss{0};
  std::atomic<uint64_t> lookup_tokens{0};
  std::atomic<uint64_t> matched_tokens{0};

  // Load / store.
  std::atomic<uint64_t> store_pages{0};
  std::atomic<uint64_t> store_bytes{0};
  std::atomic<uint64_t> load_pages{0};
  std::atomic<uint64_t> load_bytes{0};
  std::atomic<uint64_t> promotions{0};
  std::atomic<uint64_t> evictions{0};
  std::atomic<uint64_t> rejected_no_room{0};
  std::atomic<uint64_t> rejected_missing_parent{0};
  std::atomic<uint64_t> rejected_checksum{0};

  // IO.
  std::atomic<uint64_t> io_read_ops{0};
  std::atomic<uint64_t> io_write_ops{0};
  std::atomic<uint64_t> io_read_bytes{0};
  std::atomic<uint64_t> io_write_bytes{0};
  std::atomic<uint64_t> queue_depth_peak{0};
  std::atomic<uint64_t> pending_writes{0};
  std::atomic<uint64_t> uring_ops{0};
  std::atomic<uint64_t> posix_ops{0};
  std::atomic<uint64_t> gds_ops{0};
  std::atomic<uint64_t> rdma_ops{0};

  LatencyHist lookup_latency;
  LatencyHist load_latency;
  LatencyHist store_latency;
  TierCounters tiers[kNumTiers];

  void ObserveQueueDepth(uint64_t depth);
  void AddPending(int64_t delta);

  // Renders the /api/metrics document. `layout`, `config` and the info structs
  // are supplied by the engine.
  std::string ToJson(uint64_t uptime_ms, const std::string& ns, const std::string& layout_json,
                     const std::string& config_json, const std::string& tiers_json,
                     const IoInfo& io, const MemoryInfo& mem, const TreeStats& tree) const;
};

// JSON fragment helpers shared with the engine.
std::string HistJson(const LatencyHist::Summary& s);
std::string TierCountersJson(const TierCounters& c, const std::string& kind, bool enabled,
                             uint64_t capacity_bytes, uint64_t used_bytes, uint64_t pages);

}  // namespace kvflow
