// kvflow engine: prefix match, tiered load, tiered store.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/hash.h"
#include "kvflow/io_engine.h"
#include "kvflow/layout.h"
#include "kvflow/metrics.h"
#include "kvflow/page_dir.h"
#include "kvflow/tier.h"
#include "kvflow/trace.h"

namespace kvflow {

class HttpServer;
class SsdTier;
class RemoteTier;

struct EngineConfig {
  std::string ns = "kvflow";
  uint32_t chunk_tokens = 16;

  uint64_t tier_bytes[kNumTiers] = {0, 0, 0, 0};  // 0 disables a tier
  std::string ssd_dir;                            // empty = no persistence

  EvictionPolicy policy = EvictionPolicy::Lru;
  bool write_behind = true;    // slow-tier writes on the IO pipeline
  bool promote_on_hit = true;  // copy a slow-tier hit into faster tiers
  bool async_load = true;      // restore pages through the IO pipeline

  uint32_t trace_capacity = 4096;      // 0 disables tracing
  uint32_t trace_sample_every = 1;     // sample page_hit/page_miss/io events

  uint32_t io_workers = 0;   // 0 = auto
  uint32_t queue_depth = 256;
  bool o_direct = true;
  bool hugepage = true;
  bool pin_memory = false;
  bool use_gds = false;
  bool use_rdma = false;

  // Emulation: throttle every tier to a plausible device speed so a mock run
  // produces traces and latency numbers shaped like real hardware.
  bool simulate = false;
  uint64_t sim_bw_mbps[kNumTiers] = {24000, 12000, 3200, 1000};
  uint64_t sim_latency_us = 0;

  std::string web_root;  // directory served at "/" by the dashboard server
};

struct LookupResult {
  uint32_t matched_pages = 0;
  uint32_t matched_tokens = 0;
  uint32_t total_pages = 0;
  uint32_t has_tail = 0;
  uint32_t tier_mask = 0;           // union of tiers holding matched pages
  std::vector<Key128> keys;         // matched page keys, root first
  std::vector<uint8_t> source_tier; // fastest tier per matched page
};

class KvFlow {
 public:
  static std::unique_ptr<KvFlow> Create(const EngineConfig& cfg, Status* st);
  ~KvFlow();

  KvFlow(const KvFlow&) = delete;
  KvFlow& operator=(const KvFlow&) = delete;

  // Geometry must be known before pages can be stored.
  Status SetLayout(const KvLayout& layout);
  const KvLayout& layout() const { return layout_; }
  uint64_t page_bytes() const { return layout_.page_bytes(); }

  // Match the longest cached prefix. Lock-free on the hot path.
  LookupResult Lookup(std::span<const uint32_t> tokens, std::string_view req);

  // Restore matched pages [skip_pages, matched_pages) into the blocks named by
  // `slot_mapping`. The key chain is always derived from token 0, so skipping
  // is what lets a caller with some tokens already computed locally load only
  // the remaining prefix without rewriting its blocks.
  Status LoadPaged(const PagedView& view, std::span<const uint32_t> tokens,
                   const int64_t* slot_mapping, std::string_view req,
                   uint32_t skip_pages = 0);
  // Same, asynchronous. Returns a handle for Wait(), or a negative value.
  int64_t SubmitLoadPaged(const PagedView& view, std::span<const uint32_t> tokens,
                          const int64_t* slot_mapping, std::string_view req,
                          uint32_t skip_pages = 0);
  Status Wait(int64_t handle);

  // Publish pages [skip_pages, total_pages) from the blocks named by
  // `slot_mapping`. Slow tiers are written behind the request when
  // write_behind is set.
  Status StorePaged(const PagedView& view, std::span<const uint32_t> tokens,
                    const int64_t* slot_mapping, uint32_t skip_pages, std::string_view req);

  // Contiguous-page API for engines that already hold a page in one buffer.
  Status PutPage(std::span<const uint32_t> tokens, uint32_t page_index, const void* data,
                 size_t len, std::string_view req);
  Status GetPage(std::span<const uint32_t> tokens, uint32_t page_index, void* out, size_t len,
                 std::string_view req);

  // Waits for every write-behind operation to land.
  void Flush();

  std::string MetricsJson() const;
  std::string TraceJson(uint64_t since, uint32_t limit) const;
  std::string TreeJson(uint32_t max_nodes) const;
  std::string SnapshotJson() const;

  Status StartHttp(const std::string& host, int port);
  void StopHttp();
  // The port the dashboard is listening on, which resolves port 0.
  int HttpPort() const;

  const IoInfo& io_info() const { return io_info_; }
  Metrics& metrics() { return metrics_; }
  const EngineConfig& config() const { return cfg_; }
  uint64_t recovered_records() const { return recovered_records_; }
  // True when the SSD tier held records written under a different KV layout.
  // Their bytes mean something else now, so they are left on disk and ignored
  // instead of being served as if they were this layout's pages.
  bool recovery_skipped_layout() const { return recovery_skipped_layout_; }

 private:
  // One in-flight restore. The pages are read into staging buffers while the
  // request thread is free; Wait() scatters them into the engine's blocks.
  struct LoadTask {
    std::atomic<int32_t> pending{0};
    std::atomic<int32_t> status{0};
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;

    PagedView view;
    std::vector<uint64_t> blocks;
    std::vector<PageRef> refs;
    std::vector<uint8_t*> staging;
    std::string req;
    uint64_t start_ns = 0;
    uint32_t matched_pages = 0;
    uint64_t bytes = 0;
    uint32_t tier_pages[kNumTiers] = {0, 0, 0, 0};
    std::vector<uint8_t> source_tier;
  };

  struct StagingPool;

  KvFlow() = default;

  struct LoadOp;
  struct WriteOp;

  Status Init();
  Status BuildTiers();
  void RecoverFromDisk();
  Status BeginLoad(const PagedView& view, std::span<const uint32_t> tokens,
                   const int64_t* slot_mapping, std::string_view req, uint32_t skip_pages,
                   std::shared_ptr<LoadTask>* out);
  uint32_t EnabledMask() const { return enabled_mask_; }
  int FastestTier(uint32_t mask) const;
  void ScatterPage(const PagedView& view, const uint64_t* blocks, const uint8_t* page);
  void GatherPage(const PagedView& view, const uint64_t* blocks, uint8_t* page);
  Status StoreOnePage(const Key128& key, const Key128& parent, const uint8_t* page,
                      std::string_view req, uint32_t page_index, uint32_t total_pages,
                      uint32_t* tier_pages);
  void MaybePromote(const PageRef& ref, const uint8_t* page, std::string_view req);
  Status StartLoad(const std::shared_ptr<LoadTask>& task);
  void FinishLoad(const std::shared_ptr<LoadTask>& task);
  static void OnLoadDone(void* ctx, int status);
  static void OnWriteDone(void* ctx, int status);
  void EmitIoTrace(TierKind tier, bool write, uint64_t bytes, uint64_t start_ns);
  uint8_t* AcquireStaging();
  void ReleaseStaging(uint8_t* buf);
  void RecordLatency(LatencyHist* h, uint64_t start_ns);
  void EmitTrace(TraceEvent ev);
  void EmitTraceSampled(TraceEvent ev);
  void EmitEvictions(const std::vector<PageRef>& evicted);
  void CopyBlock(void* dst, const void* src, size_t n) const;
  int64_t RegisterTask(std::shared_ptr<LoadTask> task);
  std::shared_ptr<LoadTask> LookupTask(int64_t handle);

  EngineConfig cfg_;
  KvLayout layout_;
  bool layout_set_ = false;
  uint64_t start_ns_ = 0;
  NamespaceHash ns_hash_;
  uint32_t enabled_mask_ = 0;

  std::unique_ptr<IoEngine> io_;
  std::unique_ptr<Tier> tiers_[kNumTiers];
  SsdTier* ssd_ = nullptr;
  RemoteTier* remote_ = nullptr;
  std::unique_ptr<PageDirectory> dir_;
  std::unique_ptr<TraceRing> trace_;
  Metrics metrics_;
  IoInfo io_info_;
  MemoryInfo mem_info_;
  uint64_t recovered_records_ = 0;
  bool recovery_skipped_layout_ = false;
  std::string ssd_dir_path_;

  std::unique_ptr<StagingPool> staging_;
  std::unique_ptr<HttpServer> http_;

  std::mutex layout_mu_;
  std::mutex task_mu_;
  std::unordered_map<int64_t, std::shared_ptr<LoadTask>> tasks_;
  int64_t next_task_ = 1;
};

}  // namespace kvflow
