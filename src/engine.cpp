#include "kvflow/engine.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <unordered_map>

#include "kvflow/arena.h"
#include "kvflow/chunking.h"
#include "kvflow/http_server.h"
#include "kvflow/tier_memory.h"
#include "kvflow/tier_remote.h"
#include "kvflow/tier_ssd.h"

#ifdef KVFLOW_WITH_CUDA
#include <cuda_runtime.h>
#endif

namespace kvflow {
namespace {

struct KeyHash {
  size_t operator()(const Key128& k) const {
    return static_cast<size_t>(k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull));
  }
};

void SetReq(TraceEvent& ev, std::string_view req) {
  if (req.empty()) return;
  size_t n = std::min(req.size(), sizeof(ev.req) - 1);
  std::memcpy(ev.req, req.data(), n);
  ev.req[n] = '\0';
}

void SetKey(TraceEvent& ev, const Key128& key) {
  std::string s = KeyShort(key);
  std::memcpy(ev.key, s.data(), std::min(s.size(), sizeof(ev.key) - 1));
  ev.key[sizeof(ev.key) - 1] = '\0';
}

void SetText(TraceEvent& ev, const std::string& s) {
  size_t n = std::min(s.size(), sizeof(ev.text) - 1);
  std::memcpy(ev.text, s.data(), n);
  ev.text[n] = '\0';
}

std::string TierSummary(const uint32_t* pages) {
  std::string out;
  for (int t = 0; t < kNumTiers; ++t) {
    if (pages[t] == 0) continue;
    if (!out.empty()) out += ",";
    out += std::string(TierName(static_cast<TierKind>(t))) + ":" + std::to_string(pages[t]);
  }
  return out.empty() ? "none" : out;
}

uint64_t QueryU64(const std::string& query, const char* key, uint64_t fallback) {
  size_t pos = 0;
  while (pos < query.size()) {
    size_t amp = query.find('&', pos);
    if (amp == std::string::npos) amp = query.size();
    std::string pair = query.substr(pos, amp - pos);
    size_t eq = pair.find('=');
    if (eq != std::string::npos && pair.compare(0, eq, key) == 0) {
      uint64_t v = 0;
      bool any = false;
      for (size_t i = eq + 1; i < pair.size(); ++i) {
        char c = pair[i];
        if (c < '0' || c > '9') break;
        v = v * 10 + static_cast<uint64_t>(c - '0');
        any = true;
      }
      return any ? v : fallback;
    }
    pos = amp + 1;
  }
  return fallback;
}

// Token ids for /api/lookup arrive as "tokens=1,2,3" in the query string.
std::vector<uint32_t> QueryTokens(const std::string& query, size_t max_tokens) {
  std::vector<uint32_t> out;
  size_t pos = 0;
  while (pos < query.size()) {
    size_t amp = query.find('&', pos);
    if (amp == std::string::npos) amp = query.size();
    std::string pair = query.substr(pos, amp - pos);
    size_t eq = pair.find('=');
    if (eq != std::string::npos && pair.compare(0, eq, "tokens") == 0) {
      size_t i = eq + 1;
      while (i < pair.size() && out.size() < max_tokens) {
        uint64_t v = 0;
        bool any = false;
        while (i < pair.size() && pair[i] >= '0' && pair[i] <= '9') {
          v = v * 10 + static_cast<uint64_t>(pair[i] - '0');
          if (v > UINT32_MAX) break;
          ++i;
          any = true;
        }
        if (any && v <= UINT32_MAX) out.push_back(static_cast<uint32_t>(v));
        if (i < pair.size() && pair[i] == ',') ++i;
        else break;
      }
      return out;
    }
    pos = amp + 1;
  }
  return out;
}

// "tokens_b64=" carries big-endian uint32 token ids as URL-safe base64 (the
// same packed representation LMCache hashes). HttpServer::UrlDecode turns '+'
// into a space, so the URL-safe alphabet ('-' and '_') is required.
int Base64UrlDigit(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '-') return 62;
  if (c == '_') return 63;
  return -1;
}

bool QueryPackedTokens(const std::string& query, size_t max_tokens,
                       std::vector<uint32_t>* out) {
  size_t pos = 0;
  while (pos < query.size()) {
    size_t amp = query.find('&', pos);
    if (amp == std::string::npos) amp = query.size();
    std::string pair = query.substr(pos, amp - pos);
    size_t eq = pair.find('=');
    if (eq != std::string::npos && pair.compare(0, eq, "tokens_b64") == 0) {
      std::string s = pair.substr(eq + 1);
      std::vector<uint8_t> bytes;
      bytes.reserve(s.size() * 3 / 4);
      uint32_t acc = 0;
      int bits = 0;
      for (char c : s) {
        if (c == '=') break;
        int d = Base64UrlDigit(c);
        if (d < 0) continue;
        acc = (acc << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
          bits -= 8;
          bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
        }
      }
      size_t n = std::min(bytes.size() / 4, max_tokens);
      out->reserve(n);
      for (size_t i = 0; i < n; ++i) {
        const uint8_t* p = bytes.data() + i * 4;
        out->push_back((static_cast<uint32_t>(p[0]) << 24) |
                       (static_cast<uint32_t>(p[1]) << 16) |
                       (static_cast<uint32_t>(p[2]) << 8) |
                       static_cast<uint32_t>(p[3]));
      }
      return true;
    }
    pos = amp + 1;
  }
  return false;
}

std::string SanitizeForPath(const std::string& s) {
  std::string out;
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
        c == '_' || c == '.') {
      out.push_back(c);
    } else {
      out.push_back('_');
    }
  }
  return out.empty() ? std::string("default") : out;
}

// The KV geometry a directory's records were written under. Page bytes are only
// meaningful for the layout that produced them: the same key under a fused and a
// split KV layout has the same page size and entirely different bytes, and the
// record header cannot tell them apart.
std::string LayoutFingerprint(const KvLayout& layout) {
  std::ostringstream out;
  out << "kvflow-layout 1 layers=" << layout.num_layers << " heads=" << layout.num_kv_heads
      << " dim=" << layout.head_dim << " block_tokens=" << layout.block_tokens
      << " dtype_bytes=" << layout.dtype_bytes << " kv_split=" << layout.kv_split << "\n";
  return out.str();
}

enum class DirState {
  kFresh,    // nothing on disk yet: ours to claim
  kOwned,    // fingerprint matches this layout
  kForeign,  // another layout's records, or records we cannot attribute
};

// Decided before the SSD tier is created, because creating it writes segments:
// a foreign directory must be left byte-for-byte alone, not merely unread.
DirState InspectSsdDir(const std::string& dir, const std::string& want) {
  DIR* d = opendir(dir.c_str());
  if (d == nullptr) {
    // ENOENT means there is nothing to protect; anything else means the contents
    // cannot be inspected, and a directory that cannot be inspected cannot be
    // trusted to hold this layout's bytes.
    return errno == ENOENT ? DirState::kFresh : DirState::kForeign;
  }
  bool has_records = false;
  while (struct dirent* e = readdir(d)) {
    const std::string name = e->d_name;
    if (name.size() > 4 && name.compare(name.size() - 4, 4, ".kvf") == 0) {
      has_records = true;
      break;
    }
  }
  closedir(d);

  std::string have;
  {
    std::ifstream in(dir + "/layout.fingerprint");
    if (in.good()) std::getline(in, have);
  }
  if (!have.empty()) return have + "\n" == want ? DirState::kOwned : DirState::kForeign;
  // No fingerprint: an empty directory is ours to claim, but records of unknown
  // provenance must not be overwritten or served.
  return has_records ? DirState::kForeign : DirState::kFresh;
}

}  // namespace

// ---------------------------------------------------------------------------
// Staging
// ---------------------------------------------------------------------------

struct KvFlow::StagingPool {
  uint32_t slot_bytes = 0;
  std::mutex mu;
  std::vector<uint8_t*> free_list;
  uint64_t allocated = 0;

  ~StagingPool() {
    for (uint8_t* b : free_list) AlignedFree(b);
  }

  uint8_t* Get() {
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!free_list.empty()) {
        uint8_t* b = free_list.back();
        free_list.pop_back();
        return b;
      }
      allocated++;
    }
    return static_cast<uint8_t*>(AlignedAlloc(4096, slot_bytes));
  }

  void Put(uint8_t* b) {
    std::lock_guard<std::mutex> lock(mu);
    free_list.push_back(b);
  }
};

struct KvFlow::LoadOp {
  KvFlow* self;
  std::shared_ptr<LoadTask> task;
  uint32_t page;
  TierKind tier;
  uint64_t start_ns;
};

struct KvFlow::WriteOp {
  KvFlow* self;
  Key128 key;
  TierKind tier;
  uint64_t loc;
  uint8_t* staging;
  uint64_t start_ns;
  uint64_t bytes;
};

// ---------------------------------------------------------------------------
// Lifecycle
// ---------------------------------------------------------------------------

std::unique_ptr<KvFlow> KvFlow::Create(const EngineConfig& cfg, Status* st) {
  std::unique_ptr<KvFlow> e(new KvFlow());
  e->cfg_ = cfg;
  Status local = e->Init();
  if (!local.ok()) {
    if (st != nullptr) *st = local;
    return nullptr;
  }
  if (st != nullptr) *st = Status::OK();
  return e;
}

KvFlow::~KvFlow() {
  StopHttp();
  Flush();
  {
    std::lock_guard<std::mutex> lock(task_mu_);
    tasks_.clear();
  }
}

Status KvFlow::Init() {
  if (cfg_.chunk_tokens == 0) return Status::Invalid("chunk_tokens must be positive");
  uint64_t budget = 0;
  for (int t = 0; t < kNumTiers; ++t) budget += cfg_.tier_bytes[t];
  if (budget == 0) {
    return Status::Invalid("no tier is enabled; set at least one of the tier byte budgets");
  }
  start_ns_ = NowNs();
  ns_hash_ = HashNamespace(cfg_.ns);
  trace_ = std::make_unique<TraceRing>(cfg_.trace_capacity, cfg_.trace_sample_every, start_ns_);

  std::string why;
  io_info_.uring_available = IoUringProbe(&why);

  IoEngineOptions opt;
  opt.workers = cfg_.io_workers;
  opt.queue_depth = cfg_.queue_depth;
  opt.prefer_uring = true;
  opt.sqpoll = false;
  if (cfg_.simulate) {
    for (int t = 0; t < kNumTiers; ++t) {
      opt.throttle_bw_mbps[t] = cfg_.sim_bw_mbps[t];
      opt.throttle_latency_us[t] = cfg_.sim_latency_us;
    }
  }
  Status st;
  io_ = MakeIoEngine(opt, &st);
  if (io_ == nullptr) return st;
  io_info_.engine = io_->name();
  io_info_.uring_enabled = io_->uring();
  io_info_.workers = io_->workers();
  io_info_.queue_depth = io_->queue_depth();
  io_info_.gds_available = GdsAvailable();
  io_info_.gds_enabled = false;
  io_info_.rdma_available = RdmaAvailable();
  io_info_.rdma_mode = "off";
  mem_info_.hugepage_requested = cfg_.hugepage;

  staging_ = std::make_unique<StagingPool>();
  return Status::OK();
}

Status KvFlow::SetLayout(const KvLayout& layout) {
  std::lock_guard<std::mutex> lock(layout_mu_);
  if (layout_set_) return Status::State("the layout is already set");
  Status st = layout.Validate();
  if (!st.ok()) return st;
  if (layout.block_tokens != cfg_.chunk_tokens) {
    return Status::Layout("chunk_tokens (" + std::to_string(cfg_.chunk_tokens) +
                          ") must equal the engine's block_tokens (" +
                          std::to_string(layout.block_tokens) + ")");
  }
  if (layout.page_bytes() > 0xFFFFFFFFull) {
    return Status::Layout("a page must fit in 4 GiB");
  }
  if (layout.device == 1 && !CudaAvailable()) {
    return Status::Unsupported(
        "device pointers need a CUDA build; use device=0 for the host-memory path");
  }

  layout_ = layout;
  layout_set_ = true;
  staging_->slot_bytes = static_cast<uint32_t>(layout_.page_bytes());

  st = BuildTiers();
  if (!st.ok()) {
    layout_set_ = false;
    return st;
  }
  RecoverFromDisk();
  return Status::OK();
}

Status KvFlow::BuildTiers() {
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  enabled_mask_ = 0;
  recovered_records_ = 0;
  recovery_skipped_layout_ = false;
  ssd_dir_path_.clear();

  auto slots_for = [&](int t) -> uint32_t {
    if (cfg_.tier_bytes[t] == 0) return 0;
    uint64_t n = cfg_.tier_bytes[t] / page_bytes;
    if (n == 0) return 0;
    return static_cast<uint32_t>(std::min<uint64_t>(n, 1u << 22));
  };

  uint32_t sim_workers = cfg_.io_workers == 0 ? 2 : cfg_.io_workers;

  for (int t = 0; t < kNumTiers; ++t) {
    uint32_t slots = slots_for(t);
    if (slots == 0) continue;
    Status st;
    if (t == static_cast<int>(TierKind::Gpu) || t == static_cast<int>(TierKind::Host)) {
      MemoryTierOptions mo;
      mo.kind = static_cast<TierKind>(t);
      mo.slot_bytes = page_bytes;
      mo.slots = slots;
      mo.hugepage = cfg_.hugepage;
      mo.pin = cfg_.pin_memory;
      mo.populate = true;
      mo.device_memory = layout_.device == 1 && t == static_cast<int>(TierKind::Gpu);
      mo.queue_depth = cfg_.queue_depth;
      // Without emulation a memory copy is faster inline than through a queue;
      // with emulation the workers are what lets a restore overlap its pages.
      mo.workers = cfg_.simulate ? std::min<uint32_t>(sim_workers, 4) : 0;
      if (cfg_.simulate) {
        mo.throttle_bw_mbps = cfg_.sim_bw_mbps[t];
        mo.throttle_latency_us = cfg_.sim_latency_us;
      }
      std::unique_ptr<Tier> tier = MakeMemoryTier(mo, &st);
      if (tier == nullptr) return st;
      tiers_[t] = std::move(tier);
    } else if (t == static_cast<int>(TierKind::Ssd)) {
      if (cfg_.ssd_dir.empty()) {
        return Status::Invalid("ssd_bytes is set but ssd_dir is empty");
      }
      const std::string dir = cfg_.ssd_dir + "/" + SanitizeForPath(cfg_.ns);
      const std::string fingerprint = LayoutFingerprint(layout_);
      const DirState state = InspectSsdDir(dir, fingerprint);
      ssd_dir_path_ = dir;
      if (state == DirState::kForeign) {
        // The directory belongs to another layout. Creating the tier would write
        // segments into it, so this layout's pages would land next to that
        // layout's records under identical keys — and the layout that owns the
        // directory would then recover the mixture. Leave the records alone and
        // run without the SSD tier.
        recovery_skipped_layout_ = true;
        continue;
      }
      SsdTierOptions so;
      so.dir = dir;
      so.page_bytes = page_bytes;
      so.slots = slots;
      so.o_direct = cfg_.o_direct;
      so.io = io_.get();
      so.bounce_buffers = std::max<uint32_t>(8, cfg_.queue_depth / 4);
      std::unique_ptr<SsdTier> tier = MakeSsdTier(so, &st);
      if (tier == nullptr) return st;
      ssd_ = tier.get();
      io_info_.o_direct = tier->o_direct();
      tiers_[t] = std::move(tier);
      if (state == DirState::kFresh) {
        // Claim the directory for this layout. A failed write is not fatal: a
        // later run under another layout finds records without a fingerprint and
        // treats the directory as foreign, which is the safe direction.
        std::ofstream out(dir + "/layout.fingerprint", std::ios::trunc);
        if (out.good()) out << fingerprint;
      }
    } else {
      RemoteTierOptions ro;
      ro.name = "/kvflow-" + SanitizeForPath(cfg_.ns);
      ro.page_bytes = page_bytes;
      ro.slots = slots;
      ro.use_rdma = cfg_.use_rdma;
      ro.workers = std::max<uint32_t>(1, std::min<uint32_t>(sim_workers, 8));
      ro.queue_depth = cfg_.queue_depth;
      if (cfg_.simulate) {
        ro.throttle_bw_mbps = cfg_.sim_bw_mbps[t];
        ro.throttle_latency_us = cfg_.sim_latency_us;
      }
      std::unique_ptr<RemoteTier> tier = MakeRemoteTier(ro, &st);
      if (tier == nullptr) return st;
      remote_ = tier.get();
      io_info_.rdma_mode = tier->mode();
      tiers_[t] = std::move(tier);
    }
    enabled_mask_ |= (1u << t);
  }

  if (enabled_mask_ == 0) {
    if (recovery_skipped_layout_) {
      return Status::Layout(
          "the ssd directory " + ssd_dir_path_ +
          " holds records written under a different KV layout and no other tier is enabled; "
          "point ssd_dir elsewhere or clear the directory");
    }
    return Status::Invalid("no tier is enabled; set at least one of the tier byte budgets");
  }

  Tier* raw[kNumTiers] = {nullptr, nullptr, nullptr, nullptr};
  PageDirectory::Options opt;
  opt.page_bytes = page_bytes;
  opt.policy = cfg_.policy;
  opt.start_ns = start_ns_;
  uint64_t total = 0;
  for (int t = 0; t < kNumTiers; ++t) {
    raw[t] = tiers_[t].get();
    opt.tier_cap_pages[t] = tiers_[t] != nullptr ? tiers_[t]->slot_count() : 0;
    total += opt.tier_cap_pages[t];
  }
  opt.max_pages = static_cast<uint32_t>(std::min<uint64_t>(total, 1u << 22));
  dir_ = std::make_unique<PageDirectory>(opt, raw);
  return Status::OK();
}

void KvFlow::RecoverFromDisk() {
  if (ssd_ == nullptr || dir_ == nullptr) return;

  // BuildTiers only creates the tier when the directory is empty or carries this
  // layout's fingerprint, so everything on disk is safe to replay.
  std::vector<SsdRecord> recs;
  Status st = ssd_->Scan(&recs);
  if (!st.ok() || recs.empty()) return;

  // Parents must be inserted before their children, so order the records by
  // depth. The walk is memoised, which keeps it linear even for one very long
  // prompt chain.
  const uint32_t kUnknown = 0xFFFFFFFFu;
  const uint32_t kOrphan = 0xFFFFFFFEu;
  std::unordered_map<Key128, size_t, KeyHash> pos;
  pos.reserve(recs.size() * 2);
  for (size_t i = 0; i < recs.size(); ++i) pos[recs[i].key] = i;

  std::vector<uint32_t> depth(recs.size(), kUnknown);
  std::vector<size_t> path;
  for (size_t i = 0; i < recs.size(); ++i) {
    if (depth[i] != kUnknown) continue;
    path.clear();
    size_t cur = i;
    bool known_base = false;
    uint32_t base = 0;
    bool orphan = false;
    while (true) {
      if (depth[cur] != kUnknown) {
        if (depth[cur] == kOrphan) {
          orphan = true;
        } else {
          base = depth[cur];
          known_base = true;
        }
        break;
      }
      path.push_back(cur);
      const Key128& parent = recs[cur].parent;
      if (parent.IsZero()) break;
      auto it = pos.find(parent);
      if (it == pos.end()) {
        orphan = true;
        break;
      }
      cur = it->second;
      if (path.size() > recs.size()) {
        orphan = true;
        break;
      }
    }
    uint32_t next = orphan ? kOrphan : (known_base ? base + 1 : 0);
    for (size_t k = path.size(); k-- > 0;) {
      depth[path[k]] = next;
      if (!orphan) next++;
    }
  }

  std::vector<size_t> order;
  order.reserve(recs.size());
  for (size_t i = 0; i < recs.size(); ++i) {
    if (depth[i] != kOrphan) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return depth[a] < depth[b]; });

  for (size_t i : order) {
    if (dir_->InsertRecovered(recs[i].key, recs[i].parent, TierKind::Ssd, recs[i].loc,
                              recs[i].tick)) {
      recovered_records_++;
    }
  }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

int KvFlow::FastestTier(uint32_t mask) const {
  for (int t = 0; t < kNumTiers; ++t) {
    if (mask & (1u << t)) return t;
  }
  return -1;
}

uint8_t* KvFlow::AcquireStaging() { return staging_->Get(); }

void KvFlow::ReleaseStaging(uint8_t* buf) {
  if (buf != nullptr) staging_->Put(buf);
}

void KvFlow::RecordLatency(LatencyHist* h, uint64_t start_ns) {
  h->Record((NowNs() - start_ns) / 1000);
}

void KvFlow::EmitTrace(TraceEvent ev) {
  if (trace_ == nullptr || !trace_->enabled()) return;
  trace_->Emit(ev);
}

void KvFlow::EmitTraceSampled(TraceEvent ev) {
  if (trace_ == nullptr || !trace_->enabled()) return;
  trace_->EmitSampled(ev);
}

void KvFlow::EmitIoTrace(TierKind tier, bool write, uint64_t bytes, uint64_t start_ns) {
  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Io);
  ev.tier = static_cast<uint8_t>(tier);
  ev.flags = write ? 1 : 0;
  ev.bytes = bytes;
  ev.lat_us = static_cast<uint32_t>((NowNs() - start_ns) / 1000);
  int t = static_cast<int>(tier);
  if (t == static_cast<int>(TierKind::Ssd) && io_ != nullptr) {
    SetText(ev, io_->name());
  } else {
    SetText(ev, "inline");
  }
  EmitTraceSampled(ev);
}

void KvFlow::EmitEvictions(const std::vector<PageRef>& evicted) {
  for (const PageRef& ref : evicted) {
    int t = FastestTier(ref.tier_mask);
    if (t < 0) continue;
    metrics_.evictions.fetch_add(1, std::memory_order_relaxed);
    metrics_.tiers[t].evictions.fetch_add(1, std::memory_order_relaxed);
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Evict);
    ev.tier = static_cast<uint8_t>(t);
    ev.bytes = ref.size;
    SetKey(ev, ref.key);
    SetText(ev, "capacity");
    EmitTrace(ev);
  }
}

void KvFlow::CopyBlock(void* dst, const void* src, size_t n) const {
#ifdef KVFLOW_WITH_CUDA
  if (layout_.device == 1) {
    cudaMemcpy(dst, src, n, cudaMemcpyDefault);
    return;
  }
#endif
  std::memcpy(dst, src, n);
}

void KvFlow::ScatterPage(const PagedView& view, const uint64_t* blocks, const uint8_t* page) {
  const uint64_t bb = layout_.block_bytes();
  const uint32_t parts = layout_.kv_split ? 2 : 1;
  for (uint32_t l = 0; l < layout_.num_layers; ++l) {
    for (uint32_t kv = 0; kv < parts; ++kv) {
      const uint8_t* src = page + PageOffset(layout_, l, kv);
      CopyBlock(view.BlockPtrMut(l, kv, blocks[0]), src, bb);
    }
  }
}

void KvFlow::GatherPage(const PagedView& view, const uint64_t* blocks, uint8_t* page) {
  const uint64_t bb = layout_.block_bytes();
  const uint32_t parts = layout_.kv_split ? 2 : 1;
  for (uint32_t l = 0; l < layout_.num_layers; ++l) {
    for (uint32_t kv = 0; kv < parts; ++kv) {
      uint8_t* dst = page + PageOffset(layout_, l, kv);
      CopyBlock(dst, view.BlockPtr(l, kv, blocks[0]), bb);
    }
  }
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

LookupResult KvFlow::Lookup(std::span<const uint32_t> tokens, std::string_view req) {
  LookupResult out;
  if (!layout_set_ || dir_ == nullptr) return out;
  const uint64_t start = NowNs();

  KeyChain chain = DeriveChain(tokens, cfg_.chunk_tokens, ns_hash_);
  out.total_pages = static_cast<uint32_t>(chain.total_pages);
  out.has_tail = chain.has_tail() ? 1 : 0;

  metrics_.lookups.fetch_add(1, std::memory_order_relaxed);
  metrics_.lookup_tokens.fetch_add(tokens.size(), std::memory_order_relaxed);

  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  for (size_t i = 0; i < chain.complete_pages; ++i) {
    metrics_.pages_probed.fetch_add(1, std::memory_order_relaxed);
    PageRef ref;
    if (!dir_->Find(chain.keys[i], &ref)) {
      metrics_.pages_miss.fetch_add(1, std::memory_order_relaxed);
      TraceEvent ev;
      ev.type = static_cast<uint32_t>(TraceType::PageMiss);
      ev.a = static_cast<uint32_t>(i);
      SetReq(ev, req);
      SetKey(ev, chain.keys[i]);
      EmitTraceSampled(ev);
      break;
    }

    metrics_.pages_hit.fetch_add(1, std::memory_order_relaxed);
    dir_->TouchSlot(ref.slot);
    int best = FastestTier(ref.tier_mask);
    if (best < 0) break;

    out.keys.push_back(chain.keys[i]);
    out.source_tier.push_back(static_cast<uint8_t>(best));
    out.tier_mask |= ref.tier_mask;
    out.matched_pages++;

    for (int t = 0; t < kNumTiers; ++t) {
      if (!(enabled_mask_ & (1u << t))) continue;
      if (t == best) {
        metrics_.tiers[t].hits.fetch_add(1, std::memory_order_relaxed);
      } else if (t < best && (ref.tier_mask & (1u << t)) == 0) {
        metrics_.tiers[t].misses.fetch_add(1, std::memory_order_relaxed);
      }
    }

    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::PageHit);
    ev.a = static_cast<uint32_t>(i);
    ev.tier = static_cast<uint8_t>(best);
    ev.bytes = page_bytes;
    SetReq(ev, req);
    SetKey(ev, chain.keys[i]);
    EmitTraceSampled(ev);
  }

  out.matched_tokens = out.matched_pages * cfg_.chunk_tokens;
  metrics_.matched_tokens.fetch_add(out.matched_tokens, std::memory_order_relaxed);
  RecordLatency(&metrics_.lookup_latency, start);

  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Lookup);
  ev.a = static_cast<uint32_t>(tokens.size());
  ev.b = static_cast<uint32_t>(chain.complete_pages);
  ev.c = out.matched_pages;
  ev.d = out.matched_tokens;
  ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
  SetReq(ev, req);
  EmitTrace(ev);
  return out;
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------

Status KvFlow::BeginLoad(const PagedView& view, std::span<const uint32_t> tokens,
                         const int64_t* slot_mapping, std::string_view req,
                         uint32_t skip_pages, std::shared_ptr<LoadTask>* out) {
  if (!layout_set_ || dir_ == nullptr) return Status::State("the layout is not set");
  Status st = view.ValidateAgainst(layout_);
  if (!st.ok()) return st;

  KeyChain chain = DeriveChain(tokens, cfg_.chunk_tokens, ns_hash_);
  if (skip_pages > chain.complete_pages) {
    return Status::Layout("skip_pages is beyond the complete pages");
  }
  std::vector<Key128> keys;
  keys.reserve(chain.complete_pages);
  for (size_t i = 0; i < chain.complete_pages; ++i) {
    PageRef ref;
    if (!dir_->Find(chain.keys[i], &ref)) break;
    // Earlier pages may already live in the caller's own cache. Matching still
    // walks from the root so the chain stays intact, but only the tail is
    // pinned and written back.
    if (i >= skip_pages) keys.push_back(chain.keys[i]);
  }

  auto task = std::make_shared<LoadTask>();
  task->view = view;
  task->req = std::string(req);
  task->start_ns = NowNs();
  if (!dir_->PinMany(keys, &task->refs)) {
    return Status::Error(StatusCode::Miss, "a matched page was evicted before it could be pinned");
  }
  task->matched_pages = static_cast<uint32_t>(task->refs.size());

  if (task->matched_pages > 0) {
    task->blocks.resize(task->matched_pages);
    st = PageBlocksFromSlots(view, slot_mapping + static_cast<size_t>(skip_pages) * cfg_.chunk_tokens,
                             static_cast<size_t>(task->matched_pages) * cfg_.chunk_tokens,
                             cfg_.chunk_tokens, task->matched_pages, task->blocks.data());
    if (!st.ok()) {
      dir_->UnpinMany(task->refs);
      return st;
    }
  }

  st = StartLoad(task);
  if (!st.ok()) {
    for (uint8_t* b : task->staging) ReleaseStaging(b);
    dir_->UnpinMany(task->refs);
    return st;
  }
  *out = std::move(task);
  return Status::OK();
}

Status KvFlow::StartLoad(const std::shared_ptr<LoadTask>& task) {
  const uint32_t n = task->matched_pages;
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  task->staging.assign(n, nullptr);
  task->source_tier.assign(n, 0);
  task->bytes = static_cast<uint64_t>(n) * page_bytes;

  std::vector<std::vector<uint32_t>> by_tier(kNumTiers);
  for (uint32_t i = 0; i < n; ++i) {
    PageRef& ref = task->refs[i];
    int t = FastestTier(ref.tier_mask);
    if (t < 0) {
      task->status.store(-1, std::memory_order_release);
      continue;
    }
    task->source_tier[i] = static_cast<uint8_t>(t);
    task->staging[i] = AcquireStaging();
    task->tier_pages[t]++;
    by_tier[t].push_back(i);
  }

  for (int t = 0; t < kNumTiers; ++t) {
    if (by_tier[t].empty()) continue;
    Tier* tier = tiers_[t].get();
    // Host-addressable memory is copied straight away; everything else goes
    // through the IO pipeline so a restore overlaps its pages.
    bool direct = tier->Map(task->refs[by_tier[t][0]].loc[t]) != nullptr && !cfg_.simulate;
    if (direct || !cfg_.async_load) {
      for (uint32_t i : by_tier[t]) {
        uint64_t start = NowNs();
        Status st = tier->Read(task->refs[i].loc[t], task->staging[i], page_bytes);
        if (!st.ok()) {
          task->status.store(-3, std::memory_order_release);
          if (st.code == StatusCode::Checksum) {
            metrics_.rejected_checksum.fetch_add(1, std::memory_order_relaxed);
          }
        } else {
          metrics_.tiers[t].read_bytes.fetch_add(page_bytes, std::memory_order_relaxed);
          metrics_.tiers[t].latency.Record((NowNs() - start) / 1000);
        }
        EmitIoTrace(static_cast<TierKind>(t), false, page_bytes, start);
      }
      continue;
    }

    std::vector<uint64_t> locs;
    std::vector<void*> dsts;
    std::vector<IoDone> dones;
    locs.reserve(by_tier[t].size());
    dsts.reserve(by_tier[t].size());
    dones.reserve(by_tier[t].size());
    for (uint32_t i : by_tier[t]) {
      locs.push_back(task->refs[i].loc[t]);
      dsts.push_back(task->staging[i]);
      LoadOp* op = new LoadOp{this, task, i, static_cast<TierKind>(t), NowNs()};
      task->pending.fetch_add(1, std::memory_order_acq_rel);
      dones.push_back(IoDone{&KvFlow::OnLoadDone, op});
    }
    metrics_.io_read_ops.fetch_add(locs.size(), std::memory_order_relaxed);
    metrics_.io_read_bytes.fetch_add(static_cast<uint64_t>(locs.size()) * page_bytes,
                                     std::memory_order_relaxed);
    metrics_.ObserveQueueDepth(locs.size());
    tier->SubmitReadBatch(locs.data(), dsts.data(), dones.data(), locs.size(), Target::Host);
  }

  if (task->pending.load(std::memory_order_acquire) == 0) {
    std::lock_guard<std::mutex> lock(task->mu);
    task->done = true;
    task->cv.notify_all();
  }
  return Status::OK();
}

void KvFlow::OnLoadDone(void* ctx, int status) {
  LoadOp* op = static_cast<LoadOp*>(ctx);
  KvFlow* self = op->self;
  int t = static_cast<int>(op->tier);
  const uint32_t page_bytes = static_cast<uint32_t>(self->layout_.page_bytes());

  if (status != 0) {
    int expected = 0;
    op->task->status.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
    if (status == kSsdChecksumError) {
      self->metrics_.rejected_checksum.fetch_add(1, std::memory_order_relaxed);
    }
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Error);
    ev.tier = static_cast<uint8_t>(t);
    SetKey(ev, op->task->refs[op->page].key);
    SetText(ev, "restore");
    SetReq(ev, op->task->req);
    self->EmitTrace(ev);
  } else {
    self->metrics_.tiers[t].read_bytes.fetch_add(page_bytes, std::memory_order_relaxed);
    self->metrics_.tiers[t].latency.Record((NowNs() - op->start_ns) / 1000);
  }
  self->EmitIoTrace(op->tier, false, page_bytes, op->start_ns);

  std::shared_ptr<LoadTask> task = op->task;
  delete op;
  if (task->pending.fetch_sub(1, std::memory_order_acq_rel) == 1) {
    std::lock_guard<std::mutex> lock(task->mu);
    task->done = true;
    task->cv.notify_all();
  }
}

void KvFlow::FinishLoad(const std::shared_ptr<LoadTask>& task) {
  const uint32_t n = task->matched_pages;
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  const bool ok = task->status.load(std::memory_order_acquire) == 0;

  if (ok) {
    for (uint32_t i = 0; i < n; ++i) {
      ScatterPage(task->view, &task->blocks[i], task->staging[i]);
    }
    metrics_.load_pages.fetch_add(n, std::memory_order_relaxed);
    metrics_.load_bytes.fetch_add(static_cast<uint64_t>(n) * page_bytes, std::memory_order_relaxed);
  }

  for (uint32_t i = 0; i < n; ++i) {
    if (ok && cfg_.promote_on_hit) MaybePromote(task->refs[i], task->staging[i], task->req);
    ReleaseStaging(task->staging[i]);
    task->staging[i] = nullptr;
  }
  dir_->UnpinMany(task->refs);

  RecordLatency(&metrics_.load_latency, task->start_ns);
  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Load);
  ev.a = n;
  ev.bytes = static_cast<uint64_t>(n) * page_bytes;
  ev.lat_us = static_cast<uint32_t>((NowNs() - task->start_ns) / 1000);
  ev.flags = cfg_.async_load ? 1 : 0;
  SetReq(ev, task->req);
  SetText(ev, TierSummary(task->tier_pages));
  EmitTrace(ev);
}

int64_t KvFlow::SubmitLoadPaged(const PagedView& view, std::span<const uint32_t> tokens,
                                const int64_t* slot_mapping, std::string_view req,
                                uint32_t skip_pages) {
  std::shared_ptr<LoadTask> task;
  Status st = BeginLoad(view, tokens, slot_mapping, req, skip_pages, &task);
  if (!st.ok()) {
    SetLastError(st.msg);
    return -1;
  }
  return RegisterTask(std::move(task));
}

Status KvFlow::Wait(int64_t handle) {
  std::shared_ptr<LoadTask> task = LookupTask(handle);
  if (task == nullptr) return Status::Invalid("unknown load handle");
  {
    std::unique_lock<std::mutex> lock(task->mu);
    task->cv.wait(lock, [&] { return task->done; });
  }
  FinishLoad(task);
  {
    std::lock_guard<std::mutex> lock(task_mu_);
    tasks_.erase(handle);
  }
  int status = task->status.load(std::memory_order_acquire);
  if (status != 0) {
    return Status::Io("restore failed with status " + std::to_string(status));
  }
  return Status::OK();
}

Status KvFlow::LoadPaged(const PagedView& view, std::span<const uint32_t> tokens,
                         const int64_t* slot_mapping, std::string_view req,
                         uint32_t skip_pages) {
  std::shared_ptr<LoadTask> task;
  Status st = BeginLoad(view, tokens, slot_mapping, req, skip_pages, &task);
  if (!st.ok()) return st;
  {
    std::unique_lock<std::mutex> lock(task->mu);
    task->cv.wait(lock, [&] { return task->done; });
  }
  FinishLoad(task);
  int status = task->status.load(std::memory_order_acquire);
  if (status != 0) {
    return Status::Io("restore failed with status " + std::to_string(status));
  }
  return Status::OK();
}

int64_t KvFlow::RegisterTask(std::shared_ptr<LoadTask> task) {
  std::lock_guard<std::mutex> lock(task_mu_);
  int64_t handle = next_task_++;
  tasks_[handle] = std::move(task);
  return handle;
}

std::shared_ptr<KvFlow::LoadTask> KvFlow::LookupTask(int64_t handle) {
  std::lock_guard<std::mutex> lock(task_mu_);
  auto it = tasks_.find(handle);
  return it == tasks_.end() ? nullptr : it->second;
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

Status KvFlow::StoreOnePage(const Key128& key, const Key128& parent, const uint8_t* page,
                            std::string_view req, uint32_t page_index, uint32_t total_pages,
                            uint32_t* tier_pages) {
  (void)page_index;
  (void)total_pages;
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  const uint32_t want = enabled_mask_;

  PageDirectory::Reservation res;
  std::vector<PageRef> evicted;
  Status st = dir_->Reserve(key, parent, want, &res, &evicted);
  if (!st.ok()) {
    if (st.code == StatusCode::NoMem) {
      metrics_.rejected_no_room.fetch_add(1, std::memory_order_relaxed);
    } else if (st.code == StatusCode::Miss) {
      metrics_.rejected_missing_parent.fetch_add(1, std::memory_order_relaxed);
    }
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Reject);
    ev.tier = static_cast<uint8_t>(FastestTier(want));
    ev.bytes = page_bytes;
    SetReq(ev, req);
    SetKey(ev, key);
    SetText(ev, st.code == StatusCode::Miss ? "missing_parent" : "no_room");
    EmitTrace(ev);
    return st;
  }
  EmitEvictions(evicted);

  uint64_t locs[kNumTiers];
  uint32_t got = 0;
  uint32_t async_mask = 0;
  for (int t = 0; t < kNumTiers; ++t) {
    locs[t] = kInvalidLoc;
    if (!(want & (1u << t))) continue;
    if (res.mask & (1u << t)) continue;  // this tier already holds the page
    Tier* tier = tiers_[t].get();
    uint64_t loc = tier->Acquire();
    if (loc == kInvalidLoc) continue;

    const bool slow = t == static_cast<int>(TierKind::Ssd) ||
                      t == static_cast<int>(TierKind::Remote);
    PageMeta meta;
    meta.key = key;
    meta.parent = parent;
    meta.tick = NowTick();

    if (!slow) {
      Status wst = tier->Write(loc, page, page_bytes);
      if (!wst.ok()) {
        tier->Release(loc);
        continue;
      }
      locs[t] = loc;
      got |= (1u << t);
      metrics_.tiers[t].writes.fetch_add(1, std::memory_order_relaxed);
      metrics_.tiers[t].write_bytes.fetch_add(page_bytes, std::memory_order_relaxed);
      tier_pages[t]++;
    } else if (cfg_.write_behind) {
      uint8_t* copy = AcquireStaging();
      std::memcpy(copy, page, page_bytes);
      WriteOp* op = new WriteOp{this, key, static_cast<TierKind>(t), loc, copy, NowNs(),
                                page_bytes};
      metrics_.AddPending(1);
      // Keep the entry alive until the replica lands; without this the page
      // could be evicted and the completion would find nothing to attach to.
      dir_->PinKey(key);
      async_mask |= (1u << t);
      tier_pages[t]++;
      tier->SubmitWritePage(loc, meta, copy, page_bytes, IoDone{&KvFlow::OnWriteDone, op});
    } else {
      Status wst = tier->WritePage(loc, meta, page, page_bytes);
      if (!wst.ok()) {
        tier->Release(loc);
        continue;
      }
      locs[t] = loc;
      got |= (1u << t);
      metrics_.tiers[t].writes.fetch_add(1, std::memory_order_relaxed);
      metrics_.tiers[t].write_bytes.fetch_add(page_bytes, std::memory_order_relaxed);
      metrics_.io_write_ops.fetch_add(1, std::memory_order_relaxed);
      metrics_.io_write_bytes.fetch_add(page_bytes, std::memory_order_relaxed);
      tier_pages[t]++;
    }
  }

  if (got != 0 || async_mask != 0 || res.existed) {
    // Commit releases the capacity held for tiers that received nothing, and
    // keeps the entry pending while a write-behind replica is still in flight.
    dir_->Commit(key, locs, got, async_mask);
  } else {
    // Nothing was written anywhere and no write is in flight: drop the
    // reservation so the directory does not keep a page nobody can see.
    dir_->Abort(key);
  }
  return Status::OK();
}

void KvFlow::OnWriteDone(void* ctx, int status) {
  WriteOp* op = static_cast<WriteOp*>(ctx);
  KvFlow* self = op->self;
  int t = static_cast<int>(op->tier);

  if (status == 0) {
    self->dir_->CommitReplica(op->key, op->tier, op->loc);
    self->metrics_.tiers[t].writes.fetch_add(1, std::memory_order_relaxed);
    self->metrics_.tiers[t].write_bytes.fetch_add(op->bytes, std::memory_order_relaxed);
    self->metrics_.io_write_ops.fetch_add(1, std::memory_order_relaxed);
    self->metrics_.io_write_bytes.fetch_add(op->bytes, std::memory_order_relaxed);
  } else {
    self->tiers_[t]->Release(op->loc);
    self->dir_->AbortReplica(op->key, op->tier);
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Error);
    ev.tier = static_cast<uint8_t>(t);
    SetKey(ev, op->key);
    SetText(ev, "write-behind");
    self->EmitTrace(ev);
  }

  self->dir_->UnpinKey(op->key);
  if (status != 0) self->dir_->AbortIfEmpty(op->key);
  self->ReleaseStaging(op->staging);
  self->metrics_.AddPending(-1);
  self->EmitIoTrace(op->tier, true, op->bytes, op->start_ns);
  delete op;
}

Status KvFlow::StorePaged(const PagedView& view, std::span<const uint32_t> tokens,
                          const int64_t* slot_mapping, uint32_t skip_pages, std::string_view req) {
  if (!layout_set_ || dir_ == nullptr) return Status::State("the layout is not set");
  Status st = view.ValidateAgainst(layout_);
  if (!st.ok()) return st;

  const uint64_t start = NowNs();
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  KeyChain chain = DeriveChain(tokens, cfg_.chunk_tokens, ns_hash_);
  if (skip_pages >= chain.complete_pages) return Status::OK();

  const uint32_t n = static_cast<uint32_t>(chain.complete_pages) - skip_pages;
  std::vector<uint64_t> blocks(n);
  st = PageBlocksFromSlots(view, slot_mapping + static_cast<size_t>(skip_pages) * cfg_.chunk_tokens,
                           static_cast<size_t>(n) * cfg_.chunk_tokens, cfg_.chunk_tokens, n,
                           blocks.data());
  if (!st.ok()) return st;

  uint32_t tier_pages[kNumTiers] = {0, 0, 0, 0};
  uint32_t stored = 0;
  Status first_error = Status::OK();
  uint8_t* page = AcquireStaging();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t page_index = skip_pages + i;
    GatherPage(view, &blocks[i], page);
    const Key128& key = chain.keys[page_index];
    const Key128 parent = page_index == 0 ? kZeroKey : chain.keys[page_index - 1];
    Status pst = StoreOnePage(key, parent, page, req, page_index,
                              static_cast<uint32_t>(chain.complete_pages), tier_pages);
    if (!pst.ok()) {
      if (first_error.ok()) first_error = pst;
      continue;
    }
    stored++;
  }
  ReleaseStaging(page);

  metrics_.store_pages.fetch_add(stored, std::memory_order_relaxed);
  metrics_.store_bytes.fetch_add(static_cast<uint64_t>(stored) * page_bytes,
                                 std::memory_order_relaxed);
  RecordLatency(&metrics_.store_latency, start);

  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Store);
  ev.a = stored;
  ev.bytes = static_cast<uint64_t>(stored) * page_bytes;
  ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
  ev.flags = cfg_.write_behind ? 1 : 0;
  SetReq(ev, req);
  SetText(ev, TierSummary(tier_pages));
  EmitTrace(ev);
  return first_error;
}

Status KvFlow::PutPage(std::span<const uint32_t> tokens, uint32_t page_index, const void* data,
                       size_t len, std::string_view req) {
  if (!layout_set_ || dir_ == nullptr) return Status::State("the layout is not set");
  if (len != layout_.page_bytes()) {
    return Status::Invalid("a page must be exactly page_bytes long");
  }
  KeyChain chain = DeriveChain(tokens, cfg_.chunk_tokens, ns_hash_);
  if (page_index >= chain.complete_pages) {
    return Status::Invalid("page_index is beyond the complete pages");
  }
  const Key128 parent = page_index == 0 ? kZeroKey : chain.keys[page_index - 1];
  uint32_t tier_pages[kNumTiers] = {0, 0, 0, 0};
  const uint64_t start = NowNs();
  Status st = StoreOnePage(chain.keys[page_index], parent, static_cast<const uint8_t*>(data), req,
                           page_index, static_cast<uint32_t>(chain.complete_pages), tier_pages);
  if (st.ok()) {
    metrics_.store_pages.fetch_add(1, std::memory_order_relaxed);
    metrics_.store_bytes.fetch_add(len, std::memory_order_relaxed);
    RecordLatency(&metrics_.store_latency, start);
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Store);
    ev.a = 1;
    ev.bytes = len;
    ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
    ev.flags = cfg_.write_behind ? 1 : 0;
    SetReq(ev, req);
    SetText(ev, TierSummary(tier_pages));
    EmitTrace(ev);
  }
  return st;
}

Status KvFlow::GetPage(std::span<const uint32_t> tokens, uint32_t page_index, void* out, size_t len,
                       std::string_view req) {
  if (!layout_set_ || dir_ == nullptr) return Status::State("the layout is not set");
  if (len != layout_.page_bytes()) {
    return Status::Invalid("a page must be exactly page_bytes long");
  }
  KeyChain chain = DeriveChain(tokens, cfg_.chunk_tokens, ns_hash_);
  if (page_index >= chain.complete_pages) {
    return Status::Invalid("page_index is beyond the complete pages");
  }
  const uint64_t start = NowNs();
  PageRef ref;
  if (!dir_->Pin(chain.keys[page_index], &ref)) {
    return Status::Error(StatusCode::Miss, "page is not cached");
  }
  int t = FastestTier(ref.tier_mask);
  Status st = Status::Error(StatusCode::Miss, "page has no replica");
  if (t >= 0) {
    st = tiers_[t]->Read(ref.loc[t], out, len);
    if (st.ok()) {
      metrics_.tiers[t].read_bytes.fetch_add(len, std::memory_order_relaxed);
      metrics_.tiers[t].hits.fetch_add(1, std::memory_order_relaxed);
      metrics_.load_pages.fetch_add(1, std::memory_order_relaxed);
      metrics_.load_bytes.fetch_add(len, std::memory_order_relaxed);
      if (cfg_.promote_on_hit) MaybePromote(ref, static_cast<const uint8_t*>(out), req);
    }
  }
  dir_->Unpin(chain.keys[page_index]);
  RecordLatency(&metrics_.load_latency, start);
  if (st.ok()) {
    TraceEvent ev;
    ev.type = static_cast<uint32_t>(TraceType::Load);
    ev.a = 1;
    ev.bytes = len;
    ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
    ev.flags = 0;
    SetReq(ev, req);
    uint32_t pages[kNumTiers] = {0, 0, 0, 0};
    if (t >= 0) pages[t] = 1;
    SetText(ev, TierSummary(pages));
    EmitTrace(ev);
  }
  return st;
}

void KvFlow::MaybePromote(const PageRef& ref, const uint8_t* page, std::string_view req) {
  int src = FastestTier(ref.tier_mask);
  if (src != static_cast<int>(TierKind::Ssd) && src != static_cast<int>(TierKind::Remote)) {
    return;  // only a slow-tier hit is worth promoting
  }
  int target = -1;
  for (int t = 0; t <= static_cast<int>(TierKind::Host); ++t) {
    if (!(enabled_mask_ & (1u << t))) continue;
    if (ref.tier_mask & (1u << t)) continue;
    target = t;
    break;
  }
  if (target < 0) return;

  const uint64_t start = NowNs();
  std::vector<PageRef> evicted;
  Status st = dir_->ReserveReplica(ref.key, static_cast<TierKind>(target), &evicted);
  if (!st.ok()) return;
  EmitEvictions(evicted);

  Tier* tier = tiers_[target].get();
  uint64_t loc = tier->Acquire();
  if (loc == kInvalidLoc) {
    dir_->AbortReplica(ref.key, static_cast<TierKind>(target));
    return;
  }
  const uint32_t page_bytes = static_cast<uint32_t>(layout_.page_bytes());
  Status wst = tier->Write(loc, page, page_bytes);
  if (!wst.ok()) {
    tier->Release(loc);
    dir_->AbortReplica(ref.key, static_cast<TierKind>(target));
    return;
  }
  dir_->CommitReplica(ref.key, static_cast<TierKind>(target), loc);

  metrics_.promotions.fetch_add(1, std::memory_order_relaxed);
  metrics_.tiers[target].promote_in.fetch_add(1, std::memory_order_relaxed);
  metrics_.tiers[src].promote_out.fetch_add(1, std::memory_order_relaxed);
  metrics_.tiers[target].writes.fetch_add(1, std::memory_order_relaxed);
  metrics_.tiers[target].write_bytes.fetch_add(page_bytes, std::memory_order_relaxed);

  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Promote);
  ev.tier_from = static_cast<uint8_t>(src);
  ev.tier_to = static_cast<uint8_t>(target);
  ev.bytes = page_bytes;
  ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
  SetReq(ev, req);
  SetKey(ev, ref.key);
  EmitTrace(ev);
}

void KvFlow::Flush() {
  const uint64_t start = NowNs();
  const uint64_t pending = metrics_.pending_writes.load(std::memory_order_relaxed);
  if (io_ != nullptr) io_->Drain();
  for (int t = 0; t < kNumTiers; ++t) {
    if (tiers_[t] != nullptr) tiers_[t]->Drain();
  }
  TraceEvent ev;
  ev.type = static_cast<uint32_t>(TraceType::Flush);
  ev.a = static_cast<uint32_t>(pending);
  ev.lat_us = static_cast<uint32_t>((NowNs() - start) / 1000);
  EmitTrace(ev);
}

// ---------------------------------------------------------------------------
// Introspection
// ---------------------------------------------------------------------------

std::string KvFlow::MetricsJson() const {
  const uint64_t uptime_ms = (NowNs() - start_ns_) / 1000000;

  std::ostringstream layout_json;
  layout_json << "{\"num_layers\":" << layout_.num_layers << ",\"num_kv_heads\":"
              << layout_.num_kv_heads << ",\"head_dim\":" << layout_.head_dim
              << ",\"page_tokens\":" << cfg_.chunk_tokens << ",\"dtype_bytes\":"
              << layout_.dtype_bytes << ",\"kv_split\":" << layout_.kv_split
              << ",\"block_bytes\":" << layout_.block_bytes() << ",\"page_bytes\":"
              << layout_.page_bytes() << "}";

  std::ostringstream config_json;
  config_json << "{\"chunk_tokens\":" << cfg_.chunk_tokens << ",\"host_bytes\":"
              << cfg_.tier_bytes[1] << ",\"ssd_bytes\":" << cfg_.tier_bytes[2]
              << ",\"gpu_bytes\":" << cfg_.tier_bytes[0] << ",\"remote_bytes\":"
              << cfg_.tier_bytes[3] << ",\"eviction_policy\":\"" << PolicyName(cfg_.policy)
              << "\",\"write_behind\":" << (cfg_.write_behind ? "true" : "false")
              << ",\"promote_on_hit\":" << (cfg_.promote_on_hit ? "true" : "false")
              << ",\"async_load\":" << (cfg_.async_load ? "true" : "false")
              << ",\"trace_capacity\":" << cfg_.trace_capacity << ",\"trace_sample_every\":"
              << cfg_.trace_sample_every << "}";

  std::ostringstream tiers_json;
  tiers_json << '[';
  for (int t = 0; t < kNumTiers; ++t) {
    if (t != 0) tiers_json << ',';
    const Tier* tier = tiers_[t].get();
    uint64_t capacity = tier != nullptr ? tier->capacity_bytes() : 0;
    uint64_t pages = tier != nullptr ? tier->slots_used() : 0;
    uint64_t used = pages * layout_.page_bytes();
    tiers_json << TierCountersJson(metrics_.tiers[t], TierName(static_cast<TierKind>(t)),
                                   tier != nullptr, capacity, used, pages);
  }
  tiers_json << ']';

  MemoryInfo mem = mem_info_;
  TierMemoryInfo ti;
  const Tier* mem_tier = tiers_[static_cast<int>(TierKind::Host)].get();
  if (mem_tier == nullptr) mem_tier = tiers_[static_cast<int>(TierKind::Gpu)].get();
  if (mem_tier != nullptr) {
    mem_tier->MemoryInfo(&ti);
    mem.hugepage_active = ti.hugepage;
    mem.mlocked = ti.mlocked;
    mem.arena_bytes = ti.arena_bytes;
    mem.slots_total = static_cast<uint32_t>(ti.slots_total);
    mem.slots_used = static_cast<uint32_t>(ti.slots_used);
    mem.arena_used_bytes = static_cast<uint64_t>(ti.slots_used) * layout_.page_bytes();
    mem.free_list_reuse = ti.free_list_reuse;
    mem.slab_bytes = layout_.page_bytes();
  }

  TreeStats tree;
  if (dir_ != nullptr) dir_->Stats(&tree);

  return metrics_.ToJson(uptime_ms, cfg_.ns, layout_json.str(), config_json.str(), tiers_json.str(),
                         io_info_, mem, tree);
}

std::string KvFlow::TraceJson(uint64_t since, uint32_t limit) const {
  std::vector<TraceEvent> events;
  if (trace_ != nullptr) {
    trace_->Collect(since, limit, &events);
    return TraceEventsJson(events, trace_->LastSeq(), trace_->Dropped());
  }
  return TraceEventsJson(events, 0, 0);
}

std::string KvFlow::TreeJson(uint32_t max_nodes) const {
  std::vector<TreeNode> nodes;
  bool truncated = false;
  if (dir_ != nullptr) dir_->ExportTree(max_nodes, &nodes, &truncated, nullptr);

  std::ostringstream o;
  o << "{\"schema\":1,\"truncated\":" << (truncated ? "true" : "false") << ",\"max_nodes\":"
    << max_nodes << ",\"nodes\":[";
  for (size_t i = 0; i < nodes.size(); ++i) {
    const TreeNode& n = nodes[i];
    if (i != 0) o << ',';
    o << "{\"id\":\"" << n.id << "\",\"parent\":\"" << n.parent << "\",\"depth\":" << n.depth
      << ",\"children\":" << n.children << ",\"tiers\":\"";
    bool first = true;
    for (int t = 0; t < kNumTiers; ++t) {
      if (!(n.tier_mask & (1u << t))) continue;
      if (!first) o << ',';
      o << TierName(static_cast<TierKind>(t));
      first = false;
    }
    o << "\",\"hits\":" << n.hits << ",\"last_access_us\":" << n.last_access_us << ",\"bytes\":"
      << n.bytes << '}';
  }
  o << "]}";
  return o.str();
}

std::string KvFlow::SnapshotJson() const {
  std::ostringstream o;
  o << "{\"schema\":1,\"metrics\":" << MetricsJson() << ",\"trace\":" << TraceJson(0, 1000)
    << ",\"tree\":" << TreeJson(512) << '}';
  return o.str();
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

Status KvFlow::StartHttp(const std::string& host, int port) {
  if (http_ != nullptr) return Status::State("the http server is already running");
  const std::string root = cfg_.web_root;

  HttpServer::Handler handler = [this, root](const std::string& path, const std::string& query,
                                             std::string* body, std::string* ctype) -> bool {
    *ctype = "application/json; charset=utf-8";
    if (path == "/api/health") {
      *body = "{\"ok\":true,\"schema\":1}";
      return true;
    }
    if (path == "/api/metrics") {
      *body = MetricsJson();
      return true;
    }
    if (path == "/api/trace") {
      uint64_t since = QueryU64(query, "since", 0);
      uint64_t limit = QueryU64(query, "limit", 200);
      if (limit == 0) limit = 200;
      if (limit > 5000) limit = 5000;
      *body = TraceJson(since, static_cast<uint32_t>(limit));
      return true;
    }
    if (path == "/api/tree") {
      uint64_t max_nodes = QueryU64(query, "max_nodes", 512);
      if (max_nodes == 0) max_nodes = 512;
      if (max_nodes > 5000) max_nodes = 5000;
      *body = TreeJson(static_cast<uint32_t>(max_nodes));
      return true;
    }
    if (path == "/api/snapshot") {
      *body = SnapshotJson();
      return true;
    }
    if (path == "/api/lookup") {
      // Lets a scheduler in another process ask the worker's engine for the
      // longest reusable prefix without owning a second, divergent directory.
      std::vector<uint32_t> tokens;
      if (!QueryPackedTokens(query, 65536, &tokens)) {
        tokens = QueryTokens(query, 65536);  // legacy comma-separated decimal
      }
      LookupResult r = Lookup(tokens, "http");
      std::ostringstream o;
      // Identity lets a scheduler reject a stale port file that happens to
      // point at a different engine (different namespace or KV geometry).
      o << "{\"schema\":1,\"matched_pages\":" << r.matched_pages
        << ",\"matched_tokens\":" << r.matched_tokens
        << ",\"total_pages\":" << r.total_pages
        << ",\"has_tail\":" << (r.has_tail ? 1 : 0)
        << ",\"tier_mask\":" << r.tier_mask
        << ",\"ns_lo\":" << ns_hash_.lo << ",\"ns_hi\":" << ns_hash_.hi
        << ",\"chunk_tokens\":" << cfg_.chunk_tokens
        << ",\"page_bytes\":" << layout_.page_bytes() << '}';
      *body = o.str();
      return true;
    }
    if ((path == "/" || path == "/index.html") && !root.empty()) {
      std::ifstream in(root + "/index.html", std::ios::binary);
      if (!in) return false;
      std::ostringstream ss;
      ss << in.rdbuf();
      *body = ss.str();
      *ctype = "text/html; charset=utf-8";
      return true;
    }
    return false;
  };

  Status st;
  http_ = HttpServer::Create(host, port, std::move(handler), &st);
  if (http_ == nullptr) return st;
  return Status::OK();
}

void KvFlow::StopHttp() {
  if (http_ != nullptr) {
    http_->Stop();
    http_.reset();
  }
}

int KvFlow::HttpPort() const { return http_ != nullptr ? http_->port() : 0; }

}  // namespace kvflow
