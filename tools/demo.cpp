// kvflow demo: a mock model, a mock paged KV cache, a synthetic prompt
// workload and the observability dashboard.
//
// It exists to make the whole path visible without a GPU, vLLM or SGLang:
// prompts are generated, "prefilled" into a block-addressed KV cache, matched
// against the prefix cache, restored from whichever tier holds them and
// published again. Nothing here is part of the library.
//
//   ./build/kvflow_demo --requests 200 --simulate --port 8080
#include <signal.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "kvflow/chunking.h"
#include "kvflow/engine.h"
#include "kvflow/hash.h"

using namespace kvflow;

namespace {

std::atomic<bool> g_stop{false};

void OnSignal(int) { g_stop.store(true); }

struct Options {
  std::string host = "127.0.0.1";
  int port = 8080;
  int requests = 200;
  int serve_seconds = 0;  // 0 = until Ctrl-C
  uint32_t layers = 4;
  uint32_t heads = 4;
  uint32_t dim = 32;
  uint32_t block_tokens = 16;
  uint32_t dtype_bytes = 2;
  uint32_t kv_split = 0;
  uint32_t system_prompts = 6;
  uint32_t system_tokens = 64;
  uint32_t max_suffix_tokens = 96;
  uint64_t host_bytes = 64u << 20;
  uint64_t ssd_bytes = 256u << 20;
  std::string ssd_dir = "/tmp/kvflow-demo";
  std::string web_root = "web";
  bool simulate = false;
  bool serve = true;
};

void Usage(const char* argv0) {
  std::printf(
      "usage: %s [options]\n"
      "  --port N              dashboard port (0 = pick a free one, -1 = no server)\n"
      "  --host ADDR           dashboard bind address (default 127.0.0.1)\n"
      "  --requests N          prompts to run before serving (default 200)\n"
      "  --serve-seconds N     exit after N seconds of serving (default: until Ctrl-C)\n"
      "  --layers N --heads N --dim N --block-tokens N --dtype-bytes N\n"
      "  --kv-split 0|1        fused KV block (vLLM) or separate K/V (SGLang)\n"
      "  --system-prompts N    number of shared system prompts (default 6)\n"
      "  --system-tokens N     tokens in each system prompt (default 64)\n"
      "  --max-suffix N        longest per-request suffix (default 96)\n"
      "  --host-bytes N --ssd-bytes N --ssd-dir PATH\n"
      "  --simulate            throttle every tier to a plausible device speed\n"
      "  --web-root PATH       directory holding index.html (default web)\n",
      argv0);
}

bool Parse(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s needs a value\n", name);
        return nullptr;
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") return false;
    if (a == "--port") {
      const char* v = next("--port");
      if (v == nullptr) return false;
      o->port = std::atoi(v);
      o->serve = o->port >= 0;
    } else if (a == "--host") {
      const char* v = next("--host");
      if (v == nullptr) return false;
      o->host = v;
    } else if (a == "--requests") {
      const char* v = next("--requests");
      if (v == nullptr) return false;
      o->requests = std::atoi(v);
    } else if (a == "--serve-seconds") {
      const char* v = next("--serve-seconds");
      if (v == nullptr) return false;
      o->serve_seconds = std::atoi(v);
    } else if (a == "--layers") {
      const char* v = next("--layers");
      if (v == nullptr) return false;
      o->layers = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--heads") {
      const char* v = next("--heads");
      if (v == nullptr) return false;
      o->heads = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--dim") {
      const char* v = next("--dim");
      if (v == nullptr) return false;
      o->dim = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--block-tokens") {
      const char* v = next("--block-tokens");
      if (v == nullptr) return false;
      o->block_tokens = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--dtype-bytes") {
      const char* v = next("--dtype-bytes");
      if (v == nullptr) return false;
      o->dtype_bytes = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--kv-split") {
      const char* v = next("--kv-split");
      if (v == nullptr) return false;
      o->kv_split = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--system-prompts") {
      const char* v = next("--system-prompts");
      if (v == nullptr) return false;
      o->system_prompts = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--system-tokens") {
      const char* v = next("--system-tokens");
      if (v == nullptr) return false;
      o->system_tokens = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--max-suffix") {
      const char* v = next("--max-suffix");
      if (v == nullptr) return false;
      o->max_suffix_tokens = static_cast<uint32_t>(std::atoi(v));
    } else if (a == "--host-bytes") {
      const char* v = next("--host-bytes");
      if (v == nullptr) return false;
      o->host_bytes = std::strtoull(v, nullptr, 10);
    } else if (a == "--ssd-bytes") {
      const char* v = next("--ssd-bytes");
      if (v == nullptr) return false;
      o->ssd_bytes = std::strtoull(v, nullptr, 10);
    } else if (a == "--ssd-dir") {
      const char* v = next("--ssd-dir");
      if (v == nullptr) return false;
      o->ssd_dir = v;
    } else if (a == "--web-root") {
      const char* v = next("--web-root");
      if (v == nullptr) return false;
      o->web_root = v;
    } else if (a == "--simulate") {
      o->simulate = true;
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return false;
    }
  }
  return true;
}

// A block-addressed KV cache shaped like a paged attention backend's.
class MockCache {
 public:
  MockCache(const KvLayout& layout, uint32_t blocks) : layout_(layout), blocks_(blocks) {
    size_t n = layout.kv_split ? layout.num_layers * 2 : layout.num_layers;
    tensors_.assign(n, std::vector<uint8_t>(blocks * layout.block_bytes(), 0));
    for (auto& t : tensors_) ptrs_.push_back(t.data());
  }

  PagedView view() const {
    PagedView v;
    v.ptrs = ptrs_.data();
    v.num_layers = layout_.num_layers;
    v.block_tokens = layout_.block_tokens;
    v.block_bytes = layout_.block_bytes();
    v.kv_split = layout_.kv_split;
    v.device = layout_.device;
    return v;
  }

  // What a prefill would leave behind: bytes that depend only on the page key,
  // so recomputing a page always produces the same content.
  void Compute(uint64_t block, const Key128& key) {
    for (size_t t = 0; t < tensors_.size(); ++t) {
      uint8_t* p = tensors_[t].data() + block * layout_.block_bytes();
      uint64_t x = MixA(key.lo ^ (key.hi + t * 0x9e3779b97f4a7c15ull)) | 1ull;
      for (uint64_t i = 0; i < layout_.block_bytes(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        p[i] = static_cast<uint8_t>(x >> 56);
      }
    }
  }

  bool Verify(uint64_t block, const Key128& key) const {
    for (size_t t = 0; t < tensors_.size(); ++t) {
      const uint8_t* p = tensors_[t].data() + block * layout_.block_bytes();
      uint64_t x = MixA(key.lo ^ (key.hi + t * 0x9e3779b97f4a7c15ull)) | 1ull;
      for (uint64_t i = 0; i < layout_.block_bytes(); ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        if (p[i] != static_cast<uint8_t>(x >> 56)) return false;
      }
    }
    return true;
  }

  void Poison(uint64_t block) {
    for (auto& t : tensors_) {
      std::memset(t.data() + block * layout_.block_bytes(), 0xA5, layout_.block_bytes());
    }
  }

  uint32_t blocks() const { return blocks_; }

 private:
  KvLayout layout_;
  uint32_t blocks_;
  std::vector<std::vector<uint8_t>> tensors_;
  std::vector<const void*> ptrs_;
};

std::vector<uint32_t> Tokens(uint32_t seed, uint32_t n) {
  std::vector<uint32_t> t(n);
  uint32_t x = seed * 2654435761u + 17;
  for (uint32_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    t[i] = x >> 8;
  }
  return t;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!Parse(argc, argv, &opt)) {
    Usage(argv[0]);
    return 1;
  }

  EngineConfig cfg;
  cfg.ns = "demo-model";
  cfg.chunk_tokens = opt.block_tokens;
  cfg.tier_bytes[static_cast<int>(TierKind::Host)] = opt.host_bytes;
  cfg.tier_bytes[static_cast<int>(TierKind::Ssd)] = opt.ssd_bytes;
  cfg.ssd_dir = opt.ssd_dir;
  cfg.simulate = opt.simulate;
  cfg.web_root = opt.web_root;
  cfg.o_direct = false;  // the demo directory is often a container filesystem

  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  if (flow == nullptr) {
    std::fprintf(stderr, "cannot create the engine: %s\n", st.msg.c_str());
    return 1;
  }

  KvLayout layout;
  layout.num_layers = opt.layers;
  layout.num_kv_heads = opt.heads;
  layout.head_dim = opt.dim;
  layout.block_tokens = opt.block_tokens;
  layout.dtype_bytes = opt.dtype_bytes;
  layout.kv_split = opt.kv_split;
  st = flow->SetLayout(layout);
  if (!st.ok()) {
    std::fprintf(stderr, "cannot set the layout: %s\n", st.msg.c_str());
    return 1;
  }

  const uint32_t max_pages = (opt.system_tokens + opt.max_suffix_tokens) / opt.block_tokens + 2;
  MockCache cache(layout, max_pages + 2);
  const NamespaceHash ns = HashNamespace(cfg.ns);

  std::printf("kvflow demo\n");
  std::printf("  layout      %u layers x %u heads x %u dim, %u tokens/block, %s KV\n", opt.layers,
              opt.heads, opt.dim, opt.block_tokens, opt.kv_split ? "split" : "fused");
  std::printf("  page        %llu bytes\n", static_cast<unsigned long long>(flow->page_bytes()));
  std::printf("  io engine   %s%s\n", flow->io_info().engine.c_str(),
              flow->io_info().uring_enabled ? " (io_uring)" : "");
  std::printf("  recovered   %llu records from %s\n",
              static_cast<unsigned long long>(flow->recovered_records()), opt.ssd_dir.c_str());
  if (flow->recovery_skipped_layout()) {
    std::printf("  note        those records belong to another KV layout: the ssd tier is off\n"
                "              and the directory was left untouched\n");
  }
  std::printf("  simulate    %s\n\n", opt.simulate ? "on" : "off");

  // The workload: a handful of shared system prompts, each followed by a
  // request-specific suffix. That is what a serving trace looks like, and it
  // is what makes prefix reuse visible.
  std::vector<std::vector<uint32_t>> systems;
  for (uint32_t i = 0; i < opt.system_prompts; ++i) {
    systems.push_back(Tokens(1000 + i, opt.system_tokens));
  }

  uint64_t verified = 0;
  uint64_t mismatched = 0;
  uint64_t restored_pages = 0;
  uint64_t computed_pages = 0;

  for (int r = 0; r < opt.requests; ++r) {
    const std::vector<uint32_t>& sys = systems[static_cast<uint32_t>(r) % systems.size()];
    uint32_t suffix = 1 + (static_cast<uint32_t>(r) * 37u) % opt.max_suffix_tokens;
    std::vector<uint32_t> tokens = sys;
    std::vector<uint32_t> tail = Tokens(5000 + static_cast<uint32_t>(r), suffix);
    tokens.insert(tokens.end(), tail.begin(), tail.end());

    const std::string req = "req-" + std::to_string(r);
    LookupResult hit = flow->Lookup(tokens, req);
    KeyChain chain = DeriveChain(tokens, cfg.chunk_tokens, ns);

    // Blocks for this request: the cached prefix is restored into the first
    // ones, the rest are computed.
    std::vector<int64_t> slots;
    slots.reserve(tokens.size());
    for (uint32_t p = 0; p < chain.complete_pages; ++p) {
      for (uint32_t i = 0; i < cfg.chunk_tokens; ++i) {
        slots.push_back(static_cast<int64_t>(p) * cfg.chunk_tokens + i);
      }
    }

    if (hit.matched_pages > 0) {
      for (uint32_t p = 0; p < hit.matched_pages; ++p) cache.Poison(p);
      Status lst = flow->LoadPaged(cache.view(), tokens, slots.data(), req);
      if (!lst.ok()) {
        std::fprintf(stderr, "restore failed: %s\n", lst.msg.c_str());
        return 1;
      }
      for (uint32_t p = 0; p < hit.matched_pages; ++p) {
        if (cache.Verify(p, chain.keys[p])) {
          ++verified;
        } else {
          ++mismatched;
        }
      }
      restored_pages += hit.matched_pages;
    }

    // Prefill the pages that were not cached.
    for (uint32_t p = hit.matched_pages; p < chain.complete_pages; ++p) {
      cache.Compute(p, chain.keys[p]);
      ++computed_pages;
    }

    flow->StorePaged(cache.view(), tokens, slots.data(), hit.matched_pages, req);
  }
  flow->Flush();

  const Metrics& m = flow->metrics();
  std::printf("workload\n");
  std::printf("  requests        %d\n", opt.requests);
  std::printf("  pages restored  %llu (verified %llu, mismatched %llu)\n",
              static_cast<unsigned long long>(restored_pages),
              static_cast<unsigned long long>(verified),
              static_cast<unsigned long long>(mismatched));
  std::printf("  pages computed  %llu\n", static_cast<unsigned long long>(computed_pages));
  std::printf("  store/load      %llu / %llu pages\n",
              static_cast<unsigned long long>(m.store_pages.load()),
              static_cast<unsigned long long>(m.load_pages.load()));
  std::printf("  promotions      %llu\n", static_cast<unsigned long long>(m.promotions.load()));
  std::printf("  evictions       %llu\n", static_cast<unsigned long long>(m.evictions.load()));
  std::printf("  io              %llu reads / %llu writes\n",
              static_cast<unsigned long long>(m.io_read_ops.load()),
              static_cast<unsigned long long>(m.io_write_ops.load()));
  std::printf("  hit rate        %.1f%% of probed pages\n",
              m.pages_probed.load() == 0
                  ? 0.0
                  : 100.0 * static_cast<double>(m.pages_hit.load()) /
                        static_cast<double>(m.pages_probed.load()));
  std::printf("  byte-exact      %s\n\n", mismatched == 0 ? "yes" : "NO");

  if (mismatched != 0) {
    std::fprintf(stderr, "restored pages did not match what was stored\n");
    return 1;
  }

  if (!opt.serve) return 0;

  st = flow->StartHttp(opt.host, opt.port);
  if (!st.ok()) {
    std::fprintf(stderr, "cannot start the dashboard: %s\n", st.msg.c_str());
    return 1;
  }
  std::printf("dashboard  http://%s:%d/\n", opt.host.c_str(), flow->HttpPort());
  std::printf("api        /api/metrics /api/trace /api/tree /api/snapshot\n");
  if (opt.serve_seconds > 0) {
    std::printf("serving for %d seconds (Ctrl-C to stop)\n", opt.serve_seconds);
  } else {
    std::printf("serving until Ctrl-C\n");
  }
  std::fflush(stdout);

  signal(SIGINT, OnSignal);
  signal(SIGTERM, OnSignal);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(opt.serve_seconds);
  while (!g_stop.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    if (opt.serve_seconds > 0 && std::chrono::steady_clock::now() >= deadline) break;
  }
  flow->StopHttp();
  std::printf("stopped\n");
  return 0;
}
