// kvflow CPU data-plane micro-benchmark.
//
// Match, publish and restore against the host tier only, on the same
// deterministic workload bench_vs_nano_lmcache.py runs against nano-lmcache,
// so the two sets of numbers describe the same prompts page for page.
//
//   ./build/kvflow_bench [--requests N] [--systems N] [--system-pages N]
//                        [--suffix-pages N] [--capacity-pages N] [--page-bytes N]
//
// The token checksum is printed so the harness can prove both sides ran the
// identical prompt stream.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kvflow/engine.h"

using namespace kvflow;

namespace {

struct Args {
  uint32_t requests = 2000;
  uint32_t systems = 8;
  uint32_t system_pages = 16;
  uint32_t suffix_pages = 6;
  uint32_t capacity_pages = 0;  // 0 = unbounded
  uint32_t restore_requests = 200;
};

const uint32_t kChunk = 16;

// Identical to the Python harness: token i of system prompt s is
// 1000 + s*7919 + i, token j of request r's suffix is 500000 + r*104729 + j.
std::vector<uint32_t> Prompt(uint32_t r, const Args& a) {
  std::vector<uint32_t> t;
  t.reserve(static_cast<size_t>(a.system_pages + a.suffix_pages) * kChunk);
  const uint32_t s = r % a.systems;
  for (uint32_t i = 0; i < a.system_pages * kChunk; ++i) t.push_back(1000 + s * 7919 + i);
  for (uint32_t j = 0; j < a.suffix_pages * kChunk; ++j) t.push_back(500000 + r * 104729 + j);
  return t;
}

// FNV-1a over every token as 4 little-endian bytes, in prompt order.
uint64_t TokenChecksum(const Args& a) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t r = 0; r < a.requests; ++r) {
    for (uint32_t t : Prompt(r, a)) {
      for (int b = 0; b < 4; ++b) {
        h ^= (t >> (8 * b)) & 0xFFu;
        h *= 1099511628211ull;
      }
    }
  }
  return h;
}

double Seconds(std::chrono::steady_clock::time_point a,
               std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const uint32_t v = static_cast<uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
    if (k == "--requests") a.requests = v;
    else if (k == "--systems") a.systems = v;
    else if (k == "--system-pages") a.system_pages = v;
    else if (k == "--suffix-pages") a.suffix_pages = v;
    else if (k == "--capacity-pages") a.capacity_pages = v;
    else if (k == "--restore-requests") a.restore_requests = v;
    else {
      std::fprintf(stderr, "unknown flag %s\n", k.c_str());
      return 2;
    }
  }

  // layers=4, heads=2, dim=8, 16 tokens, fp16, fused KV -> a 4096-byte page.
  KvLayout layout;
  layout.num_layers = 4;
  layout.num_kv_heads = 2;
  layout.head_dim = 8;
  layout.block_tokens = kChunk;
  layout.dtype_bytes = 2;
  layout.kv_split = 0;

  EngineConfig cfg;
  cfg.ns = "bench";
  cfg.chunk_tokens = kChunk;
  cfg.trace_capacity = 0;  // the comparison cache traces nothing either
  cfg.hugepage = false;
  cfg.pin_memory = false;
  cfg.write_behind = false;
  cfg.promote_on_hit = false;
  // capacity_pages == 0 means "large enough that nothing is ever evicted".
  const uint64_t pages_needed =
      static_cast<uint64_t>(a.requests) * (a.system_pages + a.suffix_pages);
  cfg.tier_bytes[static_cast<int>(TierKind::Host)] =
      static_cast<uint64_t>(a.capacity_pages == 0 ? pages_needed : a.capacity_pages) * 4096ull;

  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  if (flow == nullptr) {
    std::fprintf(stderr, "cannot create the engine: %s\n", st.msg.c_str());
    return 1;
  }
  if (!flow->SetLayout(layout).ok()) {
    std::fprintf(stderr, "cannot set the layout\n");
    return 1;
  }

  const size_t page_bytes = static_cast<size_t>(flow->page_bytes());
  const uint32_t pages_per_prompt = a.system_pages + a.suffix_pages;
  const size_t block_bytes = static_cast<size_t>(layout.block_bytes());

  std::vector<std::vector<uint8_t>> patterns(pages_per_prompt);
  for (size_t p = 0; p < patterns.size(); ++p) {
    patterns[p].resize(page_bytes);
    for (size_t i = 0; i < page_bytes; ++i) {
      patterns[p][i] = static_cast<uint8_t>((p * 17 + i) & 0xFF);
    }
  }

  // A paged view standing in for the backend's KV tensors. Every block already
  // holds the bytes prefill would have produced for the page that lands on it,
  // so publishing is the only thing the engine has to do.
  std::vector<std::vector<uint8_t>> layer_bufs(layout.num_layers,
                                               std::vector<uint8_t>(pages_per_prompt * block_bytes));
  std::vector<const void*> ptrs;
  for (const auto& b : layer_bufs) ptrs.push_back(b.data());
  PagedView view;
  view.ptrs = ptrs.data();
  view.num_layers = layout.num_layers;
  view.block_tokens = kChunk;
  view.block_bytes = block_bytes;
  view.kv_split = layout.kv_split;
  view.device = 0;
  for (uint32_t p = 0; p < pages_per_prompt; ++p) {
    for (uint32_t l = 0; l < layout.num_layers; ++l) {
      std::memcpy(layer_bufs[l].data() + p * block_bytes,
                  patterns[p].data() + l * block_bytes, block_bytes);
    }
  }
  std::vector<int64_t> slots;
  slots.reserve(static_cast<size_t>(pages_per_prompt) * kChunk);
  for (uint32_t t = 0; t < pages_per_prompt * kChunk; ++t) {
    slots.push_back(static_cast<int64_t>(t / kChunk) * kChunk + (t % kChunk));
  }

  std::printf("kvflow-native tokens_checksum=%016llx page_bytes=%zu capacity_pages=%u\n",
              static_cast<unsigned long long>(TokenChecksum(a)), page_bytes, a.capacity_pages);

  // ---- fill: what a serving loop does — match, restore, publish the tail ----
  uint64_t fill_matched = 0, fill_stored = 0, fill_refused = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < a.requests; ++r) {
    const std::vector<uint32_t> tokens = Prompt(r, a);
    const LookupResult hit = flow->Lookup(tokens, "bench");
    fill_matched += hit.matched_pages;
    if (hit.matched_pages > 0) flow->LoadPaged(view, tokens, slots.data(), "bench");
    const Status put =
        flow->StorePaged(view, tokens, slots.data(), hit.matched_pages, "bench");
    if (put.ok()) {
      fill_stored += hit.total_pages - hit.matched_pages;
    } else {
      fill_refused++;
    }
  }
  auto t1 = std::chrono::steady_clock::now();
  const double fill_s = Seconds(t0, t1);

  // ---- match: the scheduler's question, no bytes moved ----
  uint64_t match_matched = 0;
  t0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < a.requests; ++r) {
    const std::vector<uint32_t> tokens = Prompt(r, a);
    match_matched += flow->Lookup(tokens, "bench").matched_pages;
  }
  t1 = std::chrono::steady_clock::now();
  const double match_s = Seconds(t0, t1);

  // ---- restore, paged: one call per prompt ----
  const uint32_t restore_reqs = std::min(a.restore_requests, a.requests);
  for (auto& b : layer_bufs) std::memset(b.data(), 0xA5, b.size());
  uint64_t restored_pages = 0;
  t0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < restore_reqs; ++r) {
    const std::vector<uint32_t> tokens = Prompt(r, a);
    const LookupResult hit = flow->Lookup(tokens, "bench");
    if (hit.matched_pages == 0) continue;
    if (flow->LoadPaged(view, tokens, slots.data(), "bench").ok()) {
      restored_pages += hit.matched_pages;
    }
  }
  t1 = std::chrono::steady_clock::now();
  const double restore_s = Seconds(t0, t1);

  // Byte check on page 0, outside the timed loop.
  {
    const std::vector<uint32_t> tokens = Prompt(0, a);
    const LookupResult hit = flow->Lookup(tokens, "bench");
    if (hit.matched_pages > 0) {
      flow->LoadPaged(view, tokens, slots.data(), "bench");
      std::vector<uint8_t> got;
      for (const auto& b : layer_bufs) got.insert(got.end(), b.begin(), b.begin() + block_bytes);
      if (got != patterns[0]) {
        std::fprintf(stderr, "restored page 0 does not match what was published\n");
        return 1;
      }
    }
  }

  // ---- restore, per page: the contiguous API re-derives the key chain per call ----
  std::vector<uint8_t> out(page_bytes);
  uint64_t perpage_pages = 0;
  t0 = std::chrono::steady_clock::now();
  for (uint32_t r = 0; r < restore_reqs; ++r) {
    const std::vector<uint32_t> tokens = Prompt(r, a);
    const LookupResult hit = flow->Lookup(tokens, "bench");
    for (uint32_t p = 0; p < hit.matched_pages; ++p) {
      if (flow->GetPage(tokens, p, out.data(), page_bytes, "bench").ok()) perpage_pages++;
    }
  }
  t1 = std::chrono::steady_clock::now();
  const double perpage_s = Seconds(t0, t1);

  std::printf("fill    requests=%u matched_pages=%llu stored_pages=%llu refused=%llu "
              "evictions=%llu seconds=%.4f us_per_request=%.3f\n",
              a.requests, static_cast<unsigned long long>(fill_matched),
              static_cast<unsigned long long>(fill_stored),
              static_cast<unsigned long long>(fill_refused),
              static_cast<unsigned long long>(flow->metrics().evictions.load()), fill_s,
              fill_s * 1e6 / a.requests);
  std::printf("match   prompts=%u matched_pages=%llu seconds=%.4f us_per_prompt=%.3f "
              "ns_per_page=%.1f\n",
              a.requests, static_cast<unsigned long long>(match_matched), match_s,
              match_s * 1e6 / a.requests,
              match_matched ? match_s * 1e9 / static_cast<double>(match_matched) : 0.0);
  std::printf("restore prompts=%u restored_pages=%llu seconds=%.4f us_per_prompt=%.3f "
              "us_per_page=%.3f MBps=%.1f\n",
              restore_reqs, static_cast<unsigned long long>(restored_pages), restore_s,
              restore_s * 1e6 / restore_reqs,
              restored_pages ? restore_s * 1e6 / static_cast<double>(restored_pages) : 0.0,
              restore_s > 0 ? static_cast<double>(restored_pages) * page_bytes / restore_s / 1e6
                            : 0.0);
  std::printf("restore_perpage prompts=%u restored_pages=%llu seconds=%.4f us_per_page=%.3f\n",
              restore_reqs, static_cast<unsigned long long>(perpage_pages), perpage_s,
              perpage_pages ? perpage_s * 1e6 / static_cast<double>(perpage_pages) : 0.0);
  return 0;
}
