// The C ABI is what the Python adapter binds with ctypes, so it is tested as
// a C surface: plain structs, status codes and caller-owned buffers.
#include <cstring>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "kvflow/c_api.h"
#include "testing.h"

namespace {

struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/kvflow-capi-XXXXXX";
    const char* p = mkdtemp(tmpl);
    path = p != nullptr ? p : "";
  }
  ~TempDir() {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct MockCache {
  kvc_layout_t layout{};
  std::vector<std::vector<uint8_t>> tensors;
  std::vector<const void*> ptrs;

  MockCache(uint32_t layers, uint32_t heads, uint32_t dim, uint32_t block_tokens,
            uint32_t dtype_bytes, uint32_t kv_split, uint32_t blocks) {
    layout.num_layers = layers;
    layout.num_kv_heads = heads;
    layout.head_dim = dim;
    layout.block_tokens = block_tokens;
    layout.dtype_bytes = dtype_bytes;
    layout.kv_split = kv_split;
    layout.device = 0;
    uint64_t block_bytes = static_cast<uint64_t>(heads) * block_tokens * dim * dtype_bytes *
                           (kv_split ? 1 : 2);
    size_t n = kv_split ? layers * 2 : layers;
    tensors.assign(n, std::vector<uint8_t>(blocks * block_bytes, 0));
    for (auto& t : tensors) ptrs.push_back(t.data());
  }

  uint64_t block_bytes() const {
    return static_cast<uint64_t>(layout.num_kv_heads) * layout.block_tokens * layout.head_dim *
           layout.dtype_bytes * (layout.kv_split ? 1 : 2);
  }

  kvc_paged_view_t view() {
    kvc_paged_view_t v{};
    v.ptrs = ptrs.data();
    v.num_layers = layout.num_layers;
    v.block_tokens = layout.block_tokens;
    v.block_bytes = block_bytes();
    v.kv_split = layout.kv_split;
    v.device = 0;
    return v;
  }

  void Fill(uint64_t block, uint32_t seed) {
    for (size_t t = 0; t < tensors.size(); ++t) {
      uint8_t* p = tensors[t].data() + block * block_bytes();
      uint32_t x = seed * 2246822519u + static_cast<uint32_t>(t) * 131 + 7;
      for (uint64_t i = 0; i < block_bytes(); ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = static_cast<uint8_t>(x >> 24);
      }
    }
  }

  bool Matches(uint64_t block, uint32_t seed) const {
    for (size_t t = 0; t < tensors.size(); ++t) {
      const uint8_t* p = tensors[t].data() + block * block_bytes();
      uint32_t x = seed * 2246822519u + static_cast<uint32_t>(t) * 131 + 7;
      for (uint64_t i = 0; i < block_bytes(); ++i) {
        x = x * 1664525u + 1013904223u;
        if (p[i] != static_cast<uint8_t>(x >> 24)) return false;
      }
    }
    return true;
  }

  void ZeroAll() {
    for (auto& t : tensors) std::fill(t.begin(), t.end(), 0);
  }
};

std::vector<uint32_t> Prompt(uint32_t seed, size_t n) {
  std::vector<uint32_t> t(n);
  uint32_t x = seed * 2654435761u + 999;
  for (size_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    t[i] = x >> 8;
  }
  return t;
}

std::vector<int64_t> SlotMap(uint32_t first_block, uint32_t n_pages, uint32_t block_tokens) {
  std::vector<int64_t> m;
  for (uint32_t p = 0; p < n_pages; ++p) {
    for (uint32_t i = 0; i < block_tokens; ++i) {
      m.push_back(static_cast<int64_t>(first_block + p) * block_tokens + i);
    }
  }
  return m;
}

std::string JsonOf(kvc_engine_t* e, size_t (*size_fn)(kvc_engine_t*),
                   size_t (*fill_fn)(kvc_engine_t*, char*, size_t)) {
  size_t need = size_fn(e);
  if (need == 0) return std::string();
  std::vector<char> buf(need);
  size_t got = fill_fn(e, buf.data(), buf.size());
  CHECK_EQ(got, need);
  return std::string(buf.data());
}

}  // namespace

TEST(c_api_stores_looks_up_and_restores_pages) {
  TempDir dir;
  kvc_config_t cfg;
  kvc_config_defaults(&cfg);
  cfg.namespace_ = "capi-test";
  cfg.chunk_tokens = 16;
  cfg.host_bytes = 1u << 20;
  cfg.ssd_bytes = 2u << 20;
  cfg.ssd_dir = dir.path.c_str();
  cfg.o_direct = 0;
  cfg.hugepage = 0;

  kvc_engine_t* e = kvc_create(&cfg);
  CHECK(e != nullptr);
  if (e == nullptr) return;

  MockCache cache(2, 2, 8, 16, 2, 0, 32);
  CHECK_EQ(kvc_set_layout(e, &cache.layout), KVC_OK);
  CHECK_EQ(kvc_page_bytes(e), 2048u);

  std::vector<uint32_t> tokens = Prompt(21, 32);  // 2 pages
  cache.Fill(0, 1100);
  cache.Fill(1, 1101);
  kvc_paged_view_t view = cache.view();
  std::vector<int64_t> slots = SlotMap(0, 2, 16);
  CHECK_EQ(kvc_store_paged(e, &view, tokens.data(), tokens.size(), slots.data(), 0), KVC_OK);
  CHECK_EQ(kvc_flush(e), KVC_OK);

  kvc_lookup_result_t res{};
  CHECK_EQ(kvc_lookup(e, tokens.data(), tokens.size(), &res), KVC_OK);
  CHECK_EQ(res.matched_pages, 2u);
  CHECK_EQ(res.matched_tokens, 32u);
  CHECK_EQ(res.total_pages, 2u);
  CHECK_EQ(res.has_tail, 0u);
  CHECK(res.tier_mask != 0);

  // The matched keys are exported as concatenated 32-character hex strings.
  char hex[256];
  CHECK_EQ(kvc_lookup_keys(e, tokens.data(), tokens.size(), hex, sizeof(hex)), KVC_OK);
  CHECK_EQ(std::strlen(hex), 64u);

  // Deriving keys for a prompt that was never stored still works, which is
  // what lets an adapter label pages before the engine has seen them.
  std::vector<uint32_t> other = Prompt(22, 32);
  CHECK_EQ(kvc_derive_keys(e, other.data(), other.size(), hex, sizeof(hex)), KVC_OK);
  CHECK_EQ(std::strlen(hex), 64u);
  CHECK(std::string(hex) != std::string(64, '0'));

  cache.ZeroAll();
  std::vector<int64_t> restore = SlotMap(16, 2, 16);
  CHECK_EQ(kvc_load_paged(e, &view, tokens.data(), tokens.size(), restore.data()), KVC_OK);
  CHECK(cache.Matches(16, 1100));
  CHECK(cache.Matches(17, 1101));

  // The asynchronous variant returns a handle that Wait() resolves.
  cache.ZeroAll();
  int64_t handle =
      kvc_submit_load_paged(e, &view, tokens.data(), tokens.size(), restore.data());
  CHECK(handle > 0);
  CHECK_EQ(kvc_wait(e, handle), KVC_OK);
  CHECK(cache.Matches(16, 1100));

  // A single page round-trips through the contiguous API.
  std::vector<uint8_t> page(kvc_page_bytes(e)), back(kvc_page_bytes(e));
  for (size_t i = 0; i < page.size(); ++i) page[i] = static_cast<uint8_t>(i * 13 + 1);
  CHECK_EQ(kvc_put_page(e, other.data(), other.size(), 0, page.data(), page.size()), KVC_OK);
  CHECK_EQ(kvc_get_page(e, other.data(), other.size(), 0, back.data(), back.size()), KVC_OK);
  CHECK(std::memcmp(page.data(), back.data(), page.size()) == 0);

  std::string metrics = JsonOf(e, kvc_metrics_json_size, kvc_metrics_json);
  CHECK(metrics.find("\"lookups\":") != std::string::npos);
  CHECK(metrics.find("\"page_bytes\":2048") != std::string::npos);

  size_t trace_need = kvc_trace_json_size(e, 0, 100);
  std::vector<char> trace(trace_need);
  CHECK_EQ(kvc_trace_json(e, trace.data(), trace.size(), 0, 100), trace_need);
  CHECK(std::string(trace.data()).find("\"events\"") != std::string::npos);

  size_t tree_need = kvc_tree_json_size(e, 32);
  std::vector<char> tree(tree_need);
  CHECK_EQ(kvc_tree_json(e, tree.data(), tree.size(), 32), tree_need);
  CHECK(std::string(tree.data()).find("\"nodes\"") != std::string::npos);

  // A buffer that is too small truncates and still reports the size needed.
  char small[16];
  size_t need = kvc_metrics_json(e, small, sizeof(small));
  CHECK(need > sizeof(small));
  CHECK_EQ(std::strlen(small), sizeof(small) - 1);

  kvc_destroy(e);
}

TEST(c_api_reports_errors_instead_of_crashing) {
  kvc_config_t cfg;
  kvc_config_defaults(&cfg);
  cfg.namespace_ = "capi-errors";
  cfg.host_bytes = 1u << 20;
  cfg.hugepage = 0;

  kvc_engine_t* e = kvc_create(&cfg);
  CHECK(e != nullptr);
  if (e == nullptr) return;

  MockCache cache(2, 2, 8, 16, 2, 0, 8);
  kvc_paged_view_t view = cache.view();
  std::vector<uint32_t> tokens = Prompt(23, 32);
  std::vector<int64_t> slots = SlotMap(0, 2, 16);

  // Using the engine before the layout is set is a state error, and the
  // message is available through kvc_last_error().
  CHECK_EQ(kvc_store_paged(e, &view, tokens.data(), tokens.size(), slots.data(), 0),
           KVC_ERR_STATE);
  CHECK(std::strlen(kvc_last_error()) > 0);

  kvc_layout_t wrong = cache.layout;
  wrong.block_tokens = 8;
  CHECK_EQ(kvc_set_layout(e, &wrong), KVC_ERR_LAYOUT);
  CHECK_EQ(kvc_set_layout(e, &cache.layout), KVC_OK);
  CHECK_EQ(kvc_set_layout(e, &cache.layout), KVC_ERR_STATE);

  // A page that was never stored is a miss, not a failure.
  std::vector<uint8_t> out(kvc_page_bytes(e));
  CHECK_EQ(kvc_get_page(e, tokens.data(), tokens.size(), 0, out.data(), out.size()),
           KVC_ERR_MISS);

  // Null arguments are rejected.
  CHECK_EQ(kvc_lookup(e, nullptr, 0, nullptr), KVC_ERR_INVALID);
  CHECK_EQ(kvc_load_paged(e, nullptr, tokens.data(), tokens.size(), slots.data()),
           KVC_ERR_INVALID);
  CHECK_EQ(kvc_wait(e, 12345), KVC_ERR_INVALID);

  // The dashboard can be started and stopped through the ABI.
  CHECK_EQ(kvc_start_http(e, "127.0.0.1", 0), KVC_OK);
  CHECK(kvc_http_port(e) > 0);
  CHECK_EQ(kvc_stop_http(e), KVC_OK);
  CHECK_EQ(kvc_http_port(e), 0);

  kvc_destroy(e);

  // Creating an engine with no tier at all fails cleanly.
  kvc_config_t empty;
  kvc_config_defaults(&empty);
  empty.namespace_ = "capi-empty";
  kvc_engine_t* none = kvc_create(&empty);
  CHECK(none == nullptr);
  CHECK(std::strlen(kvc_last_error()) > 0);
}
