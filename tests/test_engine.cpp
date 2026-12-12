// End-to-end engine tests against a mock paged KV cache.
//
// The mock plays the role of a vLLM/SGLang worker: it owns one tensor per
// layer, addresses blocks as `block * block_bytes`, and hands the engine a
// per-token slot mapping. Pages are filled with a pattern derived from the
// prompt and the page index, so a restore can be checked byte for byte.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "kvflow/engine.h"
#include "kvflow/layout.h"
#include "testing.h"

using namespace kvflow;

namespace {

struct TempDir {
  std::string path;
  TempDir() {
    char tmpl[] = "/tmp/kvflow-engine-XXXXXX";
    const char* p = mkdtemp(tmpl);
    path = p != nullptr ? p : "";
  }
  ~TempDir() {
    if (path.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

KvLayout SmallLayout(uint32_t kv_split) {
  KvLayout l;
  l.num_layers = 2;
  l.num_kv_heads = 2;
  l.head_dim = 8;
  l.block_tokens = 16;
  l.dtype_bytes = 2;
  l.kv_split = kv_split;
  l.device = 0;
  return l;
}

std::vector<uint32_t> Prompt(uint32_t seed, size_t n) {
  std::vector<uint32_t> t(n);
  uint32_t x = seed * 2654435761u + 12345;
  for (size_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    t[i] = x >> 8;
  }
  return t;
}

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

  // Deterministic content for one block, as if the model had just computed it.
  void Fill(uint64_t block, uint32_t seed) {
    for (size_t t = 0; t < tensors_.size(); ++t) {
      uint8_t* p = tensors_[t].data() + block * layout_.block_bytes();
      uint32_t x = seed * 2246822519u + static_cast<uint32_t>(t) * 97 + 1;
      for (uint64_t i = 0; i < layout_.block_bytes(); ++i) {
        x = x * 1664525u + 1013904223u;
        p[i] = static_cast<uint8_t>(x >> 24);
      }
    }
  }

  bool Matches(uint64_t block, uint32_t seed) const {
    for (size_t t = 0; t < tensors_.size(); ++t) {
      const uint8_t* p = tensors_[t].data() + block * layout_.block_bytes();
      uint32_t x = seed * 2246822519u + static_cast<uint32_t>(t) * 97 + 1;
      for (uint64_t i = 0; i < layout_.block_bytes(); ++i) {
        x = x * 1664525u + 1013904223u;
        if (p[i] != static_cast<uint8_t>(x >> 24)) return false;
      }
    }
    return true;
  }

  void Zero(uint64_t block) {
    for (auto& t : tensors_) {
      std::memset(t.data() + block * layout_.block_bytes(), 0, layout_.block_bytes());
    }
  }

  void ZeroAll() {
    for (auto& t : tensors_) std::fill(t.begin(), t.end(), 0);
  }

  uint32_t blocks() const { return blocks_; }

 private:
  KvLayout layout_;
  uint32_t blocks_;
  std::vector<std::vector<uint8_t>> tensors_;
  std::vector<const void*> ptrs_;
};

std::vector<int64_t> SlotMap(uint32_t first_block, uint32_t n_pages, uint32_t block_tokens) {
  std::vector<int64_t> m;
  m.reserve(static_cast<size_t>(n_pages) * block_tokens);
  for (uint32_t p = 0; p < n_pages; ++p) {
    for (uint32_t i = 0; i < block_tokens; ++i) {
      m.push_back(static_cast<int64_t>(first_block + p) * block_tokens + i);
    }
  }
  return m;
}

EngineConfig BaseConfig(const std::string& ssd_dir) {
  EngineConfig cfg;
  cfg.ns = "engine-test";
  cfg.chunk_tokens = 16;
  cfg.tier_bytes[static_cast<int>(TierKind::Host)] = 1u << 20;  // 512 pages
  cfg.tier_bytes[static_cast<int>(TierKind::Ssd)] = 4u << 20;
  cfg.ssd_dir = ssd_dir;
  cfg.trace_capacity = 4096;
  cfg.o_direct = false;  // the mock runs on whatever filesystem /tmp is
  cfg.hugepage = false;
  return cfg;
}

bool Contains(const std::string& hay, const char* needle) {
  return hay.find(needle) != std::string::npos;
}

// Minimal HTTP GET against the dashboard server.
std::string HttpGet(int port, const char* path, const char* method = "GET",
                    int* status_out = nullptr) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return std::string();
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return std::string();
  }
  std::string req = std::string(method) + " " + path + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
  send(fd, req.data(), req.size(), 0);

  std::string out;
  char buf[4096];
  ssize_t rc;
  while ((rc = recv(fd, buf, sizeof(buf), 0)) > 0) out.append(buf, static_cast<size_t>(rc));
  close(fd);

  if (status_out != nullptr) {
    *status_out = 0;
    size_t sp = out.find(' ');
    if (sp != std::string::npos) *status_out = std::atoi(out.c_str() + sp + 1);
  }
  size_t body = out.find("\r\n\r\n");
  return body == std::string::npos ? std::string() : out.substr(body + 4);
}

}  // namespace

TEST(engine_stores_and_restores_pages_byte_exactly) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;

  KvLayout layout = SmallLayout(0);
  CHECK_EQ(layout.block_bytes(), 1024u);
  CHECK_EQ(layout.page_bytes(), 2048u);
  CHECK(flow->SetLayout(layout).ok());
  CHECK_EQ(flow->page_bytes(), 2048u);

  MockCache cache(layout, 32);
  std::vector<uint32_t> tokens = Prompt(1, 40);  // 2 complete pages + an 8-token tail
  cache.Fill(0, 100);
  cache.Fill(1, 101);

  std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "req-1").ok());
  CHECK_EQ(flow->metrics().store_pages.load(), 2u);

  // The tail is not a page, so nothing was stored for it.
  LookupResult hit = flow->Lookup(tokens, "req-2");
  CHECK_EQ(hit.matched_pages, 2u);
  CHECK_EQ(hit.total_pages, 3u);
  CHECK_EQ(hit.has_tail, 1u);
  CHECK_EQ(hit.matched_tokens, 32u);
  CHECK_EQ(hit.keys.size(), 2u);
  CHECK(hit.tier_mask != 0);

  // Restore into different blocks and compare.
  cache.ZeroAll();
  std::vector<int64_t> restore = SlotMap(10, 2, layout.block_tokens);
  CHECK(flow->LoadPaged(cache.view(), tokens, restore.data(), "req-2").ok());
  CHECK(cache.Matches(10, 100));
  CHECK(cache.Matches(11, 101));
  CHECK(!cache.Matches(10, 101));
  CHECK_EQ(flow->metrics().load_pages.load(), 2u);
  CHECK_EQ(flow->metrics().load_bytes.load(), 4096u);
}

TEST(engine_matches_only_the_shared_prefix) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  MockCache cache(layout, 16);

  std::vector<uint32_t> a = Prompt(2, 48);  // 3 pages
  for (uint32_t i = 0; i < 3; ++i) cache.Fill(i, 200 + i);
  std::vector<int64_t> slots = SlotMap(0, 3, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), a, slots.data(), 0, "a").ok());

  // Same first page, then different tokens.
  std::vector<uint32_t> b = Prompt(3, 48);
  for (size_t i = 0; i < 16; ++i) b[i] = a[i];
  CHECK_EQ(flow->Lookup(b, "b").matched_pages, 1u);

  // Same first two pages, different tail.
  std::vector<uint32_t> c = Prompt(4, 48);
  for (size_t i = 0; i < 32; ++i) c[i] = a[i];
  LookupResult rc = flow->Lookup(c, "c");
  CHECK_EQ(rc.matched_pages, 2u);
  CHECK_EQ(rc.matched_tokens, 32u);

  // Nothing in common.
  CHECK_EQ(flow->Lookup(Prompt(5, 48), "d").matched_pages, 0u);

  // A longer prompt that extends a cached one reuses the cached prefix and
  // only has to publish the new pages.
  std::vector<uint32_t> longer = a;
  longer.insert(longer.end(), a.begin(), a.begin() + 16);
  for (uint32_t i = 0; i < 4; ++i) cache.Fill(i, 200 + i);
  std::vector<int64_t> slots4 = SlotMap(0, 4, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), longer, slots4.data(), 3, "longer").ok());
  CHECK_EQ(flow->Lookup(longer, "longer").matched_pages, 4u);
  CHECK_EQ(flow->metrics().store_pages.load(), 4u);  // 3 + the one new page
}

TEST(engine_restores_through_the_async_pipeline) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  cfg.async_load = true;
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  MockCache cache(layout, 32);

  std::vector<uint32_t> tokens = Prompt(6, 64);  // 4 pages
  for (uint32_t i = 0; i < 4; ++i) cache.Fill(i, 300 + i);
  std::vector<int64_t> slots = SlotMap(0, 4, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "store").ok());
  flow->Flush();
  cache.ZeroAll();

  std::vector<int64_t> restore = SlotMap(20, 4, layout.block_tokens);
  int64_t handle = flow->SubmitLoadPaged(cache.view(), tokens, restore.data(), "async");
  CHECK(handle > 0);
  CHECK(flow->Wait(handle).ok());
  for (uint32_t i = 0; i < 4; ++i) CHECK(cache.Matches(20 + i, 300 + i));

  // An unknown handle is an error, not a crash.
  CHECK(!flow->Wait(handle + 1000).ok());

  // Restoring a prompt that is not cached is a no-op, not a failure.
  std::vector<uint32_t> miss = Prompt(7, 64);
  CHECK(flow->LoadPaged(cache.view(), miss, restore.data(), "miss").ok());
  CHECK_EQ(flow->metrics().load_pages.load(), 4u);
}

TEST(engine_evicts_and_keeps_every_prefix_reachable) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  // Four host pages and eight ssd pages: far too small for the workload below.
  cfg.tier_bytes[static_cast<int>(TierKind::Host)] = 4 * 2048;
  cfg.tier_bytes[static_cast<int>(TierKind::Ssd)] = 8 * 2048;
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  MockCache cache(layout, 8);

  for (uint32_t p = 0; p < 40; ++p) {
    std::vector<uint32_t> tokens = Prompt(1000 + p, 32);  // 2 pages each
    cache.Fill(0, 4000 + p);
    cache.Fill(1, 5000 + p);
    std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
    flow->StorePaged(cache.view(), tokens, slots.data(), 0, "fill");
    flow->Flush();

    // Prefix safety: whatever survived, no page may point at a parent that is
    // gone, otherwise a restore could not walk the chain.
    std::string tree = flow->TreeJson(4096);
    std::vector<std::string> ids;
    size_t pos = 0;
    while ((pos = tree.find("\"id\":\"", pos)) != std::string::npos) {
      size_t start = pos + 6;
      ids.push_back(tree.substr(start, tree.find('"', start) - start));
      pos = start;
    }
    size_t ppos = 0;
    while ((ppos = tree.find("\"parent\":\"", ppos)) != std::string::npos) {
      size_t start = ppos + 10;
      std::string parent = tree.substr(start, tree.find('"', start) - start);
      ppos = start;
      if (parent.empty()) continue;
      bool found = false;
      for (const std::string& id : ids) {
        if (id == parent) {
          found = true;
          break;
        }
      }
      CHECK(found);
    }
  }

  CHECK(flow->metrics().evictions.load() > 0);
  // A lookup must never report a page whose ancestors are missing.
  for (uint32_t p = 0; p < 40; ++p) {
    LookupResult r = flow->Lookup(Prompt(1000 + p, 32), "probe");
    CHECK(r.matched_pages == 0u || r.matched_pages == 1u || r.matched_pages == 2u);
  }
}

TEST(engine_write_behind_lands_and_survives_a_restart) {
  TempDir dir;
  KvLayout layout = SmallLayout(0);
  std::vector<uint32_t> tokens = Prompt(8, 48);  // 3 pages

  {
    EngineConfig cfg = BaseConfig(dir.path);
    cfg.write_behind = true;
    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
    CHECK(st.ok());
    if (flow == nullptr) return;
    CHECK(flow->SetLayout(layout).ok());
    MockCache cache(layout, 8);
    for (uint32_t i = 0; i < 3; ++i) cache.Fill(i, 600 + i);
    std::vector<int64_t> slots = SlotMap(0, 3, layout.block_tokens);
    CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "wb").ok());
    flow->Flush();
    CHECK_EQ(flow->metrics().pending_writes.load(), 0u);
    CHECK(flow->metrics().io_write_ops.load() >= 3u);
  }

  // A new process over the same directory rebuilds the directory from the
  // record headers and can serve the pages again.
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  CHECK(flow->SetLayout(layout).ok());
  CHECK_EQ(flow->recovered_records(), 3u);

  LookupResult hit = flow->Lookup(tokens, "after-restart");
  CHECK_EQ(hit.matched_pages, 3u);

  MockCache cache(layout, 8);
  std::vector<int64_t> restore = SlotMap(0, 3, layout.block_tokens);
  CHECK(flow->LoadPaged(cache.view(), tokens, restore.data(), "after-restart").ok());
  for (uint32_t i = 0; i < 3; ++i) CHECK(cache.Matches(i, 600 + i));

  // The pages came from the ssd tier and were promoted into host memory.
  CHECK(flow->metrics().promotions.load() >= 3u);
  CHECK(flow->metrics().tiers[static_cast<int>(TierKind::Ssd)].read_bytes.load() > 0);
}

namespace {

// Every file under a directory, name -> contents. Used to prove that a foreign
// layout left the directory byte for byte alone.
std::map<std::string, std::string> SnapshotDir(const std::string& path) {
  std::map<std::string, std::string> out;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(path, ec)) {
    if (!entry.is_regular_file()) continue;
    std::ifstream in(entry.path(), std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    out[entry.path().filename().string()] = ss.str();
  }
  return out;
}

}  // namespace

TEST(engine_leaves_a_foreign_ssd_directory_untouched) {
  TempDir dir;
  KvLayout fused = SmallLayout(0);
  KvLayout split = SmallLayout(1);
  std::vector<uint32_t> tokens = Prompt(21, 48);  // 3 pages

  {
    EngineConfig cfg = BaseConfig(dir.path);
    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
    CHECK(st.ok());
    if (flow == nullptr) return;
    CHECK(flow->SetLayout(fused).ok());
    MockCache cache(fused, 8);
    for (uint32_t i = 0; i < 3; ++i) cache.Fill(i, 700 + i);
    std::vector<int64_t> slots = SlotMap(0, 3, fused.block_tokens);
    CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "owner").ok());
    flow->Flush();
  }

  const std::string ns_dir = dir.path + "/engine-test";
  const auto before = SnapshotDir(ns_dir);
  CHECK(before.count("layout.fingerprint") == 1u);
  CHECK(before.count("seg-000000.kvf") == 1u);

  // A different layout over the same directory must not recover, and must not
  // write either: its pages would land beside the owner's records under the
  // same keys, and the owner would then serve the mixture as its own.
  {
    EngineConfig cfg = BaseConfig(dir.path);
    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
    CHECK(st.ok());
    if (flow == nullptr) return;
    CHECK(flow->SetLayout(split).ok());
    CHECK(flow->recovery_skipped_layout());
    CHECK_EQ(flow->recovered_records(), 0u);
    CHECK(Contains(flow->MetricsJson(), "\"kind\":\"ssd\",\"enabled\":false"));

    MockCache cache(split, 8);
    for (uint32_t i = 0; i < 3; ++i) cache.Fill(i, 800 + i);
    std::vector<int64_t> slots = SlotMap(0, 3, split.block_tokens);
    CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "foreign").ok());
    flow->Flush();
    CHECK_EQ(flow->metrics().tiers[static_cast<int>(TierKind::Ssd)].writes.load(), 0u);
  }

  CHECK(SnapshotDir(ns_dir) == before);

  // The layout that owns the directory still recovers exactly what it wrote.
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  CHECK(flow->SetLayout(fused).ok());
  CHECK(!flow->recovery_skipped_layout());
  CHECK_EQ(flow->recovered_records(), 3u);

  MockCache cache(fused, 8);
  std::vector<int64_t> restore = SlotMap(0, 3, fused.block_tokens);
  CHECK(flow->LoadPaged(cache.view(), tokens, restore.data(), "owner-again").ok());
  for (uint32_t i = 0; i < 3; ++i) CHECK(cache.Matches(i, 700 + i));
}

TEST(engine_ignores_records_with_no_fingerprint) {
  TempDir dir;
  KvLayout layout = SmallLayout(0);
  std::vector<uint32_t> tokens = Prompt(22, 32);  // 2 pages

  {
    EngineConfig cfg = BaseConfig(dir.path);
    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
    CHECK(st.ok());
    if (flow == nullptr) return;
    CHECK(flow->SetLayout(layout).ok());
    MockCache cache(layout, 8);
    for (uint32_t i = 0; i < 2; ++i) cache.Fill(i, 950 + i);
    std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
    CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "writer").ok());
    flow->Flush();
  }

  // Records nobody can attribute to a layout: the fingerprint is gone.
  const std::string ns_dir = dir.path + "/engine-test";
  std::error_code ec;
  std::filesystem::remove(ns_dir + "/layout.fingerprint", ec);
  const auto before = SnapshotDir(ns_dir);

  {
    EngineConfig cfg = BaseConfig(dir.path);
    Status st;
    std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
    CHECK(st.ok());
    if (flow == nullptr) return;
    CHECK(flow->SetLayout(layout).ok());
    CHECK(flow->recovery_skipped_layout());
    CHECK_EQ(flow->recovered_records(), 0u);
    CHECK_EQ(flow->Lookup(tokens, "unknown").matched_pages, 0u);
  }
  CHECK(SnapshotDir(ns_dir) == before);

  // With the SSD tier as the only tier, a foreign directory is a hard error
  // rather than a silently cache-less engine.
  EngineConfig cfg = BaseConfig(dir.path);
  cfg.tier_bytes[static_cast<int>(TierKind::Host)] = 0;
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  Status layout_st = flow->SetLayout(layout);
  CHECK(!layout_st.ok());
  CHECK(layout_st.code == StatusCode::Layout);
}

TEST(engine_put_and_get_a_single_page) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  cfg.tier_bytes[static_cast<int>(TierKind::Ssd)] = 0;
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());

  std::vector<uint32_t> tokens = Prompt(9, 32);
  std::vector<uint8_t> page(flow->page_bytes()), back(flow->page_bytes());
  for (size_t i = 0; i < page.size(); ++i) page[i] = static_cast<uint8_t>(i * 7 + 3);

  CHECK(flow->PutPage(tokens, 0, page.data(), page.size(), "put").ok());
  CHECK(flow->PutPage(tokens, 1, page.data(), page.size(), "put").ok());
  CHECK(flow->GetPage(tokens, 1, back.data(), back.size(), "get").ok());
  CHECK(std::memcmp(page.data(), back.data(), page.size()) == 0);

  // Wrong sizes, unknown pages and out-of-range indices are refused.
  CHECK(!flow->PutPage(tokens, 0, page.data(), page.size() - 1, "put").ok());
  CHECK(!flow->GetPage(tokens, 5, back.data(), back.size(), "get").ok());
  CHECK(flow->GetPage(Prompt(10, 32), 0, back.data(), back.size(), "get").code ==
        StatusCode::Miss);
}

TEST(engine_handles_a_split_kv_layout) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(1);  // separate K and V tensors, as in SGLang
  CHECK_EQ(layout.page_bytes(), 2048u);
  CHECK(flow->SetLayout(layout).ok());

  MockCache cache(layout, 16);
  std::vector<uint32_t> tokens = Prompt(11, 32);
  cache.Fill(0, 700);
  cache.Fill(1, 701);
  std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "split").ok());
  cache.ZeroAll();
  std::vector<int64_t> restore = SlotMap(8, 2, layout.block_tokens);
  CHECK(flow->LoadPaged(cache.view(), tokens, restore.data(), "split").ok());
  CHECK(cache.Matches(8, 700));
  CHECK(cache.Matches(9, 701));
}

TEST(engine_refuses_inconsistent_geometry) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;

  MockCache cache(SmallLayout(0), 8);
  std::vector<uint32_t> tokens = Prompt(12, 32);
  std::vector<int64_t> slots = SlotMap(0, 2, 16);

  // Nothing works before the layout is known.
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "early").code ==
        StatusCode::State);

  KvLayout wrong = SmallLayout(0);
  wrong.block_tokens = 8;  // does not match chunk_tokens
  CHECK(flow->SetLayout(wrong).code == StatusCode::Layout);

  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  CHECK(flow->SetLayout(layout).code == StatusCode::State);  // only once

  // A view that does not match the layout is refused.
  MockCache other(SmallLayout(1), 8);
  CHECK(flow->StorePaged(other.view(), tokens, slots.data(), 0, "mismatch").code ==
        StatusCode::Layout);

  // A slot mapping that does not cover the pages is refused.
  std::vector<int64_t> short_map(16, 0);
  CHECK(!flow->StorePaged(cache.view(), tokens, short_map.data(), 0, "short").ok());

  // A page that does not start on a block boundary is refused.
  std::vector<int64_t> skewed = SlotMap(0, 2, 16);
  skewed[16] += 1;
  CHECK(!flow->StorePaged(cache.view(), tokens, skewed.data(), 0, "skewed").ok());
}

TEST(engine_reports_metrics_trace_and_tree) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  MockCache cache(layout, 16);

  std::vector<uint32_t> tokens = Prompt(13, 32);
  cache.Fill(0, 800);
  cache.Fill(1, 801);
  std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "json").ok());
  flow->Lookup(tokens, "json");
  flow->Flush();

  std::string metrics = flow->MetricsJson();
  CHECK(Contains(metrics, "\"lookups\":1"));
  CHECK(Contains(metrics, "\"lookup_pages_hit\":2"));
  CHECK(Contains(metrics, "\"host\""));
  CHECK(Contains(metrics, "\"ssd\""));
  CHECK(Contains(metrics, "\"page_bytes\":2048"));
  CHECK(Contains(metrics, "\"eviction_policy\":\"lru\""));
  CHECK(Contains(metrics, "\"engine\":"));
  CHECK(Contains(metrics, "\"tier_residency\""));

  std::string trace = flow->TraceJson(0, 100);
  CHECK(Contains(trace, "\"events\""));
  CHECK(Contains(trace, "lookup"));
  CHECK(Contains(trace, "store"));

  std::string tree = flow->TreeJson(16);
  CHECK(Contains(tree, "\"nodes\":["));
  CHECK(Contains(tree, "\"depth\":1"));

  std::string snapshot = flow->SnapshotJson();
  CHECK(Contains(snapshot, "\"metrics\":"));
  CHECK(Contains(snapshot, "\"trace\":"));
  CHECK(Contains(snapshot, "\"tree\":"));
}

TEST(engine_serves_the_dashboard_over_http) {
  TempDir dir;
  EngineConfig cfg = BaseConfig(dir.path);
  cfg.web_root = "web";  // the repository's dashboard, when tests run from its root
  Status st;
  std::unique_ptr<KvFlow> flow = KvFlow::Create(cfg, &st);
  CHECK(st.ok());
  if (flow == nullptr) return;
  KvLayout layout = SmallLayout(0);
  CHECK(flow->SetLayout(layout).ok());
  MockCache cache(layout, 8);
  std::vector<uint32_t> tokens = Prompt(14, 32);
  cache.Fill(0, 900);
  cache.Fill(1, 901);
  std::vector<int64_t> slots = SlotMap(0, 2, layout.block_tokens);
  CHECK(flow->StorePaged(cache.view(), tokens, slots.data(), 0, "http").ok());

  CHECK(flow->StartHttp("127.0.0.1", 0).ok());
  int port = flow->HttpPort();
  CHECK(port > 0);
  if (port <= 0) return;

  int status = 0;
  std::string health = HttpGet(port, "/api/health", "GET", &status);
  CHECK_EQ(status, 200);
  CHECK(Contains(health, "\"ok\":true"));

  status = 0;
  std::string metrics = HttpGet(port, "/api/metrics", "GET", &status);
  CHECK_EQ(status, 200);
  CHECK(Contains(metrics, "\"lookups\""));

  status = 0;
  std::string trace = HttpGet(port, "/api/trace?since=0&limit=50", "GET", &status);
  CHECK_EQ(status, 200);
  CHECK(Contains(trace, "\"events\""));

  status = 0;
  CHECK_EQ(HttpGet(port, "/api/tree?max_nodes=8", "GET", &status).size() > 0u, true);
  CHECK_EQ(status, 200);

  status = 0;
  std::string snapshot = HttpGet(port, "/api/snapshot", "GET", &status);
  CHECK_EQ(status, 200);
  CHECK(Contains(snapshot, "\"tree\""));

  status = 0;
  HttpGet(port, "/nope", "GET", &status);
  CHECK_EQ(status, 404);

  status = 0;
  HttpGet(port, "/api/metrics", "POST", &status);
  CHECK_EQ(status, 405);

  status = 0;
  std::string index = HttpGet(port, "/", "GET", &status);
  if (std::filesystem::exists("web/index.html")) {
    CHECK_EQ(status, 200);
    CHECK(Contains(index, "<html"));
  }

  flow->StopHttp();
  CHECK_EQ(flow->HttpPort(), 0);
}
