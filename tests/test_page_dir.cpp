// Page directory: prefix safety, reservation accounting, pinning, replicas,
// recovery and introspection. The directory never moves bytes, so these tests
// use a tier that only hands out and takes back locations.
#include <atomic>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "kvflow/chunking.h"
#include "kvflow/hash.h"
#include "kvflow/page_dir.h"
#include "kvflow/tier.h"
#include "testing.h"

using namespace kvflow;

namespace {

class CountingTier final : public Tier {
 public:
  CountingTier(TierKind kind, uint32_t slots) : kind_(kind), slots_(slots) {}

  TierKind kind() const override { return kind_; }
  uint32_t slot_bytes() const override { return 4096; }
  uint64_t capacity_bytes() const override { return static_cast<uint64_t>(slots_) * 4096; }
  uint32_t slot_count() const override { return slots_; }
  uint32_t slots_used() const override { return live_; }

  uint64_t Acquire() override {
    ++live_;
    return next_++;
  }
  void Release(uint64_t) override {
    --live_;
    ++released_;
  }

  Status Read(uint64_t, void*, size_t) override { return Status::OK(); }
  Status Write(uint64_t, const void*, size_t) override { return Status::OK(); }
  void SubmitRead(uint64_t, void*, size_t, Target, IoDone done) override {
    if (done.fn != nullptr) done.fn(done.ctx, 0);
  }
  void SubmitWrite(uint64_t, const void*, size_t, IoDone done) override {
    if (done.fn != nullptr) done.fn(done.ctx, 0);
  }

  uint64_t released() const { return released_; }

 private:
  TierKind kind_;
  uint32_t slots_;
  uint32_t live_ = 0;
  uint64_t next_ = 0;
  uint64_t released_ = 0;
};

struct Fixture {
  CountingTier gpu{TierKind::Gpu, 64};
  CountingTier host{TierKind::Host, 64};
  CountingTier ssd{TierKind::Ssd, 64};
  // The directory indexes tiers by TierKind, exactly like the engine does.
  Tier* tiers[kNumTiers] = {&gpu, &host, &ssd, nullptr};
  PageDirectory::Options opt;
  std::unique_ptr<PageDirectory> dir;

  Fixture(uint32_t cap_host, uint32_t cap_ssd, uint32_t max_pages = 64,
          EvictionPolicy policy = EvictionPolicy::Lru) {
    opt.max_pages = max_pages;
    opt.page_bytes = 4096;
    opt.policy = policy;
    opt.tier_cap_pages[static_cast<int>(TierKind::Host)] = cap_host;
    opt.tier_cap_pages[static_cast<int>(TierKind::Ssd)] = cap_ssd;
    opt.start_ns = NowNs();
    dir = std::make_unique<PageDirectory>(opt, tiers);
  }

  // What the engine does around a store: reserve, take a location in every
  // tier that still needs one, then commit.
  Status Store(const Key128& key, const Key128& parent, uint32_t want,
               std::vector<PageRef>* evicted = nullptr) {
    PageDirectory::Reservation res;
    Status st = dir->Reserve(key, parent, want, &res, evicted);
    if (!st.ok()) return st;
    uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};
    uint32_t got = 0;
    for (int t = 0; t < kNumTiers; ++t) {
      if (!(want & (1u << t)) || dir->TierCap(t) == 0) continue;
      if (res.mask & (1u << t)) continue;  // the replica is already there
      loc[t] = tiers[t]->Acquire();
      got |= (1u << t);
    }
    dir->Commit(key, loc, got);
    return Status::OK();
  }
};

KeyChain ChainOf(const NamespaceHash& ns, uint32_t base, uint32_t pages, uint32_t page_tokens) {
  std::vector<uint32_t> tokens(static_cast<size_t>(pages) * page_tokens);
  for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = base + static_cast<uint32_t>(i);
  return DeriveChain(tokens, page_tokens, ns);
}

const uint32_t kHostBit = TierBit(TierKind::Host);
const uint32_t kSsdBit = TierBit(TierKind::Ssd);
const int kHostIdx = static_cast<int>(TierKind::Host);
const int kSsdIdx = static_cast<int>(TierKind::Ssd);

}  // namespace

TEST(directory_hides_pending_pages_until_commit) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 0);
  KeyChain chain = ChainOf(ns, 100, 1, 16);

  PageDirectory::Reservation res;
  std::vector<PageRef> evicted;
  CHECK(f.dir->Reserve(chain.keys[0], kZeroKey, kHostBit, &res, &evicted).ok());
  CHECK(!res.existed);
  CHECK_EQ(f.dir->Pages(), 1u);
  PageRef ref;
  CHECK(!f.dir->Find(chain.keys[0], &ref));  // reserved, not published

  uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};
  loc[kHostIdx] = f.host.Acquire();
  f.dir->Commit(chain.keys[0], loc, kHostBit);
  CHECK(f.dir->Find(chain.keys[0], &ref));
  CHECK_EQ(ref.loc[kHostIdx], loc[kHostIdx]);
  CHECK_EQ(ref.tier_mask, kHostBit);
  CHECK_EQ(ref.size, 4096u);
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 1u);

  // A second store of the same page keeps the replica it already has.
  PageDirectory::Reservation again;
  CHECK(f.dir->Reserve(chain.keys[0], kZeroKey, kHostBit, &again, &evicted).ok());
  CHECK(again.existed);
  CHECK_EQ(again.mask, kHostBit);
  CHECK_EQ(again.loc[kHostIdx], loc[kHostIdx]);
}

TEST(directory_abort_restores_the_previous_state) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 0);
  KeyChain chain = ChainOf(ns, 200, 1, 16);

  PageDirectory::Reservation res;
  std::vector<PageRef> evicted;
  CHECK(f.dir->Reserve(chain.keys[0], kZeroKey, kHostBit, &res, &evicted).ok());
  f.dir->Abort(chain.keys[0]);
  CHECK_EQ(f.dir->Pages(), 0u);
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 0u);
  PageRef ref;
  CHECK(!f.dir->Find(chain.keys[0], &ref));

  // The recycled slot must be usable and must not expose the aborted page.
  CHECK(f.dir->Reserve(chain.keys[0], kZeroKey, kHostBit, &res, &evicted).ok());
  uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};
  loc[kHostIdx] = f.host.Acquire();
  f.dir->Commit(chain.keys[0], loc, kHostBit);
  CHECK(f.dir->Find(chain.keys[0], &ref));
  CHECK_EQ(ref.loc[kHostIdx], loc[kHostIdx]);
}

TEST(directory_refuses_a_page_whose_parent_is_not_cached) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 0);
  KeyChain chain = ChainOf(ns, 300, 2, 16);

  PageDirectory::Reservation res;
  std::vector<PageRef> evicted;
  Status st = f.dir->Reserve(chain.keys[1], chain.keys[0], kHostBit, &res, &evicted);
  CHECK(!st.ok());
  CHECK(st.code == StatusCode::Miss);
  CHECK_EQ(f.dir->counters().rejected_missing_parent.load(), 1u);
  CHECK_EQ(f.dir->Pages(), 0u);

  // With the parent cached the child is accepted, and the parent stops being a
  // leaf, which is what keeps it out of the eviction heap.
  CHECK(f.Store(chain.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.Store(chain.keys[1], chain.keys[0], kHostBit).ok());

  std::vector<TreeNode> nodes;
  bool truncated = false;
  TreeStats stats;
  f.dir->ExportTree(16, &nodes, &truncated, &stats);
  CHECK_EQ(nodes.size(), 2u);
  CHECK_EQ(stats.leaves, 1u);
  CHECK_EQ(stats.roots, 1u);
  CHECK_EQ(stats.max_depth, 1u);
}

TEST(directory_evicts_a_leaf_and_keeps_the_prefix_reachable) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(4, 0);
  KeyChain a = ChainOf(ns, 400, 3, 16);  // a0 -> a1 -> a2
  KeyChain b = ChainOf(ns, 500, 1, 16);  // an unrelated root
  KeyChain c = ChainOf(ns, 600, 1, 16);

  CHECK(f.Store(a.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.Store(a.keys[1], a.keys[0], kHostBit).ok());
  CHECK(f.Store(a.keys[2], a.keys[1], kHostBit).ok());
  CHECK(f.Store(b.keys[0], kZeroKey, kHostBit).ok());
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 4u);

  std::vector<PageRef> evicted;
  CHECK(f.Store(c.keys[0], kZeroKey, kHostBit, &evicted).ok());
  CHECK_EQ(evicted.size(), 1u);
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 4u);

  PageRef ref;
  CHECK(f.dir->Find(a.keys[0], &ref));  // interior pages are never victims
  CHECK(f.dir->Find(a.keys[1], &ref));
  CHECK(f.dir->Find(c.keys[0], &ref));
  // Exactly one of the two leaves made room.
  bool a2 = f.dir->Find(a.keys[2], &ref);
  bool b0 = f.dir->Find(b.keys[0], &ref);
  CHECK(a2 != b0);
  CHECK_EQ(f.host.released(), 1u);
}

TEST(directory_rejection_evicts_nothing) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(1, 1);
  KeyChain a = ChainOf(ns, 700, 1, 16);
  KeyChain b = ChainOf(ns, 800, 1, 16);

  CHECK(f.Store(a.keys[0], kZeroKey, kHostBit | kSsdBit).ok());
  // Pin the only page of the ssd tier: making room there must fail, and the
  // victim already chosen for the host tier has to be put back.
  PageRef pinned;
  CHECK(f.dir->Pin(a.keys[0], &pinned));

  std::vector<PageRef> evicted;
  Status st = f.Store(b.keys[0], kZeroKey, kHostBit | kSsdBit, &evicted);
  CHECK(!st.ok());
  CHECK(st.code == StatusCode::NoMem);
  CHECK(evicted.empty());
  CHECK_EQ(f.dir->counters().rejected_no_room.load(), 1u);

  PageRef ref;
  CHECK(f.dir->Find(a.keys[0], &ref));
  CHECK_EQ(ref.tier_mask, kHostBit | kSsdBit);
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 1u);
  CHECK_EQ(f.dir->TierUsed(kSsdIdx), 1u);
  CHECK(!f.dir->Find(b.keys[0], &ref));
  f.dir->Unpin(a.keys[0]);
}

TEST(directory_never_evicts_a_pinned_page) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(2, 0);
  KeyChain a = ChainOf(ns, 900, 2, 16);

  CHECK(f.Store(a.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.Store(a.keys[1], a.keys[0], kHostBit).ok());

  PageRef ref;
  CHECK(f.dir->Pin(a.keys[1], &ref));  // the only leaf
  KeyChain b = ChainOf(ns, 1000, 1, 16);
  Status st = f.Store(b.keys[0], kZeroKey, kHostBit);
  CHECK(!st.ok());  // a0 is not a leaf and a1 is pinned
  CHECK_EQ(f.dir->TierUsed(kHostIdx), 2u);

  f.dir->Unpin(a.keys[1]);
  CHECK(f.Store(b.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.dir->Find(a.keys[0], &ref));
  CHECK(!f.dir->Find(a.keys[1], &ref));
  CHECK(f.dir->Find(b.keys[0], &ref));
}

TEST(directory_pin_many_is_all_or_nothing) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 0);
  KeyChain a = ChainOf(ns, 1100, 3, 16);
  CHECK(f.Store(a.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.Store(a.keys[1], a.keys[0], kHostBit).ok());

  std::vector<Key128> keys = {a.keys[0], a.keys[1], a.keys[2]};
  std::vector<PageRef> refs;
  CHECK(!f.dir->PinMany(keys, &refs));
  CHECK(refs.empty());

  keys.pop_back();
  CHECK(f.dir->PinMany(keys, &refs));
  CHECK_EQ(refs.size(), 2u);
  f.dir->UnpinMany(refs);

  // A page pinned with PinKey survives while it is still pending, which is what
  // keeps its bytes alive during a write-behind operation.
  PageDirectory::Reservation res;
  std::vector<PageRef> evicted;
  CHECK(f.dir->Reserve(a.keys[2], a.keys[1], kHostBit, &res, &evicted).ok());
  CHECK(f.dir->PinKey(a.keys[2]));
  f.dir->UnpinKey(a.keys[2]);
  f.dir->Abort(a.keys[2]);
}

TEST(directory_adds_replicas_without_losing_the_original) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 8);
  KeyChain a = ChainOf(ns, 1200, 1, 16);
  CHECK(f.Store(a.keys[0], kZeroKey, kHostBit).ok());

  std::vector<PageRef> evicted;
  CHECK(f.dir->ReserveReplica(a.keys[0], TierKind::Ssd, &evicted).ok());
  f.dir->CommitReplica(a.keys[0], TierKind::Ssd, f.ssd.Acquire());

  PageRef ref;
  CHECK(f.dir->Find(a.keys[0], &ref));
  CHECK_EQ(ref.tier_mask, kHostBit | kSsdBit);
  CHECK_EQ(f.dir->TierUsed(kSsdIdx), 1u);
  CHECK_EQ(f.dir->counters().promotions.load(), 1u);

  // A duplicate replica is refused and its slot handed back.
  f.dir->CommitReplica(a.keys[0], TierKind::Ssd, f.ssd.Acquire());
  CHECK_EQ(f.ssd.released(), 1u);
  CHECK_EQ(f.dir->TierUsed(kSsdIdx), 1u);

  // An aborted replica leaves no reservation behind.
  KeyChain b = ChainOf(ns, 1300, 1, 16);
  CHECK(f.Store(b.keys[0], kZeroKey, kHostBit).ok());
  CHECK(f.dir->ReserveReplica(b.keys[0], TierKind::Ssd, &evicted).ok());
  f.dir->AbortReplica(b.keys[0], TierKind::Ssd);
  CHECK(f.dir->ReserveReplica(b.keys[0], TierKind::Ssd, &evicted).ok());
  f.dir->AbortReplica(b.keys[0], TierKind::Ssd);

  // A page nobody knows about cannot be replicated.
  KeyChain c = ChainOf(ns, 1400, 1, 16);
  Status st = f.dir->ReserveReplica(c.keys[0], TierKind::Ssd, &evicted);
  CHECK(!st.ok());
  CHECK(st.code == StatusCode::Miss);
}

TEST(directory_recovery_inserts_parents_before_children) {
  NamespaceHash ns = HashNamespace("dir");
  Fixture f(8, 8);
  KeyChain a = ChainOf(ns, 1500, 3, 16);

  CHECK(!f.dir->InsertRecovered(a.keys[2], a.keys[1], TierKind::Ssd, 5, 100));
  CHECK(!f.dir->InsertRecovered(a.keys[1], a.keys[0], TierKind::Ssd, 6, 200));
  CHECK(f.dir->InsertRecovered(a.keys[0], kZeroKey, TierKind::Ssd, 7, 300));
  CHECK(f.dir->InsertRecovered(a.keys[1], a.keys[0], TierKind::Ssd, 6, 200));
  CHECK(f.dir->InsertRecovered(a.keys[2], a.keys[1], TierKind::Ssd, 5, 100));
  CHECK_EQ(f.dir->counters().recovered.load(), 3u);

  PageRef ref;
  CHECK(f.dir->Find(a.keys[2], &ref));
  CHECK_EQ(ref.loc[static_cast<int>(TierKind::Ssd)], 5u);

  // A second replica of a recovered page joins the same entry.
  CHECK(f.dir->InsertRecovered(a.keys[2], a.keys[1], TierKind::Host, 9, 100));
  CHECK(f.dir->Find(a.keys[2], &ref));
  CHECK_EQ(ref.tier_mask, kHostBit | kSsdBit);
  CHECK(!f.dir->InsertRecovered(a.keys[2], a.keys[1], TierKind::Host, 10, 100));

  TreeStats stats;
  f.dir->Stats(&stats);
  CHECK_EQ(stats.pages, 3u);
  CHECK_EQ(stats.roots, 1u);
  CHECK_EQ(stats.leaves, 1u);
  CHECK_EQ(stats.max_depth, 2u);
  CHECK_EQ(stats.residency[static_cast<int>(TierKind::Ssd)], 3u);
  CHECK_EQ(stats.residency[static_cast<int>(TierKind::Host)], 1u);
}

TEST(directory_lru_and_lfu_pick_different_victims) {
  NamespaceHash ns = HashNamespace("dir");
  auto run = [&](EvictionPolicy policy) {
    Fixture f(3, 0, 64, policy);
    KeyChain a = ChainOf(ns, 1600, 2, 16);
    KeyChain b = ChainOf(ns, 1700, 1, 16);
    CHECK(f.Store(a.keys[0], kZeroKey, kHostBit).ok());
    CHECK(f.Store(a.keys[1], a.keys[0], kHostBit).ok());
    CHECK(f.Store(b.keys[0], kZeroKey, kHostBit).ok());
    // a1 becomes the most recently used leaf and by far the most used one;
    // b0 is touched once more so it is the newest but the least used.
    for (int i = 0; i < 10; ++i) f.dir->Touch(a.keys[1]);
    f.dir->Touch(b.keys[0]);

    KeyChain c = ChainOf(ns, 1800, 1, 16);
    CHECK(f.Store(c.keys[0], kZeroKey, kHostBit).ok());
    PageRef ref;
    return std::make_pair(f.dir->Find(a.keys[1], &ref), f.dir->Find(b.keys[0], &ref));
  };

  auto lru = run(EvictionPolicy::Lru);
  CHECK(!lru.first);  // the oldest leaf went
  CHECK(lru.second);

  auto lfu = run(EvictionPolicy::Lfu);
  CHECK(lfu.first);
  CHECK(!lfu.second);  // the least used leaf went
}

TEST(directory_stays_prefix_safe_under_a_random_workload) {
  NamespaceHash ns = HashNamespace("prop");
  Fixture f(6, 6, 64);
  const uint32_t page_tokens = 8;

  uint64_t rng = 0x243f6a8885a308d3ull;
  auto next = [&rng](uint64_t bound) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return static_cast<uint32_t>(rng % bound);
  };

  int stored = 0;
  int rejected = 0;
  for (int round = 0; round < 4000; ++round) {
    uint32_t base = next(64) * 1000;
    uint32_t pages = 1 + next(4);
    KeyChain chain = ChainOf(ns, base, pages, page_tokens);
    uint32_t want = (next(2) ? kHostBit : 0u) | (next(2) ? kSsdBit : 0u);
    for (uint32_t i = 0; i < pages; ++i) {
      Key128 parent = i == 0 ? kZeroKey : chain.keys[i - 1];
      Status st = f.Store(chain.keys[i], parent, want);
      if (st.ok()) {
        ++stored;
      } else {
        ++rejected;
        // A rejected store must leave no trace of the page behind.
        PageRef ref;
        CHECK(!f.dir->Find(chain.keys[i], &ref) || st.code != StatusCode::Miss);
        break;
      }
    }

    // Invariants: every live page has a live parent, and the per-tier counters
    // agree with what the tree says.
    std::vector<TreeNode> nodes;
    bool truncated = false;
    TreeStats stats;
    f.dir->ExportTree(1u << 20, &nodes, &truncated, &stats);
    CHECK(!truncated);
    CHECK_EQ(nodes.size(), static_cast<size_t>(f.dir->Pages()));
    for (const TreeNode& n : nodes) {
      if (n.parent.empty()) continue;
      bool found = false;
      for (const TreeNode& m : nodes) {
        if (m.id == n.parent) {
          found = true;
          break;
        }
      }
      CHECK(found);
    }
    CHECK_EQ(stats.residency[kHostIdx], static_cast<uint64_t>(f.dir->TierUsed(kHostIdx)));
    CHECK_EQ(stats.residency[kSsdIdx], static_cast<uint64_t>(f.dir->TierUsed(kSsdIdx)));
    CHECK(f.dir->TierUsed(kHostIdx) <= 6u);
    CHECK(f.dir->TierUsed(kSsdIdx) <= 6u);
  }
  CHECK(stored > 100);
  CHECK(rejected > 0);  // a small cache must have refused something
}

TEST(directory_serves_readers_while_pages_are_published) {
  NamespaceHash ns = HashNamespace("concurrent");
  Fixture f(4, 0, 32);
  KeyChain a = ChainOf(ns, 1900, 4, 16);
  for (uint32_t i = 0; i < 4; ++i) {
    Key128 parent = i == 0 ? kZeroKey : a.keys[i - 1];
    CHECK(f.Store(a.keys[i], parent, kHostBit).ok());
  }

  std::atomic<bool> stop{false};
  std::atomic<uint64_t> reads{0};
  std::atomic<uint64_t> bad{0};
  std::vector<std::thread> readers;
  for (int r = 0; r < 4; ++r) {
    readers.emplace_back([&, r] {
      uint32_t i = static_cast<uint32_t>(r);
      while (!stop.load(std::memory_order_relaxed)) {
        PageRef ref;
        if (f.dir->Find(a.keys[i], &ref)) {
          reads.fetch_add(1, std::memory_order_relaxed);
          // A published snapshot must be self-consistent: a mask with a
          // location in every tier it claims.
          bool ok = ref.tier_mask != 0 && ref.key == a.keys[i];
          for (int t = 0; t < kNumTiers; ++t) {
            if ((ref.tier_mask & (1u << t)) && ref.loc[t] == kInvalidLoc) ok = false;
          }
          if (!ok) bad.fetch_add(1, std::memory_order_relaxed);
        }
        i = (i + 1) % 4;
      }
    });
  }

  for (uint32_t round = 0; round < 300; ++round) {
    // Re-store the chain, then push a fresh root in, which evicts the deepest
    // leaf; the next round puts it back.
    for (uint32_t i = 0; i < 4; ++i) {
      Key128 parent = i == 0 ? kZeroKey : a.keys[i - 1];
      f.Store(a.keys[i], parent, kHostBit);
    }
    KeyChain b = ChainOf(ns, 2000 + round, 1, 16);
    f.Store(b.keys[0], kZeroKey, kHostBit);
  }
  stop.store(true, std::memory_order_relaxed);
  for (std::thread& t : readers) t.join();

  CHECK_EQ(bad.load(), 0u);
  CHECK(reads.load() > 0);
  CHECK(f.dir->TierUsed(kHostIdx) <= 4u);
}
