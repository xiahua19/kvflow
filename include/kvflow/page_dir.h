// Page directory: which page lives in which tier, and what may be evicted.
//
// One index owns every page, and each page records one location per tier that
// holds a replica. Two properties make this cheap and safe:
//
//  * **Prefix safety.** A page is only ever evicted from a tier when no child
//    holds a replica in that tier, so a tier never keeps a page whose parent
//    it also dropped. The rule is per tier rather than global on purpose: a
//    page whose children all live in a slower tier is still evictable here,
//    which is what stops a small tier from filling up with pages it may never
//    reclaim. A lookup walks the key chain and stops at the first page that is
//    missing *everywhere*, so a page whose parent sits in a slower tier is
//    still reachable: the parent is fetched from there and the walk continues.
//
//  * **Lock-free match path.** Probing a key reads a seqlock-published
//    snapshot and bumps recency with atomics, so the scheduler can match
//    prompts while workers publish, promote and evict. Only the load path
//    takes a lock, and only to pin the pages whose bytes it is about to read.
//
// Eviction order is a lazily re-keyed min-heap per tier. Heap entries carry a
// snapshot of the page's score; because recency and frequency only ever
// increase, a popped entry whose live score still equals its snapshot is the
// true minimum, and one whose score moved is simply re-pushed. That keeps
// exact LRU/LFU ordering while recency updates stay lock-free.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/hash.h"
#include "kvflow/metrics.h"
#include "kvflow/seqlock_index.h"
#include "kvflow/tier.h"

namespace kvflow {

enum class EvictionPolicy : uint32_t { Lru = 0, Lfu = 1 };
const char* PolicyName(EvictionPolicy p);

inline constexpr uint32_t kNoSlot = 0xFFFFFFFFu;

struct PageRef {
  Key128 key;
  uint32_t slot = kNoSlot;
  uint32_t size = 0;
  uint32_t tier_mask = 0;
  uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};

  bool Has(TierKind k) const { return (tier_mask & TierBit(k)) != 0; }
  uint64_t Loc(TierKind k) const { return loc[static_cast<int>(k)]; }
};

struct TreeNode {
  std::string id;      // 16 hex characters
  std::string parent;  // 16 hex characters, empty for a root
  uint32_t depth = 0;
  uint32_t children = 0;
  uint32_t tier_mask = 0;
  uint64_t hits = 0;
  uint64_t last_access_us = 0;
  uint64_t bytes = 0;
};

struct DirCounters {
  std::atomic<uint64_t> evictions[kNumTiers];
  std::atomic<uint64_t> rejected_no_room{0};
  std::atomic<uint64_t> rejected_missing_parent{0};
  std::atomic<uint64_t> promotions{0};
  std::atomic<uint64_t> recovered{0};

  DirCounters();
};

class PageDirectory {
 public:
  struct Options {
    uint32_t max_pages = 0;
    uint32_t page_bytes = 0;
    EvictionPolicy policy = EvictionPolicy::Lru;
    uint32_t tier_cap_pages[kNumTiers] = {0, 0, 0, 0};
    uint64_t start_ns = 0;
  };

  PageDirectory(const Options& opt, Tier* const tiers[kNumTiers]);
  ~PageDirectory();

  PageDirectory(const PageDirectory&) = delete;
  PageDirectory& operator=(const PageDirectory&) = delete;

  // ---- lock-free match path -------------------------------------------
  bool Find(const Key128& key, PageRef* out) const;
  void Touch(const Key128& key);          // recency + hit count, no lock
  void TouchSlot(uint32_t slot);          // same, for an already pinned slot

  // ---- publish path ----------------------------------------------------
  struct Reservation {
    bool existed = false;
    uint32_t mask = 0;            // tiers that already hold this page
    uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};
  };

  // Makes room in every tier in `want_mask` (evicting leaves as needed) and
  // inserts a pending entry that lookups cannot see. On failure nothing was
  // evicted and nothing was inserted.
  Status Reserve(const Key128& key, const Key128& parent, uint32_t want_mask,
                 Reservation* res, std::vector<PageRef>* evicted);
  // Publishes the entry once its bytes are in place. Tiers in `inflight_mask`
  // still have a write in flight and keep their reservation; capacity held for
  // any other tier that received nothing is released. A page that ends up with
  // no replica and nothing in flight is dropped instead of published, so no
  // child can be reserved under a parent that no tier holds.
  void Commit(const Key128& key, const uint64_t loc[kNumTiers], uint32_t got_mask,
              uint32_t inflight_mask = 0);
  void Abort(const Key128& key);
  // Drops a page whose write-behind failed before any tier received a replica.
  void AbortIfEmpty(const Key128& key);

  // Adds a replica to an existing page (promotion).
  Status ReserveReplica(const Key128& key, TierKind tier, std::vector<PageRef>* evicted);
  void CommitReplica(const Key128& key, TierKind tier, uint64_t loc);
  void AbortReplica(const Key128& key, TierKind tier);

  // ---- load path -------------------------------------------------------
  bool Pin(const Key128& key, PageRef* out);
  void Unpin(const Key128& key);
  bool PinMany(const std::vector<Key128>& keys, std::vector<PageRef>* out);
  void UnpinMany(const std::vector<PageRef>& refs);
  // Lifetime pins that also work while a page is still pending, used to keep
  // a page's bytes alive while a write-behind operation reads them.
  bool PinKey(const Key128& key);
  void UnpinKey(const Key128& key);

  // ---- recovery --------------------------------------------------------
  // Rebuilds an entry from a durable record. Parents must be inserted first;
  // an entry whose parent is unknown is refused so no orphan is created.
  bool InsertRecovered(const Key128& key, const Key128& parent, TierKind tier, uint64_t loc,
                       uint64_t tick);

  // ---- introspection ---------------------------------------------------
  void ExportTree(uint32_t max_nodes, std::vector<TreeNode>* out, bool* truncated,
                  TreeStats* stats) const;
  // Cheap whole-directory statistics, without materialising any nodes.
  void Stats(TreeStats* out) const;
  uint32_t TierUsed(int t) const;
  uint32_t TierCap(int t) const;
  uint64_t Pages() const;
  uint32_t page_bytes() const { return opt_.page_bytes; }
  DirCounters& counters() { return counters_; }
  const DirCounters& counters() const { return counters_; }

 private:
  struct Entry {
    struct Published {
      std::atomic<uint32_t> seq{0};
      std::atomic<uint64_t> key_lo{0};
      std::atomic<uint64_t> key_hi{0};
      std::atomic<uint32_t> mask{0};
      std::atomic<uint64_t> loc[kNumTiers];

      Published();
    } pub;

    Key128 key;
    Key128 parent;
    uint32_t parent_slot = kNoSlot;
    uint32_t child_count = 0;                              // live child entries
    uint32_t tier_child_count[kNumTiers] = {0, 0, 0, 0};   // children in each tier
    uint32_t parent_counted_mask = 0;                      // tiers charged to the parent
    uint32_t pins = 0;
    uint32_t mask = 0;  // authoritative copy, guarded by mu_
    uint64_t loc[kNumTiers] = {kInvalidLoc, kInvalidLoc, kInvalidLoc, kInvalidLoc};
    uint32_t heap_gen[kNumTiers] = {0, 0, 0, 0};
    bool heap_in[kNumTiers] = {false, false, false, false};
    uint32_t reserved_mask = 0;  // tiers holding capacity for this page
    uint8_t state = 0;  // 0 free, 1 pending, 2 live
    std::atomic<uint64_t> last_access{0};
    std::atomic<uint32_t> hits{0};
  };

  struct HeapItem {
    uint64_t a = 0;
    uint64_t b = 0;
    Key128 key;
    uint32_t slot = kNoSlot;
    uint32_t gen = 0;
  };
  struct HeapGreater {
    bool operator()(const HeapItem& x, const HeapItem& y) const;
  };
  using LeafHeap = std::priority_queue<HeapItem, std::vector<HeapItem>, HeapGreater>;

  void Publish(Entry* e);
  void Score(const Entry& e, uint64_t* a, uint64_t* b) const;
  void RefreshLeaf(uint32_t slot);
  void RefreshEntry(Entry* e);
  // Keeps the parent's per-tier child counts in step with this entry's
  // replicas and reservations, which is what makes a page evictable from a
  // tier as soon as no child needs it there.
  void SyncParentCharge(Entry* e);
  bool PopVictim(int tier, uint32_t* slot_out);
  void RestoreVictims(int tier, const std::vector<uint32_t>& slots);
  bool MakeRoom(int tier, uint32_t need, std::vector<uint32_t>* victims);
  void EvictFromTier(uint32_t slot, int tier, std::vector<PageRef>* out);
  void RemoveEntry(uint32_t slot);
  void MaybeCompactHeaps();
  uint32_t AllocSlot();
  void FreeSlot(uint32_t slot);
  Entry* FindEntryLocked(const Key128& key, uint32_t* slot_out);

  Options opt_;
  Tier* tiers_[kNumTiers] = {nullptr, nullptr, nullptr, nullptr};
  mutable std::mutex mu_;
  std::unique_ptr<Entry[]> entries_;
  std::vector<uint32_t> free_slots_;
  std::unique_ptr<SeqlockIndex> index_;
  LeafHeap heaps_[kNumTiers];
  uint32_t tier_used_[kNumTiers] = {0, 0, 0, 0};
  uint32_t tier_reserved_[kNumTiers] = {0, 0, 0, 0};
  uint32_t protect_slot_ = kNoSlot;  // never chosen as a victim while set
  uint64_t live_pages_ = 0;
  uint64_t heap_pushes_ = 0;
  DirCounters counters_;
};

}  // namespace kvflow
