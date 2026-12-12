#include "kvflow/page_dir.h"

#include <algorithm>
#include <deque>

namespace kvflow {

const char* PolicyName(EvictionPolicy p) {
  return p == EvictionPolicy::Lfu ? "lfu" : "lru";
}

DirCounters::DirCounters() {
  for (int i = 0; i < kNumTiers; ++i) evictions[i].store(0, std::memory_order_relaxed);
}

PageDirectory::Entry::Published::Published() {
  for (int i = 0; i < kNumTiers; ++i) loc[i].store(kInvalidLoc, std::memory_order_relaxed);
}

bool PageDirectory::HeapGreater::operator()(const HeapItem& x, const HeapItem& y) const {
  if (x.a != y.a) return x.a > y.a;
  if (x.b != y.b) return x.b > y.b;
  return y.key < x.key;  // deterministic tie-break
}

PageDirectory::PageDirectory(const Options& opt, Tier* const tiers[kNumTiers]) : opt_(opt) {
  for (int i = 0; i < kNumTiers; ++i) tiers_[i] = tiers[i];
  uint32_t max_pages = opt.max_pages == 0 ? 1 : opt.max_pages;
  entries_ = std::make_unique<Entry[]>(max_pages);
  free_slots_.reserve(max_pages);
  for (uint32_t i = max_pages; i-- > 0;) free_slots_.push_back(i);
  index_ = std::make_unique<SeqlockIndex>(max_pages, 64);
  opt_.max_pages = max_pages;
}

PageDirectory::~PageDirectory() = default;

// ---------------------------------------------------------------------------
// Lock-free match path
// ---------------------------------------------------------------------------

bool PageDirectory::Find(const Key128& key, PageRef* out) const {
  uint32_t slot = kNoSlot;
  if (!index_->Find(key, &slot)) return false;
  if (slot >= opt_.max_pages) return false;
  const Entry& e = entries_[slot];

  for (int attempt = 0; attempt < 4; ++attempt) {
    uint32_t seq1 = e.pub.seq.load(std::memory_order_acquire);
    if (seq1 & 1u) continue;  // a writer is publishing this entry
    uint64_t klo = e.pub.key_lo.load(std::memory_order_relaxed);
    uint64_t khi = e.pub.key_hi.load(std::memory_order_relaxed);
    uint32_t mask = e.pub.mask.load(std::memory_order_relaxed);
    uint64_t locs[kNumTiers];
    for (int t = 0; t < kNumTiers; ++t) {
      locs[t] = e.pub.loc[t].load(std::memory_order_relaxed);
    }
    uint32_t seq2 = e.pub.seq.load(std::memory_order_acquire);
    if (seq1 != seq2) continue;
    if (klo != key.lo || khi != key.hi) return false;  // slot was recycled
    if (mask == 0) return false;                       // pending or removed
    if (out != nullptr) {
      out->key = key;
      out->slot = slot;
      out->size = opt_.page_bytes;
      out->tier_mask = mask;
      for (int t = 0; t < kNumTiers; ++t) out->loc[t] = locs[t];
    }
    return true;
  }
  return false;
}

void PageDirectory::TouchSlot(uint32_t slot) {
  if (slot >= opt_.max_pages) return;
  Entry& e = entries_[slot];
  uint64_t now = NowTick();
  uint64_t cur = e.last_access.load(std::memory_order_relaxed);
  while (now > cur &&
         !e.last_access.compare_exchange_weak(cur, now, std::memory_order_relaxed)) {
  }
  e.hits.fetch_add(1, std::memory_order_relaxed);
}

void PageDirectory::Touch(const Key128& key) {
  uint32_t slot = kNoSlot;
  if (!index_->Find(key, &slot)) return;
  TouchSlot(slot);
}

// ---------------------------------------------------------------------------
// Internals (all callers hold mu_)
// ---------------------------------------------------------------------------

void PageDirectory::Publish(Entry* e) {
  e->pub.seq.fetch_add(1, std::memory_order_acq_rel);  // odd: writer owns it
  e->pub.key_lo.store(e->key.lo, std::memory_order_relaxed);
  e->pub.key_hi.store(e->key.hi, std::memory_order_relaxed);
  e->pub.mask.store(e->mask, std::memory_order_relaxed);
  for (int t = 0; t < kNumTiers; ++t) {
    e->pub.loc[t].store(e->loc[t], std::memory_order_relaxed);
  }
  e->pub.seq.fetch_add(1, std::memory_order_acq_rel);  // even: readable
}

void PageDirectory::Score(const Entry& e, uint64_t* a, uint64_t* b) const {
  uint64_t tick = e.last_access.load(std::memory_order_relaxed);
  uint32_t hits = e.hits.load(std::memory_order_relaxed);
  if (opt_.policy == EvictionPolicy::Lfu) {
    *a = hits;
    *b = tick;
  } else {
    *a = tick;
    *b = 0;
  }
}

void PageDirectory::RefreshEntry(Entry* e) {
  // Callers that just changed an entry pass the very pointer they changed:
  // re-deriving the entry from its slot index here would leave the refresh
  // reading counts the compiler is free to believe were never updated.
  const uint32_t slot = static_cast<uint32_t>(e - entries_.get());
  for (int t = 0; t < kNumTiers; ++t) {
    // A page is evictable from tier t when no child holds a replica there,
    // which is what lets a small tier reclaim pages whose children moved on to
    // a slower one. The last replica of a page that still has children is
    // never evictable: dropping it would orphan them.
    const bool last_replica = (e->mask & ~(1u << t)) == 0;
    const bool in = (e->state == 2 && e->tier_child_count[t] == 0 &&
                     (e->mask & (1u << t)) != 0 && !(last_replica && e->child_count > 0));
    if (in && !e->heap_in[t]) {
      e->heap_gen[t]++;
      uint64_t a = 0, b = 0;
      Score(*e, &a, &b);
      heaps_[t].push(HeapItem{a, b, e->key, slot, e->heap_gen[t]});
      e->heap_in[t] = true;
      heap_pushes_++;
    } else if (!in && e->heap_in[t]) {
      e->heap_in[t] = false;
      e->heap_gen[t]++;  // invalidate anything already queued
    }
  }
}

void PageDirectory::RefreshLeaf(uint32_t slot) {
  if (slot >= opt_.max_pages) return;
  RefreshEntry(&entries_[slot]);
}

void PageDirectory::SyncParentCharge(Entry* e) {
  const uint32_t parent_slot = e->parent_slot;
  if (parent_slot == kNoSlot || parent_slot >= opt_.max_pages) return;
  Entry* p = &entries_[parent_slot];
  const uint32_t holds = e->mask | e->reserved_mask;
  const uint32_t add = holds & ~e->parent_counted_mask;
  const uint32_t drop = e->parent_counted_mask & ~holds;
  for (int t = 0; t < kNumTiers; ++t) {
    const uint32_t bit = 1u << t;
    if (add & bit) {
      p->tier_child_count[t]++;
    } else if ((drop & bit) && p->tier_child_count[t] != 0) {
      p->tier_child_count[t]--;
    }
  }
  e->parent_counted_mask = holds;
  RefreshEntry(p);
}

bool PageDirectory::PopVictim(int t, uint32_t* slot_out) {
  LeafHeap& h = heaps_[t];
  size_t budget = h.size() * 2 + 64;
  while (!h.empty() && budget-- > 0) {
    HeapItem item = h.top();
    h.pop();
    if (item.slot >= opt_.max_pages) continue;
    Entry& e = entries_[item.slot];
    if (e.state != 2 || !e.heap_in[t] || e.heap_gen[t] != item.gen) continue;  // stale

    uint64_t a = 0, b = 0;
    Score(e, &a, &b);
    if (e.pins > 0 || item.slot == protect_slot_ || a != item.a || b != item.b) {
      // Pinned, protected by an in-flight insert, or its score moved since the
      // snapshot: not the true minimum, so re-key it and keep looking.
      e.heap_gen[t]++;
      heaps_[t].push(HeapItem{a, b, e.key, item.slot, e.heap_gen[t]});
      continue;
    }
    e.heap_in[t] = false;
    e.heap_gen[t]++;
    *slot_out = item.slot;
    return true;
  }
  return false;
}

void PageDirectory::RestoreVictims(int t, const std::vector<uint32_t>& slots) {
  for (uint32_t slot : slots) {
    if (slot >= opt_.max_pages) continue;
    Entry& e = entries_[slot];
    const bool last_replica = (e.mask & ~(1u << t)) == 0;
    if (e.state != 2 || e.tier_child_count[t] != 0 || (e.mask & (1u << t)) == 0) continue;
    if (last_replica && e.child_count > 0) continue;
    e.heap_gen[t]++;
    uint64_t a = 0, b = 0;
    Score(e, &a, &b);
    heaps_[t].push(HeapItem{a, b, e.key, slot, e.heap_gen[t]});
    e.heap_in[t] = true;
  }
}

bool PageDirectory::MakeRoom(int t, uint32_t need, std::vector<uint32_t>* victims) {
  uint32_t have = tier_used_[t] + tier_reserved_[t];
  uint32_t cap = opt_.tier_cap_pages[t];
  if (have + need <= cap) return true;

  uint32_t must_free = have + need - cap;
  std::vector<uint32_t> local;
  local.reserve(must_free);
  for (uint32_t i = 0; i < must_free; ++i) {
    uint32_t v = kNoSlot;
    if (!PopVictim(t, &v)) {
      RestoreVictims(t, local);
      return false;
    }
    local.push_back(v);
  }
  victims->insert(victims->end(), local.begin(), local.end());
  return true;
}

void PageDirectory::EvictFromTier(uint32_t slot, int t, std::vector<PageRef>* out) {
  Entry& e = entries_[slot];
  if (e.state != 2 || (e.mask & (1u << t)) == 0) return;
  uint64_t loc = e.loc[t];
  if (out != nullptr) {
    PageRef ref;
    ref.key = e.key;
    ref.slot = slot;
    ref.size = opt_.page_bytes;
    ref.tier_mask = 1u << t;
    ref.loc[t] = loc;
    out->push_back(ref);
  }
  if (tiers_[t] != nullptr) tiers_[t]->Release(loc);
  e.loc[t] = kInvalidLoc;
  e.mask &= ~(1u << t);
  tier_used_[t]--;
  counters_.evictions[t].fetch_add(1, std::memory_order_relaxed);
  if (e.mask == 0) {
    RemoveEntry(slot);
  } else {
    Publish(&e);
    SyncParentCharge(&e);
    RefreshEntry(&e);
  }
}

void PageDirectory::RemoveEntry(uint32_t slot) {
  Entry& e = entries_[slot];
  index_->Erase(e.key);
  for (int t = 0; t < kNumTiers; ++t) {
    if (e.reserved_mask & (1u << t)) {
      tier_reserved_[t]--;
      e.reserved_mask &= ~(1u << t);
    }
    e.heap_in[t] = false;
    e.heap_gen[t]++;
    e.loc[t] = kInvalidLoc;
  }
  uint32_t parent = e.parent_slot;
  e.state = 0;
  e.mask = 0;
  e.pins = 0;
  e.child_count = 0;
  e.parent_slot = kNoSlot;
  e.parent = kZeroKey;
  Publish(&e);  // mask 0 hides the recycled slot from concurrent readers
  FreeSlot(slot);
  live_pages_--;

  if (parent != kNoSlot && parent < opt_.max_pages) {
    Entry& p = entries_[parent];
    for (int t = 0; t < kNumTiers; ++t) {
      if ((e.parent_counted_mask & (1u << t)) && p.tier_child_count[t] > 0) {
        p.tier_child_count[t]--;
      }
    }
    if (p.child_count > 0) p.child_count--;
    RefreshEntry(&p);
  }
  e.parent_counted_mask = 0;
  MaybeCompactHeaps();
}

void PageDirectory::MaybeCompactHeaps() {
  if (heap_pushes_ < 8 * live_pages_ + 4096) return;
  for (int t = 0; t < kNumTiers; ++t) {
    LeafHeap empty;
    heaps_[t].swap(empty);
  }
  heap_pushes_ = 0;
  for (uint32_t i = 0; i < opt_.max_pages; ++i) {
    Entry& e = entries_[i];
    if (e.state != 2) continue;
    for (int t = 0; t < kNumTiers; ++t) e.heap_in[t] = false;
    RefreshLeaf(i);
  }
}

uint32_t PageDirectory::AllocSlot() {
  if (free_slots_.empty()) return kNoSlot;
  uint32_t slot = free_slots_.back();
  free_slots_.pop_back();
  return slot;
}

void PageDirectory::FreeSlot(uint32_t slot) { free_slots_.push_back(slot); }

PageDirectory::Entry* PageDirectory::FindEntryLocked(const Key128& key, uint32_t* slot_out) {
  uint32_t slot = kNoSlot;
  if (!index_->Find(key, &slot) || slot >= opt_.max_pages) return nullptr;
  Entry* e = &entries_[slot];
  if (e->state == 0 || e->key != key) return nullptr;
  if (slot_out != nullptr) *slot_out = slot;
  return e;
}

// ---------------------------------------------------------------------------
// Publish path
// ---------------------------------------------------------------------------

Status PageDirectory::Reserve(const Key128& key, const Key128& parent, uint32_t want_mask,
                              Reservation* res, std::vector<PageRef>* evicted) {
  std::lock_guard<std::mutex> guard(mu_);
  protect_slot_ = kNoSlot;
  struct ProtectGuard {
    uint32_t* slot;
    ~ProtectGuard() { *slot = kNoSlot; }
  } protect_guard{&protect_slot_};

  uint32_t slot = kNoSlot;
  Entry* existing = FindEntryLocked(key, &slot);
  if (existing != nullptr) {
    if (existing->state != 2) {
      return Status::State("another store of this page is already in flight");
    }
    // Overwrite: keep the replicas that already exist and only make room for
    // the tiers that do not hold the page yet.
    res->existed = true;
    res->mask = existing->mask;
    for (int t = 0; t < kNumTiers; ++t) res->loc[t] = existing->loc[t];
    uint32_t extra = want_mask & ~existing->mask;
    protect_slot_ = slot;
    std::vector<uint32_t> per_tier[kNumTiers];
    for (int t = 0; t < kNumTiers; ++t) {
      if (!(extra & (1u << t)) || opt_.tier_cap_pages[t] == 0) continue;
      if (!MakeRoom(t, 1, &per_tier[t])) {
        for (int u = 0; u < kNumTiers; ++u) RestoreVictims(u, per_tier[u]);
        counters_.rejected_no_room.fetch_add(1, std::memory_order_relaxed);
        return Status::NoMem("no evictable page in a tier that must hold this page");
      }
    }
    for (int t = 0; t < kNumTiers; ++t) {
      for (uint32_t v : per_tier[t]) EvictFromTier(v, t, evicted);
      if ((extra & (1u << t)) && opt_.tier_cap_pages[t] != 0) {
        tier_reserved_[t]++;
        existing->reserved_mask |= (1u << t);
      }
    }
    SyncParentCharge(existing);
    TouchSlot(slot);
    return Status::OK();
  }

  uint32_t parent_slot = kNoSlot;
  if (!parent.IsZero()) {
    Entry* p = FindEntryLocked(parent, &parent_slot);
    if (p == nullptr || p->state != 2) {
      counters_.rejected_missing_parent.fetch_add(1, std::memory_order_relaxed);
      return Status::Error(StatusCode::Miss, "parent page is not cached");
    }
  }
  const bool dir_full = free_slots_.empty();

  // Check every tier before evicting anything, so a rejected store leaves the
  // cache exactly as it was. The parent must survive the eviction pass even
  // though it is still a leaf at this point.
  protect_slot_ = parent_slot;
  std::vector<uint32_t> per_tier[kNumTiers];
  for (int t = 0; t < kNumTiers; ++t) {
    if (!(want_mask & (1u << t)) || opt_.tier_cap_pages[t] == 0) continue;
    if (!MakeRoom(t, 1, &per_tier[t])) {
      for (int u = 0; u < kNumTiers; ++u) RestoreVictims(u, per_tier[u]);
      counters_.rejected_no_room.fetch_add(1, std::memory_order_relaxed);
      return Status::NoMem("no evictable page in a tier that must hold this page");
    }
  }

  // A directory with no free slot can still take this page, but only if the
  // eviction pass drops some entry entirely and hands its slot back. That is
  // the whole story for a single-tier cache, where the directory is exactly as
  // large as the tier.
  if (dir_full) {
    std::vector<std::pair<uint32_t, uint32_t>> unioned;  // (slot, tiers being evicted)
    for (int t = 0; t < kNumTiers; ++t) {
      for (uint32_t v : per_tier[t]) {
        bool seen = false;
        for (auto& pair : unioned) {
          if (pair.first == v) {
            pair.second |= (1u << t);
            seen = true;
            break;
          }
        }
        if (!seen) unioned.emplace_back(v, 1u << t);
      }
    }
    bool frees_slot = false;
    for (const auto& pair : unioned) {
      const Entry& victim = entries_[pair.first];
      if (victim.state == 2 && (victim.mask & ~pair.second) == 0) frees_slot = true;
    }
    if (!frees_slot) {
      for (int u = 0; u < kNumTiers; ++u) RestoreVictims(u, per_tier[u]);
      counters_.rejected_no_room.fetch_add(1, std::memory_order_relaxed);
      return Status::NoMem("page directory is full");
    }
  }

  for (int t = 0; t < kNumTiers; ++t) {
    for (uint32_t v : per_tier[t]) EvictFromTier(v, t, evicted);
  }

  slot = AllocSlot();
  Entry& e = entries_[slot];
  e.key = key;
  e.parent = parent;
  e.parent_slot = parent_slot;
  e.child_count = 0;
  e.parent_counted_mask = 0;
  for (int t = 0; t < kNumTiers; ++t) e.tier_child_count[t] = 0;
  e.pins = 0;
  e.mask = 0;
  e.state = 1;  // pending: invisible to lookups until Commit
  e.last_access.store(NowTick(), std::memory_order_relaxed);
  e.hits.store(0, std::memory_order_relaxed);
  for (int t = 0; t < kNumTiers; ++t) {
    e.loc[t] = kInvalidLoc;
    e.heap_in[t] = false;
    e.heap_gen[t]++;
    if ((want_mask & (1u << t)) && opt_.tier_cap_pages[t] != 0) {
      e.reserved_mask |= (1u << t);
      tier_reserved_[t]++;
    }
  }
  // Publish the empty state before the index can hand this slot to a reader,
  // so a recycled slot never exposes the previous page's locations.
  Publish(&e);
  index_->Insert(key, slot);
  live_pages_++;

  if (parent_slot != kNoSlot) {
    entries_[parent_slot].child_count++;
  }
  SyncParentCharge(&e);
  res->existed = false;
  res->mask = 0;
  for (int t = 0; t < kNumTiers; ++t) res->loc[t] = kInvalidLoc;
  return Status::OK();
}

void PageDirectory::Commit(const Key128& key, const uint64_t loc[kNumTiers],
                           uint32_t got_mask, uint32_t inflight_mask) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr) return;

  for (int t = 0; t < kNumTiers; ++t) {
    if (!(got_mask & (1u << t))) continue;
    if (e->mask & (1u << t)) continue;  // overwrite keeps the existing replica
    e->loc[t] = loc[t];
    e->mask |= (1u << t);
    tier_used_[t]++;
  }
  // Every reservation is settled here: a tier that got a replica turns its
  // reservation into usage, a tier with a write in flight keeps it, and one
  // that ended up with nothing must give the capacity back or the tier slowly
  // fills with reservations nobody will ever fulfil.
  for (int t = 0; t < kNumTiers; ++t) {
    const uint32_t bit = 1u << t;
    if (!(e->reserved_mask & bit) || (inflight_mask & bit)) continue;
    e->reserved_mask &= ~bit;
    tier_reserved_[t]--;
  }

  if (e->state == 1 && e->mask == 0) {
    if (inflight_mask == 0) {
      RemoveEntry(slot);  // nothing was written anywhere: never publish it
      return;
    }
    Publish(e);  // stays pending until the write in flight lands
    SyncParentCharge(e);
    return;
  }

  e->state = 2;
  Publish(e);
  TouchSlot(slot);
  SyncParentCharge(e);
  RefreshEntry(e);
}

void PageDirectory::Abort(const Key128& key) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state != 1) return;
  RemoveEntry(slot);
}

Status PageDirectory::ReserveReplica(const Key128& key, TierKind tier,
                                     std::vector<PageRef>* evicted) {
  std::lock_guard<std::mutex> guard(mu_);
  protect_slot_ = kNoSlot;
  struct ProtectGuard {
    uint32_t* slot;
    ~ProtectGuard() { *slot = kNoSlot; }
  } protect_guard{&protect_slot_};

  int t = static_cast<int>(tier);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state != 2) return Status::Error(StatusCode::Miss, "page is not cached");
  if (e->mask & (1u << t)) return Status::State("tier already holds this page");
  if (opt_.tier_cap_pages[t] == 0) return Status::Unsupported("tier is disabled");

  // The reservation is only charged to the parent once the room exists, so the
  // parent has to be protected across the eviction pass by hand.
  protect_slot_ = e->parent_slot;
  std::vector<uint32_t> victims;
  if (!MakeRoom(t, 1, &victims)) {
    counters_.rejected_no_room.fetch_add(1, std::memory_order_relaxed);
    return Status::NoMem("no evictable page in the target tier");
  }
  for (uint32_t v : victims) EvictFromTier(v, t, evicted);
  tier_reserved_[t]++;
  e->reserved_mask |= (1u << t);
  SyncParentCharge(e);
  return Status::OK();
}

void PageDirectory::CommitReplica(const Key128& key, TierKind tier, uint64_t loc) {
  std::lock_guard<std::mutex> guard(mu_);
  int t = static_cast<int>(tier);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state == 0) {
    // The page disappeared (only possible if a caller forgot to pin it).
    if (tiers_[t] != nullptr) tiers_[t]->Release(loc);
    return;
  }
  if (e->mask & (1u << t)) {
    // Another writer got there first; this slot is redundant.
    if (tiers_[t] != nullptr) tiers_[t]->Release(loc);
    return;
  }
  bool was_live = e->state == 2;
  e->loc[t] = loc;
  e->mask |= (1u << t);
  tier_used_[t]++;
  if (e->reserved_mask & (1u << t)) {
    e->reserved_mask &= ~(1u << t);
    tier_reserved_[t]--;
  }
  e->state = 2;  // a pending page becomes visible with its first replica
  if (was_live) counters_.promotions.fetch_add(1, std::memory_order_relaxed);
  Publish(e);
  SyncParentCharge(e);
  RefreshEntry(e);
}

void PageDirectory::AbortIfEmpty(const Key128& key) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state == 0 || e->mask != 0) return;
  RemoveEntry(slot);
}

void PageDirectory::AbortReplica(const Key128& key, TierKind tier) {
  std::lock_guard<std::mutex> guard(mu_);
  int t = static_cast<int>(tier);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr) return;
  if (e->reserved_mask & (1u << t)) {
    e->reserved_mask &= ~(1u << t);
    tier_reserved_[t]--;
  }
  SyncParentCharge(e);
}

// ---------------------------------------------------------------------------
// Load path
// ---------------------------------------------------------------------------

bool PageDirectory::Pin(const Key128& key, PageRef* out) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state != 2) return false;
  e->pins++;
  if (out != nullptr) {
    out->key = e->key;
    out->slot = slot;
    out->size = opt_.page_bytes;
    out->tier_mask = e->mask;
    for (int t = 0; t < kNumTiers; ++t) out->loc[t] = e->loc[t];
  }
  return true;
}

void PageDirectory::Unpin(const Key128& key) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e != nullptr && e->pins > 0) e->pins--;
}

bool PageDirectory::PinMany(const std::vector<Key128>& keys, std::vector<PageRef>* out) {
  std::lock_guard<std::mutex> guard(mu_);
  out->clear();
  out->reserve(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    uint32_t slot = kNoSlot;
    Entry* e = FindEntryLocked(keys[i], &slot);
    if (e == nullptr || e->state != 2) {
      for (size_t j = 0; j < out->size(); ++j) {
        uint32_t s = (*out)[j].slot;
        if (s < opt_.max_pages && entries_[s].pins > 0) entries_[s].pins--;
      }
      out->clear();
      return false;
    }
    e->pins++;
    PageRef ref;
    ref.key = e->key;
    ref.slot = slot;
    ref.size = opt_.page_bytes;
    ref.tier_mask = e->mask;
    for (int t = 0; t < kNumTiers; ++t) ref.loc[t] = e->loc[t];
    out->push_back(ref);
  }
  return true;
}

void PageDirectory::UnpinMany(const std::vector<PageRef>& refs) {
  std::lock_guard<std::mutex> guard(mu_);
  for (const PageRef& ref : refs) {
    if (ref.slot < opt_.max_pages && entries_[ref.slot].pins > 0) entries_[ref.slot].pins--;
  }
}

bool PageDirectory::PinKey(const Key128& key) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e == nullptr || e->state == 0) return false;
  e->pins++;
  return true;
}

void PageDirectory::UnpinKey(const Key128& key) {
  std::lock_guard<std::mutex> guard(mu_);
  uint32_t slot = kNoSlot;
  Entry* e = FindEntryLocked(key, &slot);
  if (e != nullptr && e->pins > 0) e->pins--;
}

// ---------------------------------------------------------------------------
// Recovery and introspection
// ---------------------------------------------------------------------------

bool PageDirectory::InsertRecovered(const Key128& key, const Key128& parent, TierKind tier,
                                    uint64_t loc, uint64_t tick) {
  std::lock_guard<std::mutex> guard(mu_);
  int t = static_cast<int>(tier);

  uint32_t slot = kNoSlot;
  Entry* existing = FindEntryLocked(key, &slot);
  if (existing != nullptr) {
    if (existing->state != 2 || (existing->mask & (1u << t))) return false;
    if (tier_used_[t] >= opt_.tier_cap_pages[t]) return false;
    existing->loc[t] = loc;
    existing->mask |= (1u << t);
    tier_used_[t]++;
    Publish(existing);
    SyncParentCharge(existing);
    RefreshEntry(existing);
    return true;
  }

  uint32_t parent_slot = kNoSlot;
  if (!parent.IsZero()) {
    Entry* p = FindEntryLocked(parent, &parent_slot);
    if (p == nullptr || p->state != 2) return false;
  }
  if (free_slots_.empty() || tier_used_[t] >= opt_.tier_cap_pages[t]) return false;

  slot = AllocSlot();
  Entry& e = entries_[slot];
  e.key = key;
  e.parent = parent;
  e.parent_slot = parent_slot;
  e.child_count = 0;
  e.parent_counted_mask = 0;
  for (int i = 0; i < kNumTiers; ++i) e.tier_child_count[i] = 0;
  e.pins = 0;
  e.mask = 1u << t;
  e.state = 2;
  e.reserved_mask = 0;
  e.last_access.store(tick, std::memory_order_relaxed);
  e.hits.store(0, std::memory_order_relaxed);
  for (int i = 0; i < kNumTiers; ++i) {
    e.loc[i] = kInvalidLoc;
    e.heap_in[i] = false;
    e.heap_gen[i]++;
  }
  e.loc[t] = loc;
  Publish(&e);
  index_->Insert(key, slot);
  tier_used_[t]++;
  live_pages_++;

  if (parent_slot != kNoSlot) {
    entries_[parent_slot].child_count++;
  }
  SyncParentCharge(&e);
  RefreshEntry(&e);
  counters_.recovered.fetch_add(1, std::memory_order_relaxed);
  return true;
}

void PageDirectory::ExportTree(uint32_t max_nodes, std::vector<TreeNode>* out, bool* truncated,
                               TreeStats* stats) const {
  std::lock_guard<std::mutex> guard(mu_);
  out->clear();
  if (truncated != nullptr) *truncated = false;
  if (stats != nullptr) *stats = TreeStats{};

  std::vector<uint32_t> live;
  std::vector<uint32_t> pos_of(opt_.max_pages, kNoSlot);
  for (uint32_t i = 0; i < opt_.max_pages; ++i) {
    if (entries_[i].state != 2) continue;
    pos_of[i] = static_cast<uint32_t>(live.size());
    live.push_back(i);
  }

  std::vector<std::vector<uint32_t>> children(live.size());
  std::vector<uint32_t> roots;
  for (size_t i = 0; i < live.size(); ++i) {
    const Entry& e = entries_[live[i]];
    if (e.parent_slot == kNoSlot) {
      roots.push_back(static_cast<uint32_t>(i));
    } else if (e.parent_slot < opt_.max_pages && pos_of[e.parent_slot] != kNoSlot) {
      children[pos_of[e.parent_slot]].push_back(static_cast<uint32_t>(i));
    }
  }

  uint64_t depth_sum = 0;
  uint64_t max_depth = 0;
  std::deque<std::pair<uint32_t, uint32_t>> queue;  // (index, depth)
  for (uint32_t r : roots) queue.emplace_back(r, 0u);

  while (!queue.empty()) {
    auto [idx, depth] = queue.front();
    queue.pop_front();
    if (out->size() >= max_nodes) {
      if (truncated != nullptr) *truncated = true;
      break;
    }
    const Entry& e = entries_[live[idx]];
    TreeNode node;
    node.id = KeyShort(e.key);
    node.parent = e.parent.IsZero() ? std::string() : KeyShort(e.parent);
    node.depth = depth;
    node.children = static_cast<uint32_t>(children[idx].size());
    node.tier_mask = e.mask;
    node.hits = e.hits.load(std::memory_order_relaxed);
    uint64_t tick = e.last_access.load(std::memory_order_relaxed);
    node.last_access_us = tick > opt_.start_ns ? (tick - opt_.start_ns) / 1000 : 0;
    node.bytes = opt_.page_bytes;
    out->push_back(std::move(node));

    depth_sum += depth;
    max_depth = std::max<uint64_t>(max_depth, depth);
    for (uint32_t c : children[idx]) queue.emplace_back(c, depth + 1);
  }

  if (stats != nullptr) {
    stats->pages = live.size();
    stats->roots = roots.size();
    stats->max_depth = max_depth;
    stats->avg_depth = out->empty() ? 0.0 : static_cast<double>(depth_sum) / out->size();
    for (uint32_t slot : live) {
      const Entry& e = entries_[slot];
      if (e.child_count == 0) stats->leaves++;
      for (int t = 0; t < kNumTiers; ++t) {
        if (e.mask & (1u << t)) stats->residency[t]++;
      }
    }
  }
}

void PageDirectory::Stats(TreeStats* out) const {
  std::lock_guard<std::mutex> guard(mu_);
  *out = TreeStats{};
  if (opt_.max_pages == 0) return;

  constexpr uint32_t kUnknown = 0xFFFFFFFFu;
  std::vector<uint32_t> depth(opt_.max_pages, kUnknown);
  std::vector<uint32_t> path;
  uint64_t depth_sum = 0;

  for (uint32_t i = 0; i < opt_.max_pages; ++i) {
    const Entry& e = entries_[i];
    if (e.state != 2) continue;
    out->pages++;
    if (e.child_count == 0) out->leaves++;
    if (e.parent_slot == kNoSlot) out->roots++;
    for (int t = 0; t < kNumTiers; ++t) {
      if (e.mask & (1u << t)) out->residency[t]++;
    }

    if (depth[i] == kUnknown) {
      path.clear();
      uint32_t cur = i;
      bool known_base = false;
      uint32_t base = 0;
      while (true) {
        if (depth[cur] != kUnknown) {
          base = depth[cur];
          known_base = true;
          break;
        }
        path.push_back(cur);
        uint32_t p = entries_[cur].parent_slot;
        if (p == kNoSlot || p >= opt_.max_pages || entries_[p].state != 2) break;
        cur = p;
        if (path.size() > opt_.max_pages) break;  // defensive: a cycle cannot exist
      }
      uint32_t next = known_base ? base + 1 : 0;
      for (size_t k = path.size(); k-- > 0;) {
        depth[path[k]] = next;
        next++;
      }
    }
    depth_sum += depth[i];
    if (depth[i] > out->max_depth) out->max_depth = depth[i];
  }
  out->avg_depth = out->pages == 0 ? 0.0
                                   : static_cast<double>(depth_sum) / static_cast<double>(out->pages);
}

uint32_t PageDirectory::TierUsed(int t) const {
  std::lock_guard<std::mutex> guard(mu_);
  return tier_used_[t];
}

uint32_t PageDirectory::TierCap(int t) const {
  std::lock_guard<std::mutex> guard(mu_);
  return opt_.tier_cap_pages[t];
}








uint64_t PageDirectory::Pages() const {
  std::lock_guard<std::mutex> guard(mu_);
  return live_pages_;
}

}  // namespace kvflow
