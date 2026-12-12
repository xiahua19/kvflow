#include "kvflow/seqlock_index.h"

#include <thread>

namespace kvflow {

namespace {
inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

size_t RoundUpPow2(size_t v) {
  size_t cap = 16;
  while (cap < v) cap <<= 1;
  return cap;
}
}  // namespace

SeqlockIndex::SeqlockIndex(size_t expected_entries, size_t shards) {
  shard_count_ = shards == 0 ? 1 : shards;
  shards_ = std::make_unique<Shard[]>(shard_count_);
  size_t per_shard = RoundUpPow2((expected_entries / shard_count_ + 1) * 2);
  for (size_t i = 0; i < shard_count_; ++i) {
    Table* t = NewTable(per_shard);
    shards_[i].table.store(t, std::memory_order_release);
  }
}

SeqlockIndex::~SeqlockIndex() {
  for (size_t i = 0; i < shard_count_; ++i) {
    delete shards_[i].table.load(std::memory_order_relaxed);
  }
  for (Table* t : garbage_) delete t;
}

SeqlockIndex::Table* SeqlockIndex::NewTable(size_t cap) {
  Table* t = new Table();
  t->slots = std::make_unique<Slot[]>(cap);
  t->cap = cap;
  t->mask = cap - 1;
  return t;
}

size_t SeqlockIndex::ShardOf(const Key128& k) const {
  return static_cast<size_t>(MixA(k.lo ^ k.hi) % shard_count_);
}

size_t SeqlockIndex::SlotOf(const Key128& k, size_t mask) {
  return static_cast<size_t>(MixB(k.lo ^ Rotl64(k.hi, 31)) & mask);
}

void SeqlockIndex::Lock(Shard* s) {
  for (;;) {
    if (s->lock.exchange(1, std::memory_order_acquire) == 0) return;
    while (s->lock.load(std::memory_order_relaxed) != 0) CpuRelax();
  }
}

void SeqlockIndex::Unlock(Shard* s) { s->lock.store(0, std::memory_order_release); }

bool SeqlockIndex::Find(const Key128& key, uint32_t* value) const {
  for (int attempt = 0; attempt < 8; ++attempt) {
    const Shard& sh = shards_[ShardOf(key)];
    const Table* t = sh.table.load(std::memory_order_acquire);
    uint64_t gen = sh.generation.load(std::memory_order_acquire);
    const Slot* slots = t->slots.get();
    size_t mask = t->mask;
    size_t start = SlotOf(key, mask);

    bool retry = false;
    bool found = false;
    for (size_t n = 0; n <= mask; ++n) {
      const Slot& s = slots[(start + n) & mask];
      uint32_t seq1 = s.seq.load(std::memory_order_acquire);
      if (seq1 & 1u) {  // a writer owns this slot right now
        retry = true;
        break;
      }
      uint32_t state = s.state.load(std::memory_order_relaxed);
      uint64_t klo = s.key_lo.load(std::memory_order_relaxed);
      uint64_t khi = s.key_hi.load(std::memory_order_relaxed);
      uint32_t v = s.value.load(std::memory_order_relaxed);
      uint32_t seq2 = s.seq.load(std::memory_order_acquire);
      if (seq1 != seq2) {
        retry = true;
        break;
      }
      if (state == kEmpty) break;  // end of the probe chain
      if (state == kUsed && klo == key.lo && khi == key.hi) {
        *value = v;
        found = true;
        break;
      }
    }

    if (retry) {
      retries_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (sh.generation.load(std::memory_order_acquire) != gen) {
      // The table was replaced while we probed; the old table may be missing
      // keys that moved into the new one, so probe again.
      retries_.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    return found;
  }
  return false;  // give up: a false miss only costs a recomputation
}

bool SeqlockIndex::Insert(const Key128& key, uint32_t value) {
  size_t shard_idx = ShardOf(key);
  Shard& sh = shards_[shard_idx];
  Lock(&sh);
  Table* t = sh.table.load(std::memory_order_relaxed);
  size_t start = SlotOf(key, t->mask);

  for (size_t n = 0; n <= t->mask; ++n) {
    Slot& s = t->slots[(start + n) & t->mask];
    uint32_t state = s.state.load(std::memory_order_relaxed);
    if (state == kUsed && s.key_lo.load(std::memory_order_relaxed) == key.lo &&
        s.key_hi.load(std::memory_order_relaxed) == key.hi) {
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      s.value.store(value, std::memory_order_relaxed);
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      Unlock(&sh);
      return false;
    }
    if (state == kEmpty) {
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      s.key_lo.store(key.lo, std::memory_order_relaxed);
      s.key_hi.store(key.hi, std::memory_order_relaxed);
      s.value.store(value, std::memory_order_relaxed);
      s.state.store(kUsed, std::memory_order_relaxed);
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      sh.live++;
      sh.used++;
      sh.count.store(sh.live, std::memory_order_relaxed);
      bool crowded = sh.used * 2 > t->cap;
      Unlock(&sh);
      if (crowded) GrowShard(shard_idx);
      return true;
    }
  }

  // Every slot is live or a tombstone: grow and retry.
  Unlock(&sh);
  GrowShard(shard_idx);
  return Insert(key, value);
}

bool SeqlockIndex::Erase(const Key128& key) {
  Shard& sh = shards_[ShardOf(key)];
  Lock(&sh);
  Table* t = sh.table.load(std::memory_order_relaxed);
  size_t start = SlotOf(key, t->mask);

  for (size_t n = 0; n <= t->mask; ++n) {
    Slot& s = t->slots[(start + n) & t->mask];
    uint32_t state = s.state.load(std::memory_order_relaxed);
    if (state == kEmpty) break;
    if (state == kUsed && s.key_lo.load(std::memory_order_relaxed) == key.lo &&
        s.key_hi.load(std::memory_order_relaxed) == key.hi) {
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      s.state.store(kTombstone, std::memory_order_relaxed);
      s.seq.fetch_add(1, std::memory_order_acq_rel);
      sh.live--;
      sh.count.store(sh.live, std::memory_order_relaxed);
      Unlock(&sh);
      return true;
    }
  }
  Unlock(&sh);
  return false;
}

void SeqlockIndex::GrowShard(size_t shard_idx) {
  std::lock_guard<std::mutex> guard(grow_mu_);
  Shard& sh = shards_[shard_idx];
  Lock(&sh);
  Table* old = sh.table.load(std::memory_order_relaxed);

  size_t live = 0;
  for (size_t i = 0; i < old->cap; ++i) {
    if (old->slots[i].state.load(std::memory_order_relaxed) == kUsed) live++;
  }
  size_t cap = old->cap;
  while (live * 2 > cap) cap <<= 1;  // keep the load factor at or below 0.5

  Table* fresh = NewTable(cap);
  for (size_t i = 0; i < old->cap; ++i) {
    const Slot& s = old->slots[i];
    if (s.state.load(std::memory_order_relaxed) != kUsed) continue;
    Key128 k{s.key_lo.load(std::memory_order_relaxed), s.key_hi.load(std::memory_order_relaxed)};
    uint32_t v = s.value.load(std::memory_order_relaxed);
    size_t start = SlotOf(k, fresh->mask);
    for (size_t n = 0; n <= fresh->mask; ++n) {
      Slot& d = fresh->slots[(start + n) & fresh->mask];
      if (d.state.load(std::memory_order_relaxed) == kEmpty) {
        d.key_lo.store(k.lo, std::memory_order_relaxed);
        d.key_hi.store(k.hi, std::memory_order_relaxed);
        d.value.store(v, std::memory_order_relaxed);
        d.state.store(kUsed, std::memory_order_relaxed);
        break;
      }
    }
  }

  sh.table.store(fresh, std::memory_order_release);
  sh.generation.fetch_add(1, std::memory_order_release);
  sh.live = live;
  sh.used = live;
  sh.count.store(live, std::memory_order_relaxed);
  garbage_.push_back(old);  // readers may still be probing it
  Unlock(&sh);
  grows_.fetch_add(1, std::memory_order_relaxed);
}

size_t SeqlockIndex::Size() const {
  size_t total = 0;
  for (size_t i = 0; i < shard_count_; ++i) {
    total += shards_[i].count.load(std::memory_order_relaxed);
  }
  return total;
}

}  // namespace kvflow
