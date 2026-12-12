// Key -> slot index with lock-free reads.
//
// Writers (directory mutations) take a per-shard spin lock and bump a
// per-slot sequence number around each change. Readers probe without any lock:
// they snapshot a slot and retry if the sequence number moved, which makes a
// torn read impossible without ever blocking a reader. This is the structure
// behind the scheduler-side match path, which must not contend with the
// workers that publish, promote and evict pages.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/hash.h"

namespace kvflow {

class SeqlockIndex {
 public:
  // `expected_entries` sizes the initial tables (load factor <= 0.5).
  SeqlockIndex(size_t expected_entries, size_t shards = 64);
  ~SeqlockIndex();

  SeqlockIndex(const SeqlockIndex&) = delete;
  SeqlockIndex& operator=(const SeqlockIndex&) = delete;

  // Lock-free. Returns false when the key is absent.
  bool Find(const Key128& key, uint32_t* value) const;

  // Writer path. Returns true when the key was newly inserted, false when an
  // existing key's value was replaced. Grows the shard when it gets crowded.
  bool Insert(const Key128& key, uint32_t value);

  // Writer path. Returns true when the key was present and removed.
  bool Erase(const Key128& key);

  size_t Size() const;
  uint64_t ReaderRetries() const { return retries_.load(std::memory_order_relaxed); }
  uint64_t GrowCount() const { return grows_.load(std::memory_order_relaxed); }

 private:
  struct Slot {
    std::atomic<uint32_t> seq{0};    // odd while a writer owns the slot
    std::atomic<uint32_t> state{0};  // 0 empty, 1 used, 2 tombstone
    std::atomic<uint64_t> key_lo{0};
    std::atomic<uint64_t> key_hi{0};
    std::atomic<uint32_t> value{0};
  };

  // A table is immutable once published, so a reader that loads the pointer
  // can read cap/mask from it without racing the grower.
  struct Table {
    std::unique_ptr<Slot[]> slots;
    size_t cap = 0;
    size_t mask = 0;
  };

  struct alignas(kCacheLine) Shard {
    std::atomic<Table*> table{nullptr};
    std::atomic<uint64_t> generation{0};
    size_t used = 0;  // live + tombstones, writer-only
    size_t live = 0;  // writer-only
    std::atomic<uint32_t> lock{0};
    std::atomic<size_t> count{0};
  };

  static constexpr uint32_t kEmpty = 0;
  static constexpr uint32_t kUsed = 1;
  static constexpr uint32_t kTombstone = 2;

  size_t ShardOf(const Key128& k) const;
  static size_t SlotOf(const Key128& k, size_t mask);

  void Lock(Shard* s);
  void Unlock(Shard* s);
  void GrowShard(size_t shard_idx);
  static Table* NewTable(size_t cap);

  size_t shard_count_ = 0;
  std::unique_ptr<Shard[]> shards_;
  mutable std::atomic<uint64_t> retries_{0};
  std::atomic<uint64_t> grows_{0};
  std::mutex grow_mu_;           // serializes table replacement
  std::vector<Table*> garbage_;  // retired tables, freed in the destructor
};

}  // namespace kvflow
