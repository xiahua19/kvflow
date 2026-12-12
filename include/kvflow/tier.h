// Storage tiers.
//
// A tier owns fixed-size page slots and the IO to reach them. The four tiers
// differ only in where the bytes live and how they are moved:
//
//   gpu     device memory (mock: aligned host memory, CUDA: cudaMalloc)
//   host    2 MiB-aligned hugepage arena, optionally mlocked
//   ssd     slotted segment files, O_DIRECT + io_uring when available
//   remote  a peer's registered memory, reached with one-sided reads/writes
//
// The engine only ever asks a tier for a slot, moves bytes in or out of it, and
// releases it. Which tier holds which page is the directory's business.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "kvflow/common.h"
#include "kvflow/hash.h"

namespace kvflow {

enum class TierKind : int { Gpu = 0, Host = 1, Ssd = 2, Remote = 3 };
inline constexpr int kNumTiers = 4;

const char* TierName(TierKind k);
inline uint32_t TierBit(TierKind k) { return 1u << static_cast<int>(k); }
inline bool TierInMask(uint32_t mask, TierKind k) { return (mask & TierBit(k)) != 0; }

inline constexpr uint64_t kInvalidLoc = ~0ull;

// Completion callback for asynchronous tier operations. Runs on an IO worker,
// so it must not block on the engine's directory mutex for long.
struct IoDone {
  void (*fn)(void* ctx, int status) = nullptr;
  void* ctx = nullptr;
};

enum class Target : uint8_t { Host = 0, Device = 1 };

// What a tier can say about the memory it owns. Only memory-backed tiers fill
// this in; the others leave it zeroed.
struct TierMemoryInfo {
  bool hugepage = false;
  bool mlocked = false;
  uint64_t arena_bytes = 0;
  uint64_t slots_total = 0;
  uint64_t slots_used = 0;
  uint64_t free_list_reuse = 0;
};

// Identity of the page being written. Durable tiers persist it next to the
// bytes so a restarted process can rebuild its directory.
struct PageMeta {
  Key128 key;
  Key128 parent;
  uint64_t tick = 0;
};

class Tier {
 public:
  virtual ~Tier() = default;

  virtual TierKind kind() const = 0;
  virtual uint32_t slot_bytes() const = 0;     // bytes reserved per page slot
  virtual uint64_t capacity_bytes() const = 0;
  virtual uint32_t slot_count() const = 0;
  virtual uint32_t slots_used() const = 0;

  // Slot lifecycle. Acquire returns kInvalidLoc when the tier is full; the
  // directory guarantees a free slot exists before it asks for one.
  virtual uint64_t Acquire() = 0;
  virtual void Release(uint64_t loc) = 0;

  // Host-visible pointer for a slot, or nullptr when the bytes are not
  // directly addressable (device memory, files, remote memory).
  virtual void* Map(uint64_t loc) { return nullptr; }

  // Blocking transfers, used by recovery, the synchronous load path and tests.
  virtual Status Read(uint64_t loc, void* dst, size_t n) = 0;
  virtual Status Write(uint64_t loc, const void* src, size_t n) = 0;
  virtual Status WritePage(uint64_t loc, const PageMeta& meta, const void* src, size_t n) {
    return Write(loc, src, n);
  }

  // Asynchronous transfers; `done` runs on an IO worker.
  virtual void SubmitRead(uint64_t loc, void* dst, size_t n, Target target, IoDone done) = 0;
  virtual void SubmitWrite(uint64_t loc, const void* src, size_t n, IoDone done) = 0;

  // Restores several whole slots at once. Tiers that can issue a group of
  // operations in one kernel entry override this; the default is a plain loop.
  // Each slot gets its own completion, so callers keep per-page bookkeeping.
  virtual void SubmitReadBatch(const uint64_t* locs, void* const* dsts, const IoDone* dones,
                               size_t count, Target target) {
    for (size_t i = 0; i < count; ++i) {
      SubmitRead(locs[i], dsts[i], slot_bytes(), target, dones[i]);
    }
  }
  virtual void SubmitWritePage(uint64_t loc, const PageMeta& meta, const void* src, size_t n,
                               IoDone done) {
    SubmitWrite(loc, src, n, done);
  }

  // Waits for every submitted operation to complete.
  virtual void Drain() {}
  // Human-readable description of the active acceleration path.
  virtual std::string Describe() const { return TierName(kind()); }
  virtual void MemoryInfo(TierMemoryInfo* out) const { *out = TierMemoryInfo{}; }
};

}  // namespace kvflow
