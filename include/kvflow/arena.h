// Fixed-size page slots.
//
// Every page in one engine has the same size, so allocation collapses to a
// free list of equally sized slots. SlotPool is that free list as a lock-free
// Treiber stack with a tagged head (the tag defeats ABA when a slot is popped
// and pushed back while another thread is mid-pop). PageArena adds the
// backing memory: one contiguous mapping, 2 MiB aligned and advised into
// transparent huge pages so that a page's bytes are reachable through a single
// TLB entry and the GPU (or an NVMe controller) can DMA into it without a
// page-table walk per 4 KiB.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "kvflow/common.h"

namespace kvflow {

inline constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;

class SlotPool {
 public:
  explicit SlotPool(uint32_t slots);

  uint32_t Acquire();          // kInvalidSlot when empty
  void Release(uint32_t slot);

  uint32_t slots() const { return slots_; }
  uint32_t used() const { return used_.load(std::memory_order_relaxed); }
  uint64_t reuse() const { return reuse_.load(std::memory_order_relaxed); }

 private:
  uint32_t slots_ = 0;
  std::unique_ptr<std::atomic<uint32_t>[]> next_;
  std::unique_ptr<std::atomic<uint8_t>[]> touched_;  // has this slot been used yet
  alignas(kCacheLine) std::atomic<uint64_t> head_{0};  // [tag:32][slot:32]
  alignas(kCacheLine) std::atomic<uint32_t> used_{0};
  std::atomic<uint64_t> reuse_{0};
};

class PageArena {
 public:
  struct Options {
    size_t slot_bytes = 0;
    uint32_t slots = 0;
    bool hugepage = true;   // try MAP_HUGETLB, then MADV_HUGEPAGE
    bool pin = false;       // try mlock
    bool populate = true;   // prefault so the hot path never page-faults
  };

  static std::unique_ptr<PageArena> Create(const Options& opt, Status* st);
  ~PageArena();

  PageArena(const PageArena&) = delete;
  PageArena& operator=(const PageArena&) = delete;

  SlotPool* pool() { return pool_.get(); }
  uint8_t* Ptr(uint32_t slot) { return base_ + static_cast<size_t>(slot) * slot_bytes_; }
  const uint8_t* Ptr(uint32_t slot) const {
    return base_ + static_cast<size_t>(slot) * slot_bytes_;
  }

  size_t slot_bytes() const { return slot_bytes_; }
  size_t bytes() const { return static_cast<size_t>(slot_bytes_) * slots_; }
  bool hugepage_active() const { return hugepage_active_; }
  bool mlocked() const { return mlocked_; }
  // AnonHugePages bytes backing this arena, read from /proc/self/smaps.
  size_t HugepageBytes() const;

 private:
  PageArena() = default;

  uint8_t* raw_ = nullptr;   // unaligned mapping base, for munmap
  size_t raw_bytes_ = 0;
  uint8_t* base_ = nullptr;  // 2 MiB aligned start
  size_t slot_bytes_ = 0;
  uint32_t slots_ = 0;
  bool hugepage_active_ = false;
  bool mlocked_ = false;
  std::unique_ptr<SlotPool> pool_;
};

}  // namespace kvflow
