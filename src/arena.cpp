#include "kvflow/arena.h"

#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

namespace kvflow {

namespace {
constexpr size_t kHugeAlign = 2ull << 20;  // 2 MiB
constexpr size_t kPageSize = 4096;

size_t RoundUp(size_t v, size_t a) { return (v + a - 1) / a * a; }
}  // namespace

SlotPool::SlotPool(uint32_t slots) : slots_(slots) {
  next_ = std::make_unique<std::atomic<uint32_t>[]>(slots == 0 ? 1 : slots);
  touched_ = std::make_unique<std::atomic<uint8_t>[]>(slots == 0 ? 1 : slots);
  for (uint32_t i = 0; i < slots; ++i) touched_[i].store(0, std::memory_order_relaxed);
  // The empty list is marked by the invalid slot in the low half of the head;
  // anything else would make the first pushed slot point back into the list.
  head_.store(static_cast<uint64_t>(kInvalidSlot), std::memory_order_relaxed);
  // Push in reverse so that slot 0 is handed out first.
  for (uint32_t i = slots; i-- > 0;) {
    uint64_t h = head_.load(std::memory_order_relaxed);
    next_[i].store(static_cast<uint32_t>(h), std::memory_order_relaxed);
    uint64_t nh = (static_cast<uint64_t>(static_cast<uint32_t>(h >> 32) + 1) << 32) | i;
    head_.store(nh, std::memory_order_relaxed);
  }
}

uint32_t SlotPool::Acquire() {
  uint64_t h = head_.load(std::memory_order_acquire);
  for (;;) {
    uint32_t idx = static_cast<uint32_t>(h);
    if (idx == kInvalidSlot) return kInvalidSlot;
    uint32_t nx = next_[idx].load(std::memory_order_relaxed);
    uint64_t nh = (static_cast<uint64_t>(static_cast<uint32_t>(h >> 32) + 1) << 32) | nx;
    if (head_.compare_exchange_weak(h, nh, std::memory_order_acq_rel,
                                    std::memory_order_acquire)) {
      used_.fetch_add(1, std::memory_order_relaxed);
      if (touched_[idx].exchange(1, std::memory_order_relaxed) != 0) {
        reuse_.fetch_add(1, std::memory_order_relaxed);
      }
      return idx;
    }
  }
}

void SlotPool::Release(uint32_t slot) {
  uint64_t h = head_.load(std::memory_order_acquire);
  for (;;) {
    next_[slot].store(static_cast<uint32_t>(h), std::memory_order_relaxed);
    uint64_t nh = (static_cast<uint64_t>(static_cast<uint32_t>(h >> 32) + 1) << 32) | slot;
    if (head_.compare_exchange_weak(h, nh, std::memory_order_acq_rel,
                                    std::memory_order_acquire)) {
      break;
    }
  }
  used_.fetch_sub(1, std::memory_order_relaxed);
}

std::unique_ptr<PageArena> PageArena::Create(const Options& opt, Status* st) {
  std::unique_ptr<PageArena> arena(new PageArena());
  arena->slot_bytes_ = RoundUp(opt.slot_bytes == 0 ? kPageSize : opt.slot_bytes, kPageSize);
  arena->slots_ = opt.slots;
  size_t bytes = arena->slot_bytes_ * static_cast<size_t>(opt.slots);
  arena->pool_ = std::make_unique<SlotPool>(opt.slots);
  if (bytes == 0) {
    if (st) *st = Status::OK();
    return arena;
  }

  // Try explicit huge pages first; most systems have none reserved, so the
  // normal path is a 2 MiB-aligned mapping advised into transparent huge pages.
  void* raw = nullptr;
  size_t raw_bytes = bytes;
  if (opt.hugepage) {
#ifdef MAP_HUGETLB
    raw = mmap(nullptr, RoundUp(bytes, kHugeAlign), PROT_READ | PROT_WRITE,
               MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    if (raw != MAP_FAILED) {
      raw_bytes = RoundUp(bytes, kHugeAlign);
      arena->hugepage_active_ = true;
    }
#endif
  }
  if (raw == nullptr || raw == MAP_FAILED) {
    raw_bytes = bytes + kHugeAlign;  // over-allocate so we can align the start
    raw = mmap(nullptr, raw_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
      if (st) *st = Status::NoMem("mmap failed for the host arena");
      return nullptr;
    }
  }

  arena->raw_ = static_cast<uint8_t*>(raw);
  arena->raw_bytes_ = raw_bytes;
  uintptr_t base = reinterpret_cast<uintptr_t>(raw);
  base = (base + kHugeAlign - 1) & ~(static_cast<uintptr_t>(kHugeAlign) - 1);
  arena->base_ = reinterpret_cast<uint8_t*>(base);

  if (opt.hugepage && !arena->hugepage_active_) {
#ifdef MADV_HUGEPAGE
    if (madvise(arena->base_, bytes, MADV_HUGEPAGE) == 0) arena->hugepage_active_ = true;
#endif
  }
  if (opt.populate) {
    // Touch every 4 KiB page after the hugepage advice so the kernel backs the
    // arena with huge pages now instead of faulting them in on the hot path.
    volatile uint8_t* p = arena->base_;
    for (size_t off = 0; off < bytes; off += kPageSize) p[off] = 0;
  }
  if (opt.pin) {
    arena->mlocked_ = mlock(arena->base_, bytes) == 0;
  }
  if (st) *st = Status::OK();
  return arena;
}

PageArena::~PageArena() {
  if (raw_ != nullptr) munmap(raw_, raw_bytes_);
}

size_t PageArena::HugepageBytes() const {
  if (base_ == nullptr) return 0;
  std::ifstream in("/proc/self/smaps");
  if (!in.is_open()) return 0;
  uintptr_t want = reinterpret_cast<uintptr_t>(base_);
  std::string line;
  bool in_region = false;
  size_t total = 0;
  while (std::getline(in, line)) {
    if (line.size() > 16 && line.find('-') != std::string::npos &&
        (line[0] >= '0' && line[0] <= '9')) {
      unsigned long long lo = 0, hi = 0;
      if (std::sscanf(line.c_str(), "%llx-%llx", &lo, &hi) == 2) {
        in_region = want >= lo && want < hi;
      }
      continue;
    }
    if (in_region && line.rfind("AnonHugePages:", 0) == 0) {
      std::istringstream ss(line.substr(14));
      size_t kb = 0;
      ss >> kb;
      total += kb * 1024;
    }
  }
  return total;
}

}  // namespace kvflow
