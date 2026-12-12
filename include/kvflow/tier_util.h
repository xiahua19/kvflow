// Small pieces shared by the tier implementations.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/ring.h"

namespace kvflow {

// Lock-free slot allocator over a bitmap.
//
// The memory tiers use SlotPool (a Treiber stack) because their slots are
// interchangeable and freshly mapped. The SSD tier cannot: after a restart it
// must adopt exactly the slots that hold live records, and an arbitrary slot id
// has to be allocatable. A bitmap with a rotating cursor gives that, keeps
// allocation O(1) amortised and stays lock-free.
class SlotBitmap {
 public:
  explicit SlotBitmap(uint32_t slots) : slots_(slots), words_((slots + 63) / 64) {
    bits_ = std::make_unique<std::atomic<uint64_t>[]>(words_);
    for (uint32_t i = 0; i < words_; ++i) bits_[i].store(0, std::memory_order_relaxed);
  }

  uint32_t slots() const { return slots_; }
  uint32_t used() const { return used_.load(std::memory_order_relaxed); }

  // Marks a slot as taken without allocating it (recovery).
  void Occupy(uint32_t slot) {
    if (slot >= slots_) return;
    uint64_t mask = 1ull << (slot & 63);
    uint64_t prev = bits_[slot >> 6].fetch_or(mask, std::memory_order_acq_rel);
    if ((prev & mask) == 0) used_.fetch_add(1, std::memory_order_relaxed);
  }

  bool IsFree(uint32_t slot) const {
    if (slot >= slots_) return false;
    return (bits_[slot >> 6].load(std::memory_order_acquire) & (1ull << (slot & 63))) == 0;
  }

  // Returns kInvalidSlot when every slot is taken.
  uint32_t Acquire() {
    if (used_.load(std::memory_order_relaxed) >= slots_) return kInvalidSlot;
    uint32_t start = cursor_.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t probe = 0; probe < words_; ++probe) {
      uint32_t w = (start + probe) % words_;
      uint64_t cur = bits_[w].load(std::memory_order_acquire);
      while (cur != ~0ull) {
        int bit = __builtin_ctzll(~cur);
        uint64_t want = cur | (1ull << bit);
        if (bits_[w].compare_exchange_weak(cur, want, std::memory_order_acq_rel)) {
          uint32_t slot = w * 64 + static_cast<uint32_t>(bit);
          if (slot >= slots_) {  // tail of the last word
            bits_[w].fetch_and(~(1ull << bit), std::memory_order_acq_rel);
            return kInvalidSlot;
          }
          used_.fetch_add(1, std::memory_order_relaxed);
          return slot;
        }
      }
    }
    return kInvalidSlot;
  }

  void Release(uint32_t slot) {
    if (slot >= slots_) return;
    uint64_t mask = 1ull << (slot & 63);
    uint64_t prev = bits_[slot >> 6].fetch_and(~mask, std::memory_order_acq_rel);
    if ((prev & mask) != 0) used_.fetch_sub(1, std::memory_order_relaxed);
  }

 private:
  static constexpr uint32_t kInvalidSlot = 0xFFFFFFFFu;
  uint32_t slots_;
  uint32_t words_;
  std::unique_ptr<std::atomic<uint64_t>[]> bits_;
  std::atomic<uint32_t> cursor_{0};
  std::atomic<uint32_t> used_{0};
};

// A minimal worker pool for tiers whose "IO" is a memory copy.
//
// The host, GPU-mock and remote tiers have no file descriptor to hand to the
// IO engine, yet their completions must still run off the request thread: that
// is what lets a multi-page restore overlap its copies, and what keeps a
// simulated device's latency from blocking the scheduler. `workers == 0`
// degrades to running the work inline, which is the fastest option when no
// throttling is configured.
class WorkQueue {
 public:
  struct Item {
    void (*fn)(void* ctx) = nullptr;
    void* ctx = nullptr;
  };

  WorkQueue(uint32_t workers, uint32_t depth) : queue_(depth < 64 ? 64 : depth) {
    for (uint32_t i = 0; i < workers; ++i) threads_.emplace_back([this] { Loop(); });
  }

  ~WorkQueue() {
    stop_.store(true, std::memory_order_release);
    for (std::thread& t : threads_) {
      if (t.joinable()) t.join();
    }
  }

  WorkQueue(const WorkQueue&) = delete;
  WorkQueue& operator=(const WorkQueue&) = delete;

  bool async() const { return !threads_.empty(); }

  void Post(void (*fn)(void* ctx), void* ctx) {
    if (threads_.empty()) {
      fn(ctx);
      return;
    }
    inflight_.fetch_add(1, std::memory_order_acq_rel);
    Item item{fn, ctx};
    if (queue_.TryPush(item)) return;
    // Queue full: run it here rather than blocking the caller.
    fn(ctx);
    Complete();
  }

  void Drain() {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return inflight_.load(std::memory_order_acquire) == 0; });
  }

 private:
  void Complete() {
    if (inflight_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lock(mu_);
      done_cv_.notify_all();
    }
  }

  void Loop() {
    Item item;
    uint32_t idle = 0;
    for (;;) {
      if (queue_.TryPop(&item)) {
        item.fn(item.ctx);
        Complete();
        idle = 0;
        continue;
      }
      if (stop_.load(std::memory_order_acquire)) {
        // Drain what is left so no completion is ever lost, then exit.
        if (!queue_.TryPop(&item)) return;
        item.fn(item.ctx);
        Complete();
        continue;
      }
      // Spin briefly (a restore usually has more pages right behind this one),
      // then back off so idle tiers do not burn a core.
      if (++idle < 128) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }
  }

  MpmcRing<Item> queue_;
  std::vector<std::thread> threads_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> inflight_{0};
  std::mutex mu_;
  std::condition_variable done_cv_;
};

}  // namespace kvflow
