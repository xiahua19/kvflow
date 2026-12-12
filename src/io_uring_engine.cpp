// io_uring IO engine, written directly against the kernel ABI so the build has
// no liburing dependency.
//
// What it uses and why:
//   * submission/completion rings with a batched submit path, so restoring a
//     whole prompt is one io_uring_enter instead of one syscall per page;
//   * fixed files (IORING_REGISTER_FILES) for the segment descriptors, which
//     removes the per-operation fd lookup;
//   * registered buffers (IORING_REGISTER_BUFFERS) for the aligned bounce
//     buffers used when a read targets device memory, which removes the
//     per-operation buffer pinning.
//
// The path is chosen at runtime: MakeUringIoEngine returns nullptr when the
// ring cannot be created, and the engine falls back to the posix pool. On a
// sandbox that blocks io_uring_setup (as most containers do) everything below
// is compiled but never exercised, which is why the fallback is a first-class
// path rather than an error case.
#include "kvflow/io_engine.h"

#include <errno.h>
#include <string.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace kvflow {
namespace {

inline int UringEnter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return static_cast<int>(syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags,
                                  nullptr, 0));
}

class UringIoEngine : public IoEngine {
 public:
  static std::unique_ptr<UringIoEngine> Create(const IoEngineOptions& opt, Status* st) {
    std::unique_ptr<UringIoEngine> e(new UringIoEngine());
    uint32_t entries = opt.queue_depth == 0 ? 256 : opt.queue_depth;
    struct io_uring_params params;
    std::memset(&params, 0, sizeof(params));
    if (opt.sqpoll) params.flags |= IORING_SETUP_SQPOLL;

    int fd = static_cast<int>(syscall(__NR_io_uring_setup, entries, &params));
    if (fd < 0) {
      if (st != nullptr) {
        *st = Status::Unsupported(std::string("io_uring_setup: ") + strerror(errno));
      }
      return nullptr;
    }
    e->fd_ = fd;
    e->entries_ = params.sq_entries;
    for (int t = 0; t < kNumTiers; ++t) {
      e->bw_mbps_[t] = opt.throttle_bw_mbps[t];
      e->latency_us_[t] = opt.throttle_latency_us[t];
    }

    size_t sq_ring_sz = params.sq_off.array + params.sq_entries * sizeof(unsigned);
    size_t cq_ring_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    bool single = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
    if (single) {
      if (cq_ring_sz > sq_ring_sz) sq_ring_sz = cq_ring_sz;
      cq_ring_sz = sq_ring_sz;
    }

    void* sq = mmap(nullptr, sq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                    IORING_OFF_SQ_RING);
    if (sq == MAP_FAILED) {
      if (st != nullptr) *st = Status::Unsupported("mmap of the submission ring failed");
      close(fd);
      return nullptr;
    }
    void* cq = sq;
    if (!single) {
      cq = mmap(nullptr, cq_ring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd,
                IORING_OFF_CQ_RING);
      if (cq == MAP_FAILED) {
        munmap(sq, sq_ring_sz);
        close(fd);
        if (st != nullptr) *st = Status::Unsupported("mmap of the completion ring failed");
        return nullptr;
      }
    }
    void* sqes = mmap(nullptr, params.sq_entries * sizeof(struct io_uring_sqe),
                      PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
      if (!single) munmap(cq, cq_ring_sz);
      munmap(sq, sq_ring_sz);
      close(fd);
      if (st != nullptr) *st = Status::Unsupported("mmap of the submission entries failed");
      return nullptr;
    }

    e->sq_ptr_ = sq;
    e->sq_ring_sz_ = sq_ring_sz;
    e->cq_ptr_ = cq;
    e->cq_ring_sz_ = cq_ring_sz;
    e->sqes_ptr_ = sqes;
    e->sqes_sz_ = params.sq_entries * sizeof(struct io_uring_sqe);

    uint8_t* sqb = static_cast<uint8_t*>(sq);
    uint8_t* cqb = static_cast<uint8_t*>(cq);
    e->sq_head_ = reinterpret_cast<unsigned*>(sqb + params.sq_off.head);
    e->sq_tail_ = reinterpret_cast<unsigned*>(sqb + params.sq_off.tail);
    e->sq_mask_ = reinterpret_cast<unsigned*>(sqb + params.sq_off.ring_mask);
    e->sq_array_ = reinterpret_cast<unsigned*>(sqb + params.sq_off.array);
    e->cq_head_ = reinterpret_cast<unsigned*>(cqb + params.cq_off.head);
    e->cq_tail_ = reinterpret_cast<unsigned*>(cqb + params.cq_off.tail);
    e->cq_mask_ = reinterpret_cast<unsigned*>(cqb + params.cq_off.ring_mask);
    e->cqes_ = reinterpret_cast<struct io_uring_cqe*>(cqb + params.cq_off.cqes);

    e->reaper_ = std::thread([raw = e.get()] { raw->ReapLoop(); });
    if (st != nullptr) *st = Status::OK();
    return e;
  }

  ~UringIoEngine() override { Shutdown(); }

  const char* name() const override { return "io_uring"; }
  bool uring() const override { return true; }
  bool registered_buffers() const override { return !buffers_.empty(); }
  bool fixed_files() const override { return !fd_index_.empty(); }
  uint32_t queue_depth() const override { return entries_; }
  uint32_t workers() const override { return 1; }
  uint64_t ops() const override { return ops_.load(std::memory_order_relaxed); }

  void Submit(const IoOp& op) override { SubmitBatch(&op, 1); }

  void SubmitBatch(const IoOp* ops, size_t n) override {
    if (n == 0) return;
    std::vector<size_t> inline_idx;
    unsigned submitted = 0;
    {
      std::lock_guard<std::mutex> lock(sq_mu_);
      for (size_t i = 0; i < n; ++i) {
        IoOp* heap = new IoOp(ops[i]);
        // Count it before the entry can reach the kernel, otherwise the reaper
        // could complete it and drive the counter below zero.
        inflight_.fetch_add(1, std::memory_order_acq_rel);
        if (!FillSqe(heap)) {
          delete heap;
          inflight_.fetch_sub(1, std::memory_order_acq_rel);
          // Submission queue is full: flush what we have and let this one run
          // synchronously, so a caller is never blocked by a busy ring.
          FlushLocked(submitted);
          submitted = 0;
          inline_idx.push_back(i);
          continue;
        }
        submitted++;
      }
      FlushLocked(submitted);
    }
    for (size_t i : inline_idx) RunInline(ops[i]);
  }

  void Drain() override {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return inflight_.load(std::memory_order_acquire) == 0; });
  }

  void Shutdown() override {
    if (fd_ < 0) return;
    if (!stop_.exchange(true)) {
      // Wake the reaper with a no-op completion. The submission queue may be
      // full, so retry while the reaper frees entries.
      for (int attempt = 0; attempt < 200; ++attempt) {
        bool queued = false;
        {
          std::lock_guard<std::mutex> lock(sq_mu_);
          unsigned tail = *sq_tail_;
          unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
          if (tail - head < entries_) {
            unsigned idx = tail & *sq_mask_;
            struct io_uring_sqe* sqe = &sqes()[idx];
            std::memset(sqe, 0, sizeof(*sqe));
            sqe->opcode = IORING_OP_NOP;
            sqe->user_data = 0;
            sq_array_[idx] = idx;
            __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
            UringEnter(fd_, 1, 0, 0);
            queued = true;
          } else {
            FlushLocked(0);
          }
        }
        if (queued) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    if (reaper_.joinable()) reaper_.join();
    if (sqes_ptr_ != nullptr) munmap(sqes_ptr_, sqes_sz_);
    if (cq_ptr_ != nullptr && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_ring_sz_);
    if (sq_ptr_ != nullptr) munmap(sq_ptr_, sq_ring_sz_);
    close(fd_);
    fd_ = -1;
  }

  bool RegisterFiles(const std::vector<int>& fds) override {
    if (fds.empty()) return false;
    std::vector<int> copy = fds;
    int rc = static_cast<int>(
        syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, copy.data(), copy.size()));
    if (rc < 0) return false;
    std::lock_guard<std::mutex> lock(sq_mu_);
    for (size_t i = 0; i < copy.size(); ++i) {
      fd_index_[copy[i]] = static_cast<int>(i);
    }
    return true;
  }

  bool RegisterBuffers(const std::vector<std::pair<void*, size_t>>& bufs) override {
    if (bufs.empty()) return false;
    std::vector<struct iovec> iov(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
      iov[i].iov_base = bufs[i].first;
      iov[i].iov_len = bufs[i].second;
    }
    int rc = static_cast<int>(
        syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS, iov.data(), iov.size()));
    if (rc < 0) return false;
    std::lock_guard<std::mutex> lock(sq_mu_);
    buffers_ = bufs;
    return true;
  }

 private:
  UringIoEngine() = default;

  struct io_uring_sqe* sqes() { return static_cast<struct io_uring_sqe*>(sqes_ptr_); }

  bool FillSqe(IoOp* op) {
    unsigned tail = *sq_tail_;
    unsigned head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
    if (tail - head >= entries_) return false;
    unsigned idx = tail & *sq_mask_;
    struct io_uring_sqe* sqe = &sqes()[idx];
    std::memset(sqe, 0, sizeof(*sqe));

    int buf_index = -1;
    for (size_t i = 0; i < buffers_.size(); ++i) {
      uintptr_t base = reinterpret_cast<uintptr_t>(buffers_[i].first);
      uintptr_t p = reinterpret_cast<uintptr_t>(op->buf);
      if (p >= base && p + op->len <= base + buffers_[i].second) {
        buf_index = static_cast<int>(i);
        break;
      }
    }
    bool read = op->kind == IoOp::kRead;
    if (buf_index >= 0) {
      sqe->opcode = read ? IORING_OP_READ_FIXED : IORING_OP_WRITE_FIXED;
      sqe->buf_index = static_cast<__u16>(buf_index);
    } else {
      sqe->opcode = read ? IORING_OP_READ : IORING_OP_WRITE;
    }

    auto it = fd_index_.find(op->fd);
    if (it != fd_index_.end()) {
      sqe->fd = it->second;
      sqe->flags |= IOSQE_FIXED_FILE;
    } else {
      sqe->fd = op->fd;
    }
    sqe->off = op->offset;
    sqe->addr = reinterpret_cast<uint64_t>(op->buf);
    sqe->len = op->len;
    sqe->user_data = reinterpret_cast<uint64_t>(op);

    sq_array_[idx] = idx;
    __atomic_store_n(sq_tail_, tail + 1, __ATOMIC_RELEASE);
    return true;
  }

  void FlushLocked(unsigned to_submit) {
    if (to_submit == 0) return;
    // On failure the entries stay queued and are submitted by the next enter,
    // so no completion is lost.
    UringEnter(fd_, to_submit, 0, 0);
  }

  void RunInline(const IoOp& op) {
    int err = 0;
    ssize_t rc = op.kind == IoOp::kRead
                     ? pread(op.fd, op.buf, op.len, static_cast<off_t>(op.offset))
                     : pwrite(op.fd, op.buf, op.len, static_cast<off_t>(op.offset));
    if (rc < 0) err = errno;
    ops_.fetch_add(1, std::memory_order_relaxed);
    int t = op.tier < kNumTiers ? static_cast<int>(op.tier) : 0;
    ApplyThrottle(op.len, bw_mbps_[t], latency_us_[t]);
    if (op.done.fn != nullptr) op.done.fn(op.done.ctx, err);
  }

  void ReapLoop() {
    for (;;) {
      int rc = UringEnter(fd_, 0, 1, IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        break;
      }
      unsigned head = *cq_head_;
      unsigned tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
      bool saw_shutdown = false;
      while (head != tail) {
        struct io_uring_cqe* cqe = &cqes_[head & *cq_mask_];
        uint64_t ud = cqe->user_data;
        int res = cqe->res;
        head++;
        if (ud == 0) {
          saw_shutdown = true;
          continue;
        }
        IoOp* op = reinterpret_cast<IoOp*>(ud);
        int err = res < 0 ? -res : 0;
        if (res >= 0 && static_cast<uint32_t>(res) != op->len) err = EIO;
        ops_.fetch_add(1, std::memory_order_relaxed);
        int tier = op->tier < kNumTiers ? static_cast<int>(op->tier) : 0;
        ApplyThrottle(op->len, bw_mbps_[tier], latency_us_[tier]);
        if (op->done.fn != nullptr) op->done.fn(op->done.ctx, err);
        delete op;
        if (inflight_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lock(mu_);
          done_cv_.notify_all();
        }
      }
      __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
      if (saw_shutdown && stop_.load(std::memory_order_acquire) &&
          inflight_.load(std::memory_order_acquire) == 0) {
        break;
      }
    }
  }

  int fd_ = -1;
  uint32_t entries_ = 0;
  uint64_t bw_mbps_[kNumTiers] = {0, 0, 0, 0};
  uint64_t latency_us_[kNumTiers] = {0, 0, 0, 0};

  void* sq_ptr_ = nullptr;
  size_t sq_ring_sz_ = 0;
  void* cq_ptr_ = nullptr;
  size_t cq_ring_sz_ = 0;
  void* sqes_ptr_ = nullptr;
  size_t sqes_sz_ = 0;

  unsigned* sq_head_ = nullptr;
  unsigned* sq_tail_ = nullptr;
  unsigned* sq_mask_ = nullptr;
  unsigned* sq_array_ = nullptr;
  unsigned* cq_head_ = nullptr;
  unsigned* cq_tail_ = nullptr;
  unsigned* cq_mask_ = nullptr;
  struct io_uring_cqe* cqes_ = nullptr;

  std::mutex sq_mu_;  // the submission ring is single-producer by design
  std::unordered_map<int, int> fd_index_;
  std::vector<std::pair<void*, size_t>> buffers_;

  std::thread reaper_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> inflight_{0};
  std::atomic<uint64_t> ops_{0};
  std::mutex mu_;
  std::condition_variable done_cv_;
};

}  // namespace

std::unique_ptr<IoEngine> MakeUringIoEngine(const IoEngineOptions& opt, Status* st) {
  Status local;
  std::unique_ptr<UringIoEngine> e = UringIoEngine::Create(opt, &local);
  if (e == nullptr) {
    if (st != nullptr) *st = local;
    return nullptr;
  }
  if (st != nullptr) *st = Status::OK();
  return e;
}

}  // namespace kvflow

#else  // !__linux__

namespace kvflow {
std::unique_ptr<IoEngine> MakeUringIoEngine(const IoEngineOptions&, Status* st) {
  if (st != nullptr) *st = Status::Unsupported("io_uring needs Linux");
  return nullptr;
}
}  // namespace kvflow

#endif
