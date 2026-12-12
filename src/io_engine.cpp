#include "kvflow/io_engine.h"

#include <errno.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "kvflow/ring.h"

#ifdef __linux__
#include <linux/io_uring.h>
#endif

namespace kvflow {

void ApplyThrottle(uint64_t bytes, uint64_t bw_mbps, uint64_t latency_us) {
  uint64_t ns = latency_us * 1000;
  if (bw_mbps != 0) {
    // 1 MB/s is 1 byte per microsecond.
    ns += (bytes * 1000) / bw_mbps;
  }
  if (ns == 0) return;
  struct timespec ts;
  ts.tv_sec = static_cast<time_t>(ns / 1000000000ull);
  ts.tv_nsec = static_cast<long>(ns % 1000000000ull);
  while (nanosleep(&ts, &ts) != 0 && errno == EINTR) {
  }
}

bool IoUringProbe(std::string* why) {
#ifdef __linux__
  struct io_uring_params params;
  std::memset(&params, 0, sizeof(params));
  int fd = static_cast<int>(syscall(__NR_io_uring_setup, 8, &params));
  if (fd < 0) {
    if (why != nullptr) *why = std::string("io_uring_setup: ") + strerror(errno);
    return false;
  }
  close(fd);
  return true;
#else
  if (why != nullptr) *why = "io_uring needs Linux";
  return false;
#endif
}

namespace {

// Worker pool doing pread/pwrite. This is the portable path and the one that
// runs whenever io_uring is unavailable, so the pipeline above it is exercised
// on every machine.
class PosixIoEngine : public IoEngine {
 public:
  explicit PosixIoEngine(const IoEngineOptions& opt)
      : queue_(std::max<size_t>(64, opt.queue_depth)) {
    for (int t = 0; t < kNumTiers; ++t) {
      bw_mbps_[t] = opt.throttle_bw_mbps[t];
      latency_us_[t] = opt.throttle_latency_us[t];
    }
    uint32_t workers = opt.workers;
    if (workers == 0) {
      workers = std::max(2u, std::min(16u, std::thread::hardware_concurrency()));
    }
    workers_ = workers;
    threads_.reserve(workers);
    for (uint32_t i = 0; i < workers; ++i) {
      threads_.emplace_back([this] { WorkerLoop(); });
    }
  }

  ~PosixIoEngine() override { Shutdown(); }

  const char* name() const override { return "posix-pool"; }
  uint32_t workers() const override { return workers_; }
  uint32_t queue_depth() const override { return static_cast<uint32_t>(queue_.capacity()); }
  uint64_t ops() const override { return ops_.load(std::memory_order_relaxed); }

  void Submit(const IoOp& op) override {
    inflight_.fetch_add(1, std::memory_order_acq_rel);
    if (queue_.TryPush(op)) {
      work_cv_.notify_one();
      return;
    }
    // Queue full: run it here rather than blocking the request path. This is
    // the backpressure valve; the caller still gets asynchronous semantics for
    // everything that fit.
    RunOp(op);
  }

  void Drain() override {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return inflight_.load(std::memory_order_acquire) == 0; });
  }

  void Shutdown() override {
    if (stop_.exchange(true)) return;
    work_cv_.notify_all();
    for (std::thread& t : threads_) {
      if (t.joinable()) t.join();
    }
    threads_.clear();
  }

 private:
  void RunOp(const IoOp& op) {
    int err = 0;
    size_t done = 0;
    while (done < op.len) {
      ssize_t rc;
      if (op.kind == IoOp::kRead) {
        rc = pread(op.fd, static_cast<uint8_t*>(op.buf) + done, op.len - done,
                   static_cast<off_t>(op.offset + done));
      } else {
        rc = pwrite(op.fd, static_cast<const uint8_t*>(op.buf) + done, op.len - done,
                    static_cast<off_t>(op.offset + done));
      }
      if (rc < 0) {
        if (errno == EINTR) continue;
        err = errno;
        break;
      }
      if (rc == 0) {
        err = EIO;
        break;
      }
      done += static_cast<size_t>(rc);
    }
    ops_.fetch_add(1, std::memory_order_relaxed);
    int t = op.tier < kNumTiers ? static_cast<int>(op.tier) : 0;
    ApplyThrottle(op.len, bw_mbps_[t], latency_us_[t]);
    if (op.done.fn != nullptr) op.done.fn(op.done.ctx, err);
    if (inflight_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      std::lock_guard<std::mutex> lock(mu_);
      done_cv_.notify_all();
    }
  }

  void WorkerLoop() {
    IoOp op;
    while (!stop_.load(std::memory_order_acquire)) {
      if (queue_.TryPop(&op)) {
        RunOp(op);
        continue;
      }
      std::unique_lock<std::mutex> lock(mu_);
      work_cv_.wait_for(lock, std::chrono::microseconds(200),
                        [this] { return stop_.load() || queue_.ApproxSize() > 0; });
    }
    // Drain whatever is left so no completion is ever lost.
    while (queue_.TryPop(&op)) RunOp(op);
  }

  MpmcRing<IoOp> queue_;
  uint64_t bw_mbps_[kNumTiers] = {0, 0, 0, 0};
  uint64_t latency_us_[kNumTiers] = {0, 0, 0, 0};
  uint32_t workers_ = 0;
  std::vector<std::thread> threads_;
  std::atomic<bool> stop_{false};
  std::atomic<uint64_t> inflight_{0};
  std::atomic<uint64_t> ops_{0};
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
};

}  // namespace

std::unique_ptr<IoEngine> MakeIoEngine(const IoEngineOptions& opt, Status* st) {
  if (opt.prefer_uring) {
    std::unique_ptr<IoEngine> uring = MakeUringIoEngine(opt, st);
    if (uring != nullptr) return uring;
  }
  if (st != nullptr) *st = Status::OK();
  return std::make_unique<PosixIoEngine>(opt);
}

}  // namespace kvflow
