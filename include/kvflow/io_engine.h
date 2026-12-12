// Asynchronous file IO.
//
// Two interchangeable engines sit behind one interface:
//
//   uring   raw io_uring syscalls (no liburing dependency): submission and
//           completion rings, registered buffers and fixed files, optional
//           SQPOLL. Used only when the kernel and the sandbox allow it.
//   posix   a worker pool doing pread/pwrite on the same operations.
//
// Callers submit the same IoOp either way, so the engine's load and
// write-behind pipelines are identical on both paths. The io_uring probe runs
// once at startup and falls back to posix when the syscall is unavailable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/tier.h"

namespace kvflow {

struct IoOp {
  enum Kind : uint8_t { kRead = 0, kWrite = 1 };
  Kind kind = kRead;
  int fd = -1;
  void* buf = nullptr;
  uint64_t offset = 0;
  uint32_t len = 0;
  uint32_t tier = 0;
  IoDone done;
};

struct IoEngineOptions {
  uint32_t workers = 0;       // 0 = auto (hardware concurrency, capped)
  uint32_t queue_depth = 256; // io_uring entries / worker queue depth
  bool prefer_uring = true;
  bool sqpoll = false;
  // Optional bandwidth/latency shaping, used to emulate devices in mock runs.
  // Indexed by TierKind, so one engine can serve tiers of very different speeds.
  uint64_t throttle_bw_mbps[kNumTiers] = {0, 0, 0, 0};  // 0 = unlimited
  uint64_t throttle_latency_us[kNumTiers] = {0, 0, 0, 0};
};

class IoEngine {
 public:
  virtual ~IoEngine() = default;

  virtual const char* name() const = 0;
  virtual void Submit(const IoOp& op) = 0;
  // Submitting a group lets the io_uring path fill several entries and enter
  // the kernel once, which is what a multi-page restore wants.
  virtual void SubmitBatch(const IoOp* ops, size_t n) {
    for (size_t i = 0; i < n; ++i) Submit(ops[i]);
  }
  virtual void Drain() = 0;
  virtual void Shutdown() = 0;

  virtual bool uring() const { return false; }
  virtual bool registered_buffers() const { return false; }
  virtual bool fixed_files() const { return false; }
  virtual uint32_t queue_depth() const { return 0; }
  virtual uint32_t workers() const { return 0; }
  virtual uint64_t ops() const { return 0; }

  // Kernel-side resource registration. Only the io_uring engine implements
  // these; the posix pool returns false and the caller simply carries on.
  virtual bool RegisterFiles(const std::vector<int>& fds) { return false; }
  virtual bool RegisterBuffers(const std::vector<std::pair<void*, size_t>>& bufs) {
    return false;
  }
};

// True when io_uring_setup succeeds in this process.
bool IoUringProbe(std::string* why);

std::unique_ptr<IoEngine> MakeIoEngine(const IoEngineOptions& opt, Status* st);

// Implemented in io_uring_engine.cpp; returns nullptr when the ring cannot be
// set up (unsupported kernel, seccomp, memory limits).
std::unique_ptr<IoEngine> MakeUringIoEngine(const IoEngineOptions& opt, Status* st);

// Applies a bandwidth/latency model to an operation, sleeping on the calling
// worker thread. Used to make mock runs produce believable traces.
void ApplyThrottle(uint64_t bytes, uint64_t bw_mbps, uint64_t latency_us);

}  // namespace kvflow
