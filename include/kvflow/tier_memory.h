// GPU and host tiers: fixed-size slots in one contiguous mapping.
#pragma once

#include <cstdint>
#include <memory>

#include "kvflow/common.h"
#include "kvflow/tier.h"

namespace kvflow {

struct MemoryTierOptions {
  TierKind kind = TierKind::Host;
  uint32_t slot_bytes = 0;
  uint32_t slots = 0;
  bool hugepage = true;
  bool pin = false;
  bool populate = true;
  // Only meaningful with a CUDA build: allocate the slots in device memory, so
  // Map() returns nullptr and transfers become cudaMemcpy.
  bool device_memory = false;
  // 0 completes transfers inline on the calling thread; otherwise a small
  // worker pool runs them, which is what overlaps a multi-page restore.
  uint32_t workers = 0;
  uint32_t queue_depth = 256;
  uint64_t throttle_bw_mbps = 0;
  uint64_t throttle_latency_us = 0;
};

// True when this build can hold pages in real device memory. Without it the
// GPU tier is an aligned host mapping that behaves like device memory from the
// engine's point of view, which is what the mock validation runs on.
bool CudaAvailable();

std::unique_ptr<Tier> MakeMemoryTier(const MemoryTierOptions& opt, Status* st);

}  // namespace kvflow
