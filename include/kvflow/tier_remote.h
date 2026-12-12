// Remote tier: another node's registered memory, reached with one-sided
// reads and writes.
//
// The interface is the one an RDMA transport exposes: a slot is a remote
// address plus a length, and moving bytes never involves the peer's CPU. This
// build implements that contract over a POSIX shared-memory object, so two
// processes on one machine (or one process and a peer that maps the same
// object) exercise exactly the code path a verbs transport would: the engine
// computes an address, asks for a transfer, and gets a completion. Swapping in
// libibverbs means replacing the transfer call, not the engine.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "kvflow/common.h"
#include "kvflow/tier.h"

namespace kvflow {

struct RemoteTierOptions {
  std::string name = "/kvflow-remote";  // shared-memory object name
  uint32_t page_bytes = 0;
  uint32_t slots = 0;
  bool use_rdma = false;
  bool unlink_on_close = true;
  uint32_t workers = 2;
  uint32_t queue_depth = 256;
  uint64_t throttle_bw_mbps = 0;
  uint64_t throttle_latency_us = 0;
};

class RemoteTier : public Tier {
 public:
  virtual const char* mode() const = 0;  // "mock-shm" or "rdma"
  virtual const std::string& region() const = 0;
};

// True when this build links a real RDMA transport.
bool RdmaAvailable();

std::unique_ptr<RemoteTier> MakeRemoteTier(const RemoteTierOptions& opt, Status* st);

}  // namespace kvflow
