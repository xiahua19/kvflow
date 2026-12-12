// SSD tier: slotted segment files.
//
// The tier owns a directory of fixed-size segment files. A page occupies one
// record: a 4096-byte header block followed by the page bytes, both aligned to
// the device block size so every transfer can use O_DIRECT. The header carries
// the page key, its parent key and a CRC32C of the payload, which is what lets
// a restarted process rebuild its directory by scanning the headers instead of
// trusting a side index that could disagree with the bytes on disk.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kvflow/common.h"
#include "kvflow/hash.h"
#include "kvflow/io_engine.h"
#include "kvflow/tier.h"

namespace kvflow {

inline constexpr uint32_t kSsdHeaderBytes = 4096;

// Completion status used when a record fails validation. Distinct from errno
// so the engine can tell corruption apart from a device error.
inline constexpr int kSsdChecksumError = 1001;

struct SsdTierOptions {
  std::string dir;
  uint32_t page_bytes = 0;   // payload bytes per record
  uint32_t slots = 0;        // records the tier can hold
  uint32_t slots_per_segment = 256;
  bool o_direct = true;
  bool preallocate = false;
  IoEngine* io = nullptr;    // borrowed; the engine owns it
  uint32_t bounce_buffers = 32;
};

struct SsdRecord {
  Key128 key;
  Key128 parent;
  uint64_t tick = 0;
  uint64_t loc = kInvalidLoc;
  uint64_t payload_bytes = 0;
};

class SsdTier : public Tier {
 public:
  // Reads every live record header, oldest slot first. Used once at startup.
  virtual Status Scan(std::vector<SsdRecord>* out) = 0;
  virtual bool o_direct() const = 0;
  virtual uint32_t segments() const = 0;
};

// True when this build can drive GPUDirect Storage.
bool GdsAvailable();

std::unique_ptr<SsdTier> MakeSsdTier(const SsdTierOptions& opt, Status* st);

}  // namespace kvflow
