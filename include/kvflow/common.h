// Shared vocabulary: status, time, alignment, CRC32C.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace kvflow {

inline constexpr size_t kCacheLine = 64;

#define KVFLOW_LIKELY(x) (__builtin_expect(!!(x), 1))
#define KVFLOW_UNLIKELY(x) (__builtin_expect(!!(x), 0))

enum class StatusCode : int {
  Ok = 0,
  Invalid = -1,
  NoMem = -2,
  Io = -3,
  Miss = -4,
  Layout = -5,
  State = -6,
  Checksum = -7,
  Unsupported = -8,
};

struct Status {
  StatusCode code = StatusCode::Ok;
  std::string msg;

  bool ok() const { return code == StatusCode::Ok; }
  static Status OK() { return {}; }
  static Status Error(StatusCode c, std::string m) { return Status{c, std::move(m)}; }
  static Status Invalid(std::string m) { return Error(StatusCode::Invalid, std::move(m)); }
  static Status NoMem(std::string m) { return Error(StatusCode::NoMem, std::move(m)); }
  static Status Io(std::string m) { return Error(StatusCode::Io, std::move(m)); }
  static Status Layout(std::string m) { return Error(StatusCode::Layout, std::move(m)); }
  static Status State(std::string m) { return Error(StatusCode::State, std::move(m)); }
  static Status Checksum(std::string m) { return Error(StatusCode::Checksum, std::move(m)); }
  static Status Unsupported(std::string m) {
    return Error(StatusCode::Unsupported, std::move(m));
  }
};

inline int StatusToInt(const Status& s) { return static_cast<int>(s.code); }

// Monotonic nanoseconds; the base is process start.
inline uint64_t NowNs() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

inline uint64_t NowUnixMs() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

// A coarse monotonic tick used for recency ordering. Nanosecond resolution is
// more than enough and keeps the ordering exact.
using Tick = uint64_t;
inline Tick NowTick() { return NowNs(); }

void* AlignedAlloc(size_t alignment, size_t bytes);
void AlignedFree(void* p);

// CRC32C (Castagnoli). Uses the SSE4.2 instruction when the build targets it,
// otherwise a table fallback. Same polynomial either way, so on-disk records
// stay portable between builds.
uint32_t Crc32c(const void* data, size_t n, uint32_t seed = 0);

std::string ToHex(const void* data, size_t n);
std::string Hex64(uint64_t v);

// Thread-local error slot used by the C ABI.
void SetLastError(std::string msg);
const char* LastError();

}  // namespace kvflow
