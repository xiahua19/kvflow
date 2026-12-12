#include "kvflow/hash.h"

#include <cstring>

#include "kvflow/common.h"

namespace kvflow {

NamespaceHash HashNamespace(std::string_view ns) {
  uint64_t a = 0x243f6a8885a308d3ULL;
  uint64_t b = 0x13198a2e03707344ULL;
  size_t i = 0;
  for (; i + 8 <= ns.size(); i += 8) {
    uint64_t w;
    std::memcpy(&w, ns.data() + i, 8);
    a = MixA(a ^ w);
    b = MixB(b + w);
  }
  if (i < ns.size()) {
    uint64_t w = 0;
    std::memcpy(&w, ns.data() + i, ns.size() - i);
    a = MixA(a ^ w);
    b = MixB(b + w);
  }
  a = MixA(a ^ ns.size());
  b = MixB(b ^ a);
  return NamespaceHash{a, b};
}

Key128 DeriveKey(const NamespaceHash& ns, const Key128& parent, const uint32_t* tokens,
                 size_t n) {
  uint64_t a = MixA(ns.lo ^ parent.lo);
  uint64_t b = MixB(ns.hi ^ parent.hi);
  a = MixA(a + parent.hi);
  b = MixB(b ^ parent.lo);

  size_t i = 0;
  for (; i + 2 <= n; i += 2) {
    uint64_t w = static_cast<uint64_t>(tokens[i]) | (static_cast<uint64_t>(tokens[i + 1]) << 32);
    a = MixA(a ^ w);
    b = MixB(b + w + a);
  }
  if (i < n) {
    uint64_t w = tokens[i];
    a = MixA(a ^ w);
    b = MixB(b + w + a);
  }

  uint64_t lo = MixA(a ^ (static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL));
  uint64_t hi = MixB(b ^ Rotl64(lo, 29) ^ (static_cast<uint64_t>(n) << 32));
  return Key128{lo, hi};
}

std::string KeyToHex(const Key128& k) { return Hex64(k.hi) + Hex64(k.lo); }

std::string KeyShort(const Key128& k) { return KeyToHex(k).substr(0, 16); }

Key128 KeyFromHex(std::string_view hex) {
  auto nibble = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  if (hex.size() != 32) return kZeroKey;
  uint64_t hi = 0, lo = 0;
  for (int i = 0; i < 16; ++i) {
    int a = nibble(hex[i]), b = nibble(hex[i + 16]);
    if (a < 0 || b < 0) return kZeroKey;
    hi = (hi << 4) | static_cast<uint64_t>(a);
    lo = (lo << 4) | static_cast<uint64_t>(b);
  }
  return Key128{lo, hi};
}

}  // namespace kvflow
