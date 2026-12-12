// Page keys.
//
// A key identifies one page of KV: a fixed run of tokens together with
// everything before it. Keys chain, so key[i] = H(namespace, key[i-1],
// tokens[i]). Two requests that share a prefix therefore derive identical keys
// for the shared pages and diverge exactly where their tokens diverge, which
// is what makes a prefix match safe to reuse in a causal model.
//
// The hash is 128-bit and non-cryptographic: it is built from two independent
// 64-bit mixing functions (Murmur3 finalizer and SplitMix64 finalizer) fed by
// a forward-only sponge. That is far beyond collision relevance for a cache
// (n pages give ~n^2 / 2^129 expected collisions), and it hashes at several
// GB/s, which matters because every lookup hashes every page of the prompt.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace kvflow {

// Murmur3 finalizer and SplitMix64 finalizer. Two unrelated mixers give the
// 128-bit key two lanes that both depend on every input byte.
inline uint64_t MixA(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

inline uint64_t MixB(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

inline uint64_t Rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

struct Key128 {
  uint64_t lo = 0;
  uint64_t hi = 0;

  constexpr bool operator==(const Key128& o) const { return lo == o.lo && hi == o.hi; }
  constexpr bool operator!=(const Key128& o) const { return !(*this == o); }
  constexpr bool operator<(const Key128& o) const {
    return hi != o.hi ? hi < o.hi : lo < o.lo;
  }
  bool IsZero() const { return lo == 0 && hi == 0; }
};

inline constexpr Key128 kZeroKey{};

struct NamespaceHash {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

NamespaceHash HashNamespace(std::string_view ns);

// Derives the key of one page. `parent` is the key of the previous page, or
// kZeroKey for the first page of a prompt.
Key128 DeriveKey(const NamespaceHash& ns, const Key128& parent, const uint32_t* tokens,
                 size_t n);

std::string KeyToHex(const Key128& k);              // 32 lowercase hex chars
Key128 KeyFromHex(std::string_view hex);            // 32 hex chars, else zero
std::string KeyShort(const Key128& k);              // first 16 hex chars

}  // namespace kvflow
