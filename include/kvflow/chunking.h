// Token chunking and key-chain derivation.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kvflow/hash.h"

namespace kvflow {

struct KeyChain {
  std::vector<Key128> keys;   // one per complete page, root first
  size_t complete_pages = 0;  // == keys.size()
  size_t total_pages = 0;     // complete pages + 1 when a partial tail exists
  size_t tail_tokens = 0;     // tokens in the partial tail (0 when none)
  bool has_tail() const { return tail_tokens != 0; }
};

// Splits `tokens` into fixed-size pages and derives the chained key of every
// complete page. A partial tail is reported but never keyed: its KV depends on
// tokens that are not part of a reusable page boundary.
KeyChain DeriveChain(std::span<const uint32_t> tokens, uint32_t page_tokens,
                     const NamespaceHash& ns);

// Number of complete pages in `n_tokens`.
inline size_t CompletePages(size_t n_tokens, uint32_t page_tokens) {
  return page_tokens == 0 ? 0 : n_tokens / page_tokens;
}

}  // namespace kvflow
