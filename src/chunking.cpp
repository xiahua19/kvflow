#include "kvflow/chunking.h"

namespace kvflow {

KeyChain DeriveChain(std::span<const uint32_t> tokens, uint32_t page_tokens,
                     const NamespaceHash& ns) {
  KeyChain chain;
  if (page_tokens == 0) return chain;

  size_t complete = tokens.size() / page_tokens;
  size_t tail = tokens.size() % page_tokens;
  chain.complete_pages = complete;
  chain.total_pages = complete + (tail ? 1 : 0);
  chain.tail_tokens = tail;
  chain.keys.reserve(complete);

  Key128 parent = kZeroKey;
  for (size_t p = 0; p < complete; ++p) {
    const uint32_t* page = tokens.data() + p * page_tokens;
    parent = DeriveKey(ns, parent, page, page_tokens);
    chain.keys.push_back(parent);
  }
  return chain;
}

}  // namespace kvflow
