// KV geometry.
//
// A page is the unit kvflow stores: one block of `block_tokens` tokens for
// every layer. Its bytes are exactly the bytes the engine keeps for that block,
// laid out layer after layer, so publishing and restoring a page is a plain
// memcpy per layer with no transpose, no dtype conversion and no per-head
// strided kernel. That is the main reason the Python adapter can stay thin:
// it hands over tensor base pointers and a slot mapping, and the C++ side does
// the rest.
#pragma once

#include <cstddef>
#include <cstdint>

#include "kvflow/common.h"

namespace kvflow {

struct KvLayout {
  uint32_t num_layers = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t block_tokens = 0;  // tokens per engine block == tokens per page
  uint32_t dtype_bytes = 2;   // 2 = fp16/bf16, 1 = fp8
  uint32_t kv_split = 0;      // 0 = fused block, 1 = separate K and V blocks
  uint32_t device = 0;        // 0 = host pointers, 1 = device pointers

  // Bytes of one block of one layer. With kv_split this counts one of K or V.
  uint64_t block_bytes() const {
    return static_cast<uint64_t>(num_kv_heads) * block_tokens * head_dim * dtype_bytes *
           (kv_split ? 1 : 2);
  }
  uint64_t page_bytes() const {
    return static_cast<uint64_t>(num_layers) * block_bytes() * (kv_split ? 2 : 1);
  }
  Status Validate() const;
};

// The engine's KV tensors, described the way a paged attention backend holds
// them: one base pointer per layer (or per layer and per K/V when split), and
// blocks addressed as `block * block_bytes` inside each tensor.
struct PagedView {
  const void* const* ptrs = nullptr;
  uint32_t num_layers = 0;
  uint32_t block_tokens = 0;
  uint64_t block_bytes = 0;
  uint32_t kv_split = 0;
  uint32_t device = 0;

  Status Validate() const;
  Status ValidateAgainst(const KvLayout& layout) const;

  uint32_t ptr_count() const { return kv_split ? num_layers * 2 : num_layers; }

  // Byte offset of a block inside the view, as an absolute pointer.
  const void* BlockPtr(uint32_t layer, uint32_t kv, uint64_t block) const {
    const uint8_t* base = static_cast<const uint8_t*>(ptrs[kv_split ? layer * 2 + kv : layer]);
    return base + block * block_bytes;
  }
  void* BlockPtrMut(uint32_t layer, uint32_t kv, uint64_t block) const {
    return const_cast<void*>(BlockPtr(layer, kv, block));
  }
};

// Byte offset of (layer, kv) inside a canonical page buffer.
inline uint64_t PageOffset(const KvLayout& l, uint32_t layer, uint32_t kv) {
  return static_cast<uint64_t>(layer) * l.block_bytes() * (l.kv_split ? 2 : 1) +
         (l.kv_split ? static_cast<uint64_t>(kv) * l.block_bytes() : 0);
}

// Derives the block id of every page from a per-token slot mapping, and checks
// that each page maps onto exactly one block with contiguous offsets.
Status PageBlocksFromSlots(const PagedView& view, const int64_t* slot_mapping,
                           size_t n_tokens, uint32_t page_tokens, size_t n_pages,
                           uint64_t* blocks_out);

}  // namespace kvflow
