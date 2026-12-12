#include "kvflow/layout.h"

namespace kvflow {

Status KvLayout::Validate() const {
  if (num_layers == 0 || num_layers > 4096) {
    return Status::Layout("num_layers must be in [1, 4096]");
  }
  if (num_kv_heads == 0 || num_kv_heads > 4096) {
    return Status::Layout("num_kv_heads must be in [1, 4096]");
  }
  if (head_dim == 0 || head_dim > 1024) {
    return Status::Layout("head_dim must be in [1, 1024]");
  }
  if (block_tokens == 0 || block_tokens > 65536) {
    return Status::Layout("block_tokens must be in [1, 65536]");
  }
  if (dtype_bytes != 1 && dtype_bytes != 2 && dtype_bytes != 4) {
    return Status::Layout("dtype_bytes must be 1, 2 or 4");
  }
  if (kv_split > 1 || device > 1) return Status::Layout("kv_split and device must be 0 or 1");
  uint64_t page = page_bytes();
  if (page == 0 || page > (1ull << 40)) return Status::Layout("page_bytes out of range");
  return Status::OK();
}

Status PagedView::Validate() const {
  if (ptrs == nullptr) return Status::Layout("view has no layer pointers");
  if (num_layers == 0 || num_layers > 4096) return Status::Layout("view num_layers out of range");
  if (block_tokens == 0 || block_tokens > 65536) {
    return Status::Layout("view block_tokens out of range");
  }
  if (block_bytes == 0) return Status::Layout("view block_bytes must be positive");
  if (kv_split > 1 || device > 1) return Status::Layout("view kv_split/device must be 0 or 1");
  for (uint32_t i = 0; i < ptr_count(); ++i) {
    if (ptrs[i] == nullptr) return Status::Layout("view has a null layer pointer");
  }
  return Status::OK();
}

Status PagedView::ValidateAgainst(const KvLayout& layout) const {
  Status st = Validate();
  if (!st.ok()) return st;
  if (num_layers != layout.num_layers) {
    return Status::Layout("view num_layers does not match the engine layout");
  }
  if (block_tokens != layout.block_tokens) {
    return Status::Layout("view block_tokens does not match the engine layout");
  }
  if (block_bytes != layout.block_bytes()) {
    return Status::Layout("view block_bytes does not match the engine layout");
  }
  if (kv_split != layout.kv_split) {
    return Status::Layout("view kv_split does not match the engine layout");
  }
  return Status::OK();
}

Status PageBlocksFromSlots(const PagedView& view, const int64_t* slot_mapping, size_t n_tokens,
                           uint32_t page_tokens, size_t n_pages, uint64_t* blocks_out) {
  if (slot_mapping == nullptr) return Status::Layout("slot_mapping is null");
  if (page_tokens == 0 || view.block_tokens != page_tokens) {
    return Status::Layout("slot mapping stride does not match block_tokens");
  }
  if (n_pages * page_tokens > n_tokens) {
    return Status::Layout("slot mapping is shorter than the page range");
  }
  for (size_t p = 0; p < n_pages; ++p) {
    int64_t first = slot_mapping[p * page_tokens];
    if (first < 0) return Status::Layout("negative slot index");
    int64_t block = first / static_cast<int64_t>(view.block_tokens);
    int64_t offset = first % static_cast<int64_t>(view.block_tokens);
    if (offset != 0) {
      return Status::Layout("page does not start at a block boundary");
    }
    for (uint32_t i = 1; i < page_tokens; ++i) {
      int64_t slot = slot_mapping[p * page_tokens + i];
      if (slot != first + static_cast<int64_t>(i)) {
        return Status::Layout("page is not contiguous inside one block");
      }
    }
    blocks_out[p] = static_cast<uint64_t>(block);
  }
  return Status::OK();
}

}  // namespace kvflow
