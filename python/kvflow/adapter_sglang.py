"""SGLang adapter.

SGLang's ``TokenToKVPool`` keeps K and V in separate flat buffers per layer,
``(pool_size, num_kv_heads, head_dim)``, indexed by token slot. With a page
size above one the allocator hands out page-aligned contiguous ranges, so a
page is ``page_size`` consecutive slots and ``slot = page_index * page_size +
offset`` — the same slot mapping the engine expects.

That makes the mapping trivial: two pointers per layer, ``kv_split = 1``, and
the page size is the engine's ``block_tokens``.

As with vLLM, device pointers (``device=1``) require a CUDA build.
"""

from __future__ import annotations

from typing import List, Sequence

from .adapter_base import BaseAdapter, tensor_itemsize, tensor_ptr
from .engine import Engine, Layout, PagedView


class SglangAdapter(BaseAdapter):
    def __init__(self, engine: Engine, k_buffers: Sequence, v_buffers: Sequence, pool_size: int,
                 page_size: int, num_kv_heads: int, head_dim: int, dtype_bytes: int = 2,
                 device: int = 0):
        if len(k_buffers) != len(v_buffers) or not k_buffers:
            raise ValueError("k_buffers and v_buffers must have the same non-zero length")
        self.k_buffers = list(k_buffers)
        self.v_buffers = list(v_buffers)
        self.pool_size = pool_size
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim

        dtype_bytes = tensor_itemsize(self.k_buffers[0], dtype_bytes)
        ptrs: List[int] = []
        for k, v in zip(self.k_buffers, self.v_buffers):
            ptrs.append(tensor_ptr(k))
            ptrs.append(tensor_ptr(v))

        num_layers = len(self.k_buffers)
        geom = Layout(num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
                      block_tokens=page_size, dtype_bytes=dtype_bytes, kv_split=1, device=device)
        view = PagedView(ptrs, num_layers, page_size, geom.block_bytes, True, device)
        super().__init__(engine, geom, view)

    def describe(self) -> dict:
        d = super().describe()
        d["backend"] = "sglang"
        d["plane_layout"] = "separate-kv"
        d["pool_size"] = self.pool_size
        return d
