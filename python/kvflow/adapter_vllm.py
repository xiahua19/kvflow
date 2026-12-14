"""vLLM adapter.

vLLM hands the worker one KV tensor per layer, and the two shapes in the wild
are both block-addressed, so both map straight onto a kvflow page:

  ``(2, num_blocks, block_size, num_kv_heads, head_size)``
      FlashAttention style: a whole K plane followed by a whole V plane. The
      adapter publishes two pointers per layer (``kv_split = 1``), the second
      one ``num_blocks * block_bytes`` past the first.

  ``(num_blocks, 2, block_size, num_kv_heads, head_size)``
      K and V interleaved per block, so one pointer per layer and a block is
      already a kvflow page (``kv_split = 0``).

vLLM 0.33+ replaced those shapes with one ``(num_blocks, num_kv_heads,
block_size, 2 * head_size)`` view per layer (the ``LBHNC`` layout's 4D
per-layer view). K and V share the last dimension and a block is one
contiguous run of bytes, so it is the ``block-compact`` case here: one
pointer per layer, ``kv_split = 0``. The adapter checks the strides rather
than assuming them, because vLLM can pad or permute physical layouts.

A layer may also arrive as a ``(k_tensor, v_tensor)`` pair; that is the same
as the first case with the planes in separate tensors.

The block table is vLLM's own: ``slot = physical_block * block_size +
offset``, which is exactly the slot mapping the engine expects, so no
translation of ids is needed.

Device pointers (``device=1``) require a build with ``-DKVFLOW_WITH_CUDA``;
the engine refuses them otherwise instead of memcpy-ing into a GPU address.
"""

from __future__ import annotations

from typing import List, Sequence

from .adapter_base import (BaseAdapter, tensor_itemsize, tensor_ptr, tensor_shape,
                           tensor_strides)
from .engine import Engine, Layout, PagedView


class VllmAdapter(BaseAdapter):
    def __init__(self, engine: Engine, kv_caches: Sequence, num_blocks: int, block_size: int,
                 num_kv_heads: int, head_size: int, dtype_bytes: int = 2, device: int = 0,
                 layout: str = "auto"):
        if not kv_caches:
            raise ValueError("kv_caches is empty")
        self.kv_caches = list(kv_caches)
        self.num_blocks = num_blocks
        self.plane_layout = layout if layout != "auto" else self._detect()
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size

        first = self.kv_caches[0]
        pair = isinstance(first, (tuple, list))
        sample = first[0] if pair else first
        itemsize = tensor_itemsize(sample, dtype_bytes)
        dtype_bytes = itemsize

        ptrs: List[int] = []
        num_layers = len(self.kv_caches)
        if self.plane_layout == "split-planes":
            for t in self.kv_caches:
                if isinstance(t, (tuple, list)):
                    ptrs.append(tensor_ptr(t[0]))
                    ptrs.append(tensor_ptr(t[1]))
                else:
                    base = tensor_ptr(t)
                    plane_bytes = num_blocks * block_size * num_kv_heads * head_size * itemsize
                    ptrs.append(base)
                    ptrs.append(base + plane_bytes)
            kv_split = True
        else:
            for t in self.kv_caches:
                if self.plane_layout == "block-compact":
                    self._check_block_compact(t, num_blocks, block_size, num_kv_heads, head_size)
                ptrs.append(tensor_ptr(t))
            kv_split = False

        geom = Layout(num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_size,
                      block_tokens=block_size, dtype_bytes=dtype_bytes,
                      kv_split=1 if kv_split else 0, device=device)
        view = PagedView(ptrs, num_layers, block_size, geom.block_bytes, kv_split, device)
        super().__init__(engine, geom, view)

    def _detect(self) -> str:
        first = self.kv_caches[0]
        if isinstance(first, (tuple, list)):
            return "split-planes"
        shape = tensor_shape(first)
        if len(shape) == 4 and shape[0] == self.num_blocks:
            # vLLM 0.33+ LBHNC: (blocks, heads, block_size, 2 * head_size).
            return "block-compact"
        if len(shape) < 5:
            raise ValueError("unexpected kv cache shape %r" % (shape,))
        if shape[0] == 2 and shape[1] == self.num_blocks:
            return "split-planes"
        if shape[0] == self.num_blocks and shape[1] == 2:
            return "fused"
        raise ValueError(
            "cannot tell whether %r is (2, num_blocks, ...) or (num_blocks, 2, ...); "
            "pass layout='split-planes', 'fused' or 'block-compact'" % (shape,))

    @staticmethod
    def _check_block_compact(t, num_blocks: int, block_size: int,
                             num_kv_heads: int, head_size: int) -> None:
        """A block must be one contiguous run of bytes at block * block_bytes."""
        shape = tensor_shape(t)
        want = (num_blocks, num_kv_heads, block_size, 2 * head_size)
        if shape != want:
            raise ValueError("block-compact layer has shape %r, expected %r" % (shape, want))
        strides = tensor_strides(t)
        expect = (shape[1] * shape[2] * shape[3], shape[2] * shape[3], shape[3], 1)
        if strides and tuple(strides) != expect:
            raise ValueError(
                "block-compact layer has strides %r, expected contiguous %r; "
                "kvflow needs one memcpy per block, so padded or permuted "
                "physical layouts are not supported" % (strides, expect))

    def describe(self) -> dict:
        d = super().describe()
        d["backend"] = "vllm"
        d["plane_layout"] = self.plane_layout
        d["num_blocks"] = self.num_blocks
        return d


def block_ids_from_table(block_table_row: Sequence[int], n_tokens: int, block_size: int) -> List[int]:
    """The physical blocks a request's first ``n_tokens`` occupy."""
    need = (n_tokens + block_size - 1) // block_size
    return [int(b) for b in block_table_row[:need]]
