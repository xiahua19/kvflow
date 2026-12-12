"""A mock paged KV cache and a synthetic serving workload.

This is the stand-in for a GPU and for vLLM/SGLang: it allocates the same
tensor shapes a real backend allocates, hands out physical blocks the way a
paged allocator does, and writes page content that is a pure function of the
page key, so a restored page can be checked byte for byte against what
prefill would have produced.

Nothing here is part of the library; it exists so the adapter path can be
exercised end to end on a machine with no GPU.
"""

from __future__ import annotations

import ctypes
import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .engine import Engine, token_count


class FakeTensor:
    """A buffer with a torch-like surface: ``shape``, ``data_ptr``, ``element_size``."""

    def __init__(self, shape: Sequence[int], itemsize: int = 2):
        self.shape = tuple(int(d) for d in shape)
        self.itemsize = itemsize
        n = itemsize
        for d in self.shape:
            n *= d
        self._buf = (ctypes.c_uint8 * n)()

    def data_ptr(self) -> int:
        return ctypes.addressof(self._buf)

    def element_size(self) -> int:
        return self.itemsize

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def nbytes(self) -> int:
        return len(self._buf)

    def zero(self) -> None:
        ctypes.memset(self._buf, 0, len(self._buf))


def _pattern(key_hex: str, layer: int, kv: int, nbytes: int) -> bytes:
    seed = ("%s|%d|%d" % (key_hex, layer, kv)).encode()
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out += hashlib.blake2b(seed + ctr.to_bytes(4, "little"), digest_size=64).digest()
        ctr += 1
    return bytes(out[:nbytes])


class MockKvCache:
    """A block-addressed KV cache in host memory, in one of three layouts.

    ``vllm-split``  one tensor per layer, ``(2, num_blocks, block_tokens, heads, dim)``
    ``vllm-fused``  one tensor per layer, ``(num_blocks, 2, block_tokens, heads, dim)``
    ``sglang``      separate K and V tensors per layer, ``(pool, heads, dim)``
    """

    def __init__(self, num_layers: int = 2, num_blocks: int = 64, block_tokens: int = 16,
                 num_kv_heads: int = 2, head_dim: int = 8, dtype_bytes: int = 2,
                 layout: str = "vllm-split", seed: int = 1234):
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_tokens = block_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype_bytes = dtype_bytes
        self.layout = layout
        self.plane_bytes = num_kv_heads * block_tokens * head_dim * dtype_bytes

        if layout == "vllm-split":
            self.kv_caches = [FakeTensor((2, num_blocks, block_tokens, num_kv_heads, head_dim),
                                         dtype_bytes) for _ in range(num_layers)]
            self.k_buffers = self.v_buffers = None
        elif layout == "vllm-fused":
            self.kv_caches = [FakeTensor((num_blocks, 2, block_tokens, num_kv_heads, head_dim),
                                         dtype_bytes) for _ in range(num_layers)]
            self.k_buffers = self.v_buffers = None
        elif layout == "sglang":
            pool = num_blocks * block_tokens
            self.kv_caches = None
            self.k_buffers = [FakeTensor((pool, num_kv_heads, head_dim), dtype_bytes)
                              for _ in range(num_layers)]
            self.v_buffers = [FakeTensor((pool, num_kv_heads, head_dim), dtype_bytes)
                              for _ in range(num_layers)]
        else:
            raise ValueError("unknown layout %r" % layout)

        self._free = list(range(num_blocks))
        random.Random(seed).shuffle(self._free)

    # -- allocation -------------------------------------------------------
    def allocate(self, n_pages: int) -> List[int]:
        if n_pages > len(self._free):
            raise RuntimeError("mock cache is out of blocks (%d left, %d asked)"
                               % (len(self._free), n_pages))
        return [self._free.pop() for _ in range(n_pages)]

    def release(self, block_ids: Sequence[int]) -> None:
        self._free.extend(int(b) for b in block_ids)

    # -- page content -----------------------------------------------------
    def region(self, layer: int, kv: int, block: int) -> int:
        """Address of one (layer, K/V) block, computed from the mock's own layout."""
        if self.layout == "vllm-split":
            base = self.kv_caches[layer].data_ptr()
            return base + kv * self.num_blocks * self.plane_bytes + block * self.plane_bytes
        if self.layout == "vllm-fused":
            base = self.kv_caches[layer].data_ptr()
            return base + block * 2 * self.plane_bytes + kv * self.plane_bytes
        buf = self.k_buffers[layer] if kv == 0 else self.v_buffers[layer]
        return buf.data_ptr() + block * self.plane_bytes

    def fill_page(self, block: int, key_hex: str) -> None:
        for layer in range(self.num_layers):
            for kv in (0, 1):
                data = _pattern(key_hex, layer, kv, self.plane_bytes)
                ctypes.memmove(self.region(layer, kv, block), data, self.plane_bytes)

    def poison(self, block: int) -> None:
        for layer in range(self.num_layers):
            for kv in (0, 1):
                ctypes.memset(self.region(layer, kv, block), 0xA5, self.plane_bytes)

    def read_page(self, block: int) -> bytes:
        out = bytearray()
        for layer in range(self.num_layers):
            for kv in (0, 1):
                out += ctypes.string_at(self.region(layer, kv, block), self.plane_bytes)
        return bytes(out)

    def verify_page(self, block: int, key_hex: str) -> bool:
        for layer in range(self.num_layers):
            for kv in (0, 1):
                want = _pattern(key_hex, layer, kv, self.plane_bytes)
                got = ctypes.string_at(self.region(layer, kv, block), self.plane_bytes)
                if got != want:
                    return False
        return True

    def zero(self) -> None:
        for t in (self.kv_caches or []) + (self.k_buffers or []) + (self.v_buffers or []):
            t.zero()


def tokens_for(seed: int, n: int) -> List[int]:
    x = (seed * 2654435761 + 17) & 0xFFFFFFFF
    out = []
    for _ in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(x >> 8)
    return out


@dataclass
class WorkloadStats:
    requests: int = 0
    restored_pages: int = 0
    verified_pages: int = 0
    mismatched_pages: int = 0
    computed_pages: int = 0
    pages_probed: int = 0
    pages_hit: int = 0

    @property
    def hit_rate(self) -> float:
        return 0.0 if self.pages_probed == 0 else 100.0 * self.pages_hit / self.pages_probed

    def as_dict(self) -> Dict[str, float]:
        return {
            "requests": self.requests,
            "restored_pages": self.restored_pages,
            "verified_pages": self.verified_pages,
            "mismatched_pages": self.mismatched_pages,
            "computed_pages": self.computed_pages,
            "hit_rate": self.hit_rate,
        }


def run_workload(engine: Engine, adapter, cache: MockKvCache, requests: int = 50,
                 system_prompts: int = 6, system_tokens: int = 64, max_suffix_tokens: int = 96,
                 seed: int = 7) -> WorkloadStats:
    """Runs a serving-shaped trace: shared system prompts, per-request suffixes.

    For every request it looks the prefix up, restores whatever is cached into
    freshly allocated blocks, prefills the rest, publishes the new pages and
    then checks every restored page byte for byte.
    """
    stats = WorkloadStats(requests=requests)
    systems = [tokens_for(1000 + i, system_tokens) for i in range(system_prompts)]
    bt = cache.block_tokens

    for r in range(requests):
        sys_tokens = systems[r % len(systems)]
        suffix = 1 + (r * 37) % max_suffix_tokens
        tokens = sys_tokens + tokens_for(5000 + r, suffix)
        pages = len(tokens) // bt
        if pages == 0:
            continue

        keys = engine.derive_keys(tokens)
        hit = adapter.lookup(tokens)
        stats.pages_probed += pages
        stats.pages_hit += hit.matched_pages

        # A backend allocates blocks for the whole prompt, tail included; the
        # engine only ever reads or writes the complete pages.
        blocks = cache.allocate(-(-len(tokens) // bt))
        try:
            if hit.matched_pages > 0:
                for p in range(hit.matched_pages):
                    cache.poison(blocks[p])
                adapter.restore(tokens, blocks)
                for p in range(hit.matched_pages):
                    if cache.verify_page(blocks[p], keys[p]):
                        stats.verified_pages += 1
                    else:
                        stats.mismatched_pages += 1
                stats.restored_pages += hit.matched_pages

            for p in range(hit.matched_pages, pages):
                cache.fill_page(blocks[p], keys[p])
                stats.computed_pages += 1

            adapter.publish(tokens, blocks, hit.matched_pages)
        finally:
            cache.release(blocks)

    engine.flush()
    return stats
