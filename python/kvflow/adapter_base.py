"""Shared adapter logic.

An adapter's whole job is to describe the serving backend's KV tensors to the
engine (base pointers, block geometry, whether K and V share a plane) and to
turn a block table into a per-token slot mapping. Everything below that line
is the same for every backend, so it lives here.
"""

from __future__ import annotations

from typing import List, Sequence

from .engine import Engine, Layout, LookupResult, PagedView, token_count


def tensor_ptr(t) -> int:
    """Base address of a tensor, without importing torch or numpy."""
    if hasattr(t, "data_ptr"):
        return int(t.data_ptr())
    if hasattr(t, "ctypes"):
        return int(t.ctypes.data)
    raise TypeError("cannot take the address of %r" % type(t))


def tensor_shape(t) -> tuple:
    return tuple(int(d) for d in t.shape)


def tensor_strides(t) -> tuple:
    """Strides in elements, or an empty tuple for a backend without strides."""
    stride = getattr(t, "stride", None)
    if callable(stride):
        return tuple(int(d) for d in stride())
    return tuple(int(d) for d in getattr(t, "strides", ()))


def tensor_itemsize(t, default: int) -> int:
    for attr in ("element_size", "itemsize"):
        fn = getattr(t, attr, None)
        if fn is None:
            continue
        return int(fn() if callable(fn) else fn)
    return default



class BaseAdapter:
    def __init__(self, engine: Engine, layout: Layout, view: PagedView):
        self.engine = engine
        self.layout = layout
        self.view = view
        engine.ensure_layout(layout)

    @property
    def block_tokens(self) -> int:
        return self.layout.block_tokens

    def describe(self) -> dict:
        return {
            "num_layers": self.layout.num_layers,
            "num_kv_heads": self.layout.num_kv_heads,
            "head_dim": self.layout.head_dim,
            "block_tokens": self.layout.block_tokens,
            "dtype_bytes": self.layout.dtype_bytes,
            "kv_split": self.layout.kv_split,
            "device": self.layout.device,
            "block_bytes": self.layout.block_bytes,
            "page_bytes": self.layout.page_bytes,
            "pointers": len(self.view.ptrs),
        }

    def slot_mapping(self, block_ids: Sequence[int], n_tokens: int) -> List[int]:
        """Slot of every token, given the physical blocks the scheduler chose.

        A page must land in one block with contiguous offsets, which is what
        a paged allocator hands out; the engine re-checks it.
        """
        bt = self.block_tokens
        need = (n_tokens + bt - 1) // bt
        if len(block_ids) < need:
            raise ValueError("block table has %d blocks, prompt needs %d"
                             % (len(block_ids), need))
        return [int(block_ids[i // bt]) * bt + (i % bt) for i in range(n_tokens)]

    # -- the three calls a serving loop makes ------------------------------
    def lookup(self, tokens) -> LookupResult:
        """Longest cached prefix; ``matched_tokens`` is what prefill can skip."""
        return self.engine.lookup(tokens)

    def restore(self, tokens, block_ids: Sequence[int], skip_pages: int = 0) -> None:
        """Copies matched pages ``[skip_pages, ...)`` into ``block_ids``.

        ``skip_pages`` is the number of leading pages the serving engine
        already has locally (its own prefix-cache hit); those blocks are never
        written, so shared blocks are not mutated behind a copy-on-write.
        """
        self.engine.load_paged(self.view, tokens,
                               self.slot_mapping(block_ids, token_count(tokens)), skip_pages)

    def submit_restore(self, tokens, block_ids: Sequence[int], skip_pages: int = 0) -> int:
        """Same as ``restore`` but returns a handle to wait on later."""
        return self.engine.submit_load_paged(self.view, tokens,
                                             self.slot_mapping(block_ids, token_count(tokens)),
                                             skip_pages)

    def publish(self, tokens, block_ids: Sequence[int], skip_pages: int = 0) -> None:
        """Offers pages ``[skip_pages, total)`` to the cache after prefill."""
        self.engine.store_paged(self.view, tokens,
                                self.slot_mapping(block_ids, token_count(tokens)), skip_pages)
