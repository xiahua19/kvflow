"""The thin Python layer over libkvflow.

Everything here is marshalling: token ids become ``uint32`` arrays, tensor
base pointers become a ``kvc_paged_view_t``, a slot mapping becomes an
``int64`` array, and a status code becomes an exception. Prefix matching,
tiering, eviction, IO scheduling and observability all happen in C++.
"""

from __future__ import annotations

import array as _array
import ctypes
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import _ffi
from ._ffi import (KVC_ERR_INVALID, KVC_ERR_LAYOUT, KVC_ERR_MISS, KVC_ERR_STATE, KVC_OK,
                   KvcConfig, KvcLayout, KvcLookupResult, KvcPagedView, STATUS_NAMES)

U32 = ctypes.c_uint32
I64 = ctypes.c_int64

# `array` fills a C buffer in one pass; `(c_uint32 * n)(*seq)` unpacks the
# sequence into n ctypes arguments, which costs about ten times as much for a
# few hundred tokens. The codes are only used when they have the width the ABI
# expects, so an exotic platform falls back to the slow path.
_U32_CODE = "I" if _array.array("I").itemsize == 4 else None
_I64_CODE = "q" if _array.array("q").itemsize == 8 else None


class KvflowError(RuntimeError):
    """A status code from the C ABI, with the engine's message."""

    def __init__(self, code: int, message: str):
        super().__init__("%s: %s" % (STATUS_NAMES.get(code, str(code)), message))
        self.code = code
        self.message = message

    @property
    def is_miss(self) -> bool:
        return self.code == KVC_ERR_MISS


@dataclass
class Config:
    namespace: str = "kvflow"
    chunk_tokens: int = 16
    gpu_bytes: int = 0
    host_bytes: int = 0
    ssd_bytes: int = 0
    remote_bytes: int = 0
    ssd_dir: Optional[str] = None
    eviction_policy: str = "lru"  # or "lfu"
    write_behind: bool = True
    promote_on_hit: bool = True
    async_load: bool = True
    trace_capacity: int = 4096
    trace_sample_every: int = 1
    io_workers: int = 0
    queue_depth: int = 256
    o_direct: bool = True
    hugepage: bool = True
    pin_memory: bool = False
    use_gds: bool = False
    use_rdma: bool = False
    simulate: bool = False
    sim_gpu_bw_mbps: int = 24000
    sim_host_bw_mbps: int = 12000
    sim_ssd_bw_mbps: int = 3200
    sim_remote_bw_mbps: int = 1000
    sim_latency_us: int = 0
    web_root: Optional[str] = None

    def to_c(self) -> KvcConfig:
        c = KvcConfig()
        _ffi.load().kvc_config_defaults(ctypes.byref(c))
        c.namespace_ = self.namespace.encode()
        c.chunk_tokens = self.chunk_tokens
        c.gpu_bytes = self.gpu_bytes
        c.host_bytes = self.host_bytes
        c.ssd_bytes = self.ssd_bytes
        c.remote_bytes = self.remote_bytes
        c.ssd_dir = self.ssd_dir.encode() if self.ssd_dir else None
        c.eviction_policy = 1 if self.eviction_policy == "lfu" else 0
        c.write_behind = int(self.write_behind)
        c.promote_on_hit = int(self.promote_on_hit)
        c.async_load = int(self.async_load)
        c.trace_capacity = self.trace_capacity
        c.trace_sample_every = self.trace_sample_every
        c.io_workers = self.io_workers
        c.queue_depth = self.queue_depth
        c.o_direct = int(self.o_direct)
        c.hugepage = int(self.hugepage)
        c.pin_memory = int(self.pin_memory)
        c.use_gds = int(self.use_gds)
        c.use_rdma = int(self.use_rdma)
        c.simulate = int(self.simulate)
        c.sim_gpu_bw_mbps = self.sim_gpu_bw_mbps
        c.sim_host_bw_mbps = self.sim_host_bw_mbps
        c.sim_ssd_bw_mbps = self.sim_ssd_bw_mbps
        c.sim_remote_bw_mbps = self.sim_remote_bw_mbps
        c.sim_latency_us = self.sim_latency_us
        c.web_root = self.web_root.encode() if self.web_root else None
        return c


@dataclass
class Layout:
    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_tokens: int
    dtype_bytes: int = 2
    kv_split: int = 0
    device: int = 0

    @property
    def block_bytes(self) -> int:
        return (self.num_kv_heads * self.block_tokens * self.head_dim * self.dtype_bytes
                * (1 if self.kv_split else 2))

    @property
    def page_bytes(self) -> int:
        return self.num_layers * self.block_bytes * (2 if self.kv_split else 1)

    def to_c(self) -> KvcLayout:
        c = KvcLayout()
        c.num_layers = self.num_layers
        c.num_kv_heads = self.num_kv_heads
        c.head_dim = self.head_dim
        c.block_tokens = self.block_tokens
        c.dtype_bytes = self.dtype_bytes
        c.kv_split = self.kv_split
        c.device = self.device
        return c


class PagedView:
    """The engine's KV tensors, described the way a paged backend holds them.

    ``ptrs`` holds one base pointer per layer, or per layer and per K/V when
    the cache keeps K and V in separate planes. A block lives at
    ``ptr + block * block_bytes``.
    """

    def __init__(self, ptrs: Sequence[int], num_layers: int, block_tokens: int,
                 block_bytes: int, kv_split: bool = False, device: int = 0):
        want = num_layers * 2 if kv_split else num_layers
        if len(ptrs) != want:
            raise ValueError("view needs %d pointers for %d layers (kv_split=%s), got %d"
                             % (want, num_layers, bool(kv_split), len(ptrs)))
        self.ptrs = [int(p) for p in ptrs]
        self.num_layers = num_layers
        self.block_tokens = block_tokens
        self.block_bytes = block_bytes
        self.kv_split = 1 if kv_split else 0
        self.device = device
        self._arr = (ctypes.c_void_p * want)(*self.ptrs)
        self._c = KvcPagedView()
        self._c.ptrs = ctypes.cast(self._arr, ctypes.POINTER(ctypes.c_void_p))
        self._c.num_layers = num_layers
        self._c.block_tokens = block_tokens
        self._c.block_bytes = block_bytes
        self._c.kv_split = self.kv_split
        self._c.device = device

    def block_ptr(self, layer: int, kv: int, block: int) -> int:
        idx = layer * 2 + kv if self.kv_split else layer
        return self.ptrs[idx] + block * self.block_bytes

    def c_view(self) -> KvcPagedView:
        return self._c


@dataclass
class LookupResult:
    matched_pages: int
    matched_tokens: int
    total_pages: int
    has_tail: bool
    tier_mask: int

    @property
    def hit(self) -> bool:
        return self.matched_pages > 0

    def tiers(self) -> List[str]:
        names = ["gpu", "host", "ssd", "remote"]
        return [n for i, n in enumerate(names) if self.tier_mask & (1 << i)]


def _u32(tokens) -> tuple:
    if isinstance(tokens, ctypes.Array) and tokens._type_ is U32:
        return tokens, len(tokens)
    if isinstance(tokens, (bytes, bytearray)):
        n = len(tokens) // 4
        return (U32 * n).from_buffer_copy(bytes(tokens)), n
    if isinstance(tokens, memoryview):
        return _u32(bytes(tokens))
    if _U32_CODE is not None:
        buf = _array.array(_U32_CODE, tokens)
        if len(buf) > 0:
            # from_buffer keeps the exporter alive, so the array cannot be freed
            # while the C call is reading it.
            return (U32 * len(buf)).from_buffer(buf), len(buf)
        return (U32 * 0)(), 0
    seq = list(tokens)
    return (U32 * len(seq))(*seq), len(seq)


def _i64(values) -> tuple:
    if isinstance(values, ctypes.Array) and values._type_ is I64:
        return values, len(values)
    if isinstance(values, (bytes, bytearray)):
        n = len(values) // 8
        return (I64 * n).from_buffer_copy(bytes(values)), n
    if isinstance(values, memoryview):
        return _i64(bytes(values))
    if _I64_CODE is not None:
        buf = _array.array(_I64_CODE, values)
        if len(buf) > 0:
            return (I64 * len(buf)).from_buffer(buf), len(buf)
        return (I64 * 0)(), 0
    seq = list(values)
    return (I64 * len(seq))(*seq), len(seq)


class Engine:
    """A kvflow engine. Not thread-safe to destroy while calls are in flight."""

    def __init__(self, config: Optional[Config] = None, lib: Optional[str] = None):
        self._lib = _ffi.load(lib)
        self.config = config or Config()
        self._handle = self._lib.kvc_create(ctypes.byref(self.config.to_c()))
        if not self._handle:
            raise KvflowError(KVC_ERR_INVALID, self._error())
        self._layout: Optional[Layout] = None

    # -- lifetime ---------------------------------------------------------
    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.kvc_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        self.close()

    def _error(self) -> str:
        msg = self._lib.kvc_last_error()
        return msg.decode() if msg else "unknown error"

    def _check(self, code: int) -> None:
        if code != KVC_OK:
            raise KvflowError(code, self._error())

    def _alive(self) -> None:
        if not self._handle:
            raise KvflowError(KVC_ERR_STATE, "engine is closed")

    # -- geometry ---------------------------------------------------------
    def set_layout(self, layout: Layout) -> None:
        self._alive()
        self._check(self._lib.kvc_set_layout(self._handle, ctypes.byref(layout.to_c())))
        self._layout = layout

    def ensure_layout(self, layout: Layout) -> None:
        """Sets the geometry once; afterwards it must agree with the engine."""
        if self._layout is None:
            self.set_layout(layout)
        elif self._layout != layout:
            raise KvflowError(KVC_ERR_LAYOUT,
                              "engine already has a different layout: %r" % (self._layout,))

    @property
    def layout(self) -> Optional[Layout]:
        return self._layout

    @property
    def page_bytes(self) -> int:
        self._alive()
        return int(self._lib.kvc_page_bytes(self._handle))

    # -- prefix matching --------------------------------------------------
    def lookup(self, tokens) -> LookupResult:
        self._alive()
        arr, n = _u32(tokens)
        out = KvcLookupResult()
        self._check(self._lib.kvc_lookup(self._handle, arr, n, ctypes.byref(out)))
        return LookupResult(out.matched_pages, out.matched_tokens, out.total_pages,
                            bool(out.has_tail), out.tier_mask)

    def lookup_keys(self, tokens) -> List[str]:
        """Hex keys of the matched pages, root first."""
        self._alive()
        arr, n = _u32(tokens)
        pages = n // max(1, self.config.chunk_tokens)
        buf = ctypes.create_string_buffer(32 * pages + 1)
        self._check(self._lib.kvc_lookup_keys(self._handle, arr, n, buf, len(buf)))
        return _split_hex(buf.value.decode())

    def derive_keys(self, tokens) -> List[str]:
        """Hex keys of every complete page, whether or not it is cached."""
        self._alive()
        arr, n = _u32(tokens)
        pages = n // max(1, self.config.chunk_tokens)
        buf = ctypes.create_string_buffer(32 * pages + 1)
        self._check(self._lib.kvc_derive_keys(self._handle, arr, n, buf, len(buf)))
        return _split_hex(buf.value.decode())

    # -- restore / publish ------------------------------------------------
    def load_paged(self, view: PagedView, tokens, slot_mapping, skip_pages: int = 0) -> None:
        """Restore pages ``[skip_pages, matched_pages)`` into the paged tensors.

        The key chain is still derived from token 0, and ``slot_mapping`` still
        covers the whole prompt; only the tail is written back.
        """
        self._alive()
        tarr, n = _u32(tokens)
        sarr, _ = _i64(slot_mapping)
        if skip_pages:
            self._check(self._lib.kvc_load_paged_ex(self._handle, ctypes.byref(view.c_view()),
                                                    tarr, n, sarr, skip_pages))
        else:
            self._check(self._lib.kvc_load_paged(self._handle, ctypes.byref(view.c_view()),
                                                 tarr, n, sarr))

    def submit_load_paged(self, view: PagedView, tokens, slot_mapping,
                          skip_pages: int = 0) -> int:
        self._alive()
        tarr, n = _u32(tokens)
        sarr, _ = _i64(slot_mapping)
        if skip_pages:
            fn, args = self._lib.kvc_submit_load_paged_ex, (tarr, n, sarr, skip_pages)
        else:
            fn, args = self._lib.kvc_submit_load_paged, (tarr, n, sarr)
        handle = int(fn(self._handle, ctypes.byref(view.c_view()), *args))
        if handle < 0:
            raise KvflowError(KVC_ERR_INVALID, self._error())
        return handle

    def wait(self, handle: int) -> None:
        self._alive()
        self._check(self._lib.kvc_wait(self._handle, handle))

    def store_paged(self, view: PagedView, tokens, slot_mapping, skip_pages: int = 0) -> None:
        self._alive()
        tarr, n = _u32(tokens)
        sarr, _ = _i64(slot_mapping)
        self._check(self._lib.kvc_store_paged(self._handle, ctypes.byref(view.c_view()),
                                              tarr, n, sarr, skip_pages))

    def put_page(self, tokens, page_index: int, data: bytes) -> None:
        self._alive()
        tarr, n = _u32(tokens)
        buf = ctypes.create_string_buffer(bytes(data), len(data))
        self._check(self._lib.kvc_put_page(self._handle, tarr, n, page_index,
                                           ctypes.cast(buf, ctypes.c_void_p), len(buf)))

    def get_page(self, tokens, page_index: int) -> bytes:
        self._alive()
        tarr, n = _u32(tokens)
        size = self.page_bytes
        buf = ctypes.create_string_buffer(size)
        self._check(self._lib.kvc_get_page(self._handle, tarr, n, page_index,
                                           ctypes.cast(buf, ctypes.c_void_p), size))
        return buf.raw

    def flush(self) -> None:
        self._alive()
        self._check(self._lib.kvc_flush(self._handle))

    # -- observability ----------------------------------------------------
    def _json(self, fn, *args) -> Dict[str, Any]:
        self._alive()
        need = fn(self._handle, None, 0, *args)
        buf = ctypes.create_string_buffer(need)
        got = fn(self._handle, buf, need, *args)
        if got != need:
            raise KvflowError(KVC_ERR_INVALID, "json document changed size while reading it")
        return json.loads(buf.value.decode())

    def metrics(self) -> Dict[str, Any]:
        return self._json(self._lib.kvc_metrics_json)

    def trace(self, since: int = 0, limit: int = 1000) -> Dict[str, Any]:
        return self._json(self._lib.kvc_trace_json, since, limit)

    def tree(self, max_nodes: int = 512) -> Dict[str, Any]:
        return self._json(self._lib.kvc_tree_json, max_nodes)

    def snapshot(self) -> Dict[str, Any]:
        return self._json(self._lib.kvc_snapshot_json)

    # -- dashboard --------------------------------------------------------
    def start_http(self, host: str = "127.0.0.1", port: int = 0) -> int:
        self._alive()
        self._check(self._lib.kvc_start_http(self._handle, host.encode(), port))
        return self.http_port

    def stop_http(self) -> None:
        self._alive()
        self._check(self._lib.kvc_stop_http(self._handle))

    @property
    def http_port(self) -> int:
        if not self._handle:
            return 0
        return int(self._lib.kvc_http_port(self._handle))


def _split_hex(blob: str) -> List[str]:
    return [blob[i:i + 32] for i in range(0, len(blob), 32)]


def token_count(tokens) -> int:
    """Number of token ids in whatever the caller passed to the engine."""
    if isinstance(tokens, ctypes.Array):
        return len(tokens)
    if isinstance(tokens, (bytes, bytearray, memoryview)):
        return len(tokens) // 4
    return len(tokens)
