"""ctypes binding for libkvflow.

The binding is deliberately dumb: it declares the C ABI structs and function
prototypes and nothing else. Everything that is not a pointer copy lives in
C++ (``engine.py`` is the thin layer on top), which is what keeps the Python
side free of a build toolchain, of Python headers and of a particular torch
build.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import POINTER, Structure, c_char, c_char_p, c_int, c_int64, c_size_t
from ctypes import c_uint32, c_uint64, c_void_p

KVC_OK = 0
KVC_ERR_INVALID = -1
KVC_ERR_NOMEM = -2
KVC_ERR_IO = -3
KVC_ERR_MISS = -4
KVC_ERR_LAYOUT = -5
KVC_ERR_STATE = -6
KVC_ERR_CHECKSUM = -7
KVC_ERR_UNSUPPORTED = -8

STATUS_NAMES = {
    KVC_OK: "ok",
    KVC_ERR_INVALID: "invalid",
    KVC_ERR_NOMEM: "no-memory",
    KVC_ERR_IO: "io",
    KVC_ERR_MISS: "miss",
    KVC_ERR_LAYOUT: "layout",
    KVC_ERR_STATE: "state",
    KVC_ERR_CHECKSUM: "checksum",
    KVC_ERR_UNSUPPORTED: "unsupported",
}


class KvcConfig(Structure):
    _fields_ = [
        ("namespace_", c_char_p),
        ("chunk_tokens", c_uint32),
        ("gpu_bytes", c_uint64),
        ("host_bytes", c_uint64),
        ("ssd_bytes", c_uint64),
        ("remote_bytes", c_uint64),
        ("ssd_dir", c_char_p),
        ("eviction_policy", c_uint32),
        ("write_behind", c_uint32),
        ("promote_on_hit", c_uint32),
        ("async_load", c_uint32),
        ("trace_capacity", c_uint32),
        ("trace_sample_every", c_uint32),
        ("io_workers", c_uint32),
        ("queue_depth", c_uint32),
        ("o_direct", c_uint32),
        ("hugepage", c_uint32),
        ("pin_memory", c_uint32),
        ("use_gds", c_uint32),
        ("use_rdma", c_uint32),
        ("simulate", c_uint32),
        ("sim_gpu_bw_mbps", c_uint64),
        ("sim_host_bw_mbps", c_uint64),
        ("sim_ssd_bw_mbps", c_uint64),
        ("sim_remote_bw_mbps", c_uint64),
        ("sim_latency_us", c_uint64),
        ("web_root", c_char_p),
    ]


class KvcLayout(Structure):
    _fields_ = [
        ("num_layers", c_uint32),
        ("num_kv_heads", c_uint32),
        ("head_dim", c_uint32),
        ("block_tokens", c_uint32),
        ("dtype_bytes", c_uint32),
        ("kv_split", c_uint32),
        ("device", c_uint32),
    ]


class KvcPagedView(Structure):
    _fields_ = [
        ("ptrs", POINTER(c_void_p)),
        ("num_layers", c_uint32),
        ("block_tokens", c_uint32),
        ("block_bytes", c_uint64),
        ("kv_split", c_uint32),
        ("device", c_uint32),
    ]


class KvcLookupResult(Structure):
    _fields_ = [
        ("matched_pages", c_uint32),
        ("matched_tokens", c_uint32),
        ("total_pages", c_uint32),
        ("has_tail", c_uint32),
        ("tier_mask", c_uint32),
    ]


_LIB = None


def _candidates():
    env = os.environ.get("KVFLOW_LIB")
    if env:
        yield env
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))  # <repo>/python/kvflow -> <repo>
    for name in ("libkvflow.so", "libkvflow.dylib", "kvflow.dll"):
        yield os.path.join(root, "build", name)
    yield "libkvflow.so"


def load(path: str | None = None) -> ctypes.CDLL:
    """Loads libkvflow once and declares every prototype."""
    global _LIB
    if _LIB is not None and path is None:
        return _LIB

    tried = []
    lib = None
    for cand in [path] if path else list(_candidates()):
        if cand is None:
            continue
        tried.append(cand)
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            continue
    if lib is None:
        raise OSError(
            "cannot load libkvflow; build it with `make lib` or set KVFLOW_LIB "
            "(tried: %s)" % ", ".join(tried)
        )

    lib.kvc_config_defaults.argtypes = [POINTER(KvcConfig)]
    lib.kvc_config_defaults.restype = None

    lib.kvc_create.argtypes = [POINTER(KvcConfig)]
    lib.kvc_create.restype = c_void_p
    lib.kvc_destroy.argtypes = [c_void_p]
    lib.kvc_destroy.restype = None
    lib.kvc_last_error.argtypes = []
    lib.kvc_last_error.restype = c_char_p

    lib.kvc_set_layout.argtypes = [c_void_p, POINTER(KvcLayout)]
    lib.kvc_set_layout.restype = c_int
    lib.kvc_page_bytes.argtypes = [c_void_p]
    lib.kvc_page_bytes.restype = c_uint64

    lib.kvc_lookup.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, POINTER(KvcLookupResult)]
    lib.kvc_lookup.restype = c_int
    lib.kvc_lookup_keys.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, POINTER(c_char), c_size_t]
    lib.kvc_lookup_keys.restype = c_int
    lib.kvc_derive_keys.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, POINTER(c_char), c_size_t]
    lib.kvc_derive_keys.restype = c_int

    lib.kvc_load_paged.argtypes = [
        c_void_p, POINTER(KvcPagedView), POINTER(c_uint32), c_size_t, POINTER(c_int64)]
    lib.kvc_load_paged.restype = c_int
    lib.kvc_store_paged.argtypes = [
        c_void_p, POINTER(KvcPagedView), POINTER(c_uint32), c_size_t, POINTER(c_int64), c_uint32]
    lib.kvc_store_paged.restype = c_int
    lib.kvc_submit_load_paged.argtypes = [
        c_void_p, POINTER(KvcPagedView), POINTER(c_uint32), c_size_t, POINTER(c_int64)]
    lib.kvc_submit_load_paged.restype = c_int64
    lib.kvc_load_paged_ex.argtypes = [
        c_void_p, POINTER(KvcPagedView), POINTER(c_uint32), c_size_t, POINTER(c_int64), c_uint32]
    lib.kvc_load_paged_ex.restype = c_int
    lib.kvc_submit_load_paged_ex.argtypes = [
        c_void_p, POINTER(KvcPagedView), POINTER(c_uint32), c_size_t, POINTER(c_int64), c_uint32]
    lib.kvc_submit_load_paged_ex.restype = c_int64
    lib.kvc_wait.argtypes = [c_void_p, c_int64]
    lib.kvc_wait.restype = c_int

    lib.kvc_put_page.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, c_uint32, c_void_p, c_size_t]
    lib.kvc_put_page.restype = c_int
    lib.kvc_get_page.argtypes = [c_void_p, POINTER(c_uint32), c_size_t, c_uint32, c_void_p, c_size_t]
    lib.kvc_get_page.restype = c_int
    lib.kvc_flush.argtypes = [c_void_p]
    lib.kvc_flush.restype = c_int

    lib.kvc_metrics_json.argtypes = [c_void_p, POINTER(c_char), c_size_t]
    lib.kvc_metrics_json.restype = c_size_t
    lib.kvc_trace_json.argtypes = [c_void_p, POINTER(c_char), c_size_t, c_uint64, c_uint32]
    lib.kvc_trace_json.restype = c_size_t
    lib.kvc_tree_json.argtypes = [c_void_p, POINTER(c_char), c_size_t, c_uint32]
    lib.kvc_tree_json.restype = c_size_t
    lib.kvc_snapshot_json.argtypes = [c_void_p, POINTER(c_char), c_size_t]
    lib.kvc_snapshot_json.restype = c_size_t

    lib.kvc_start_http.argtypes = [c_void_p, c_char_p, c_int]
    lib.kvc_start_http.restype = c_int
    lib.kvc_stop_http.argtypes = [c_void_p]
    lib.kvc_stop_http.restype = c_int
    lib.kvc_http_port.argtypes = [c_void_p]
    lib.kvc_http_port.restype = c_int

    _LIB = lib
    return lib
