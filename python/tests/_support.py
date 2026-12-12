"""Shared helpers for the kvflow Python tests.

The tests only need ``python3`` and ``build/libkvflow.so``; nothing here imports
torch or numpy, because the whole point of the adapter layer is that it does
not need them.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_DIR = os.path.join(REPO, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from kvflow import Config, Engine, Layout  # noqa: E402
from kvflow.engine import KvflowError  # noqa: E402
from kvflow.mock_engine import MockKvCache, tokens_for  # noqa: E402

CHUNK = 16


def small_layout(**overrides) -> Layout:
    fields = dict(num_layers=2, num_kv_heads=2, head_dim=8, block_tokens=CHUNK,
                  dtype_bytes=2, kv_split=0, device=0)
    fields.update(overrides)
    return Layout(**fields)


def make_config(**overrides) -> Config:
    fields = dict(namespace="kvflow-tests", chunk_tokens=CHUNK, host_bytes=8 << 20,
                  ssd_bytes=0, o_direct=False, hugepage=False, pin_memory=False,
                  web_root=os.path.join(REPO, "web"))
    fields.update(overrides)
    return Config(**fields)


class TempDirCase(unittest.TestCase):
    """Gives every test its own SSD directory and removes it afterwards."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="kvflow-test-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def engine(self, layout: Layout = None, **config_overrides) -> Engine:
        cfg = make_config(**config_overrides)
        eng = Engine(cfg)
        self.addCleanup(eng.close)
        if layout is not None:
            eng.set_layout(layout)
        return eng


def page_pattern(key_hex: str, nbytes: int) -> bytes:
    """Deterministic page content, so a round trip can be checked byte for byte."""
    seed = key_hex.encode()
    return bytes((seed[i % len(seed)] * 31 + i * 7) & 0xFF for i in range(nbytes))


def chain_tokens(seed: int, pages: int, tail: int = 0):
    return tokens_for(seed, pages * CHUNK + tail)


def http_get(port: int, path: str, timeout: float = 5.0):
    """Returns (status, body). A 404 is a value here, not an exception."""
    url = "http://127.0.0.1:%d%s" % (port, path)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def http_json(port: int, path: str):
    status, body = http_get(port, path)
    if status != 200:
        raise AssertionError("%s -> %d: %r" % (path, status, body[:200]))
    return json.loads(body.decode())


class FakeBuffer:
    """A tensor-shaped buffer with a torch-like surface."""

    def __init__(self, shape, itemsize: int = 2):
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

    def nbytes(self) -> int:
        return len(self._buf)

    def fill(self, value: int) -> None:
        ctypes.memset(self._buf, value, len(self._buf))

    def write(self, offset: int, data: bytes) -> None:
        ctypes.memmove(ctypes.addressof(self._buf) + offset, data, len(data))

    def read(self, offset: int, nbytes: int) -> bytes:
        return ctypes.string_at(ctypes.addressof(self._buf) + offset, nbytes)


__all__ = [
    "CHUNK",
    "REPO",
    "Config",
    "Engine",
    "FakeBuffer",
    "KvflowError",
    "Layout",
    "MockKvCache",
    "TempDirCase",
    "chain_tokens",
    "http_get",
    "http_json",
    "make_config",
    "page_pattern",
    "small_layout",
    "tokens_for",
]
