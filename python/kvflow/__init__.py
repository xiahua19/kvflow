"""kvflow: prompt-KV reuse with GPU -> CPU -> SSD tiering.

The Python side is a thin ctypes adapter: it forwards token ids, tensor base
pointers and a slot mapping into C++ and returns what C++ says. See
``engine.py`` for the wrapper, ``adapter_vllm.py`` / ``adapter_sglang.py`` for
the two serving backends, and ``mock_engine.py`` for a GPU-free stand-in.
"""

from . import keys
from .adapter_base import BaseAdapter
from .adapter_sglang import SglangAdapter
from .adapter_vllm import VllmAdapter
from .engine import (Config, Engine, KvflowError, Layout, LookupResult, PagedView, token_count)

__all__ = [
    "BaseAdapter",
    "Config",
    "Engine",
    "KvflowError",
    "Layout",
    "LookupResult",
    "PagedView",
    "SglangAdapter",
    "VllmAdapter",
    "keys",
    "token_count",
]
