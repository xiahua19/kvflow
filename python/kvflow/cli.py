"""``python3 -m kvflow.cli`` — the mock workload through the Python adapter.

Same shape as the C++ demo in ``tools/demo.cpp``, but every call goes through
the ctypes layer and one of the backend adapters, so it also exercises the
part of the stack a vLLM or SGLang process would use.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time

from .adapter_sglang import SglangAdapter
from .adapter_vllm import VllmAdapter
from .engine import Config, Engine
from .mock_engine import MockKvCache, run_workload


def _default_web_root() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))), "web")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m kvflow.cli")
    p.add_argument("--lib", help="path to libkvflow.so (default: build/ or $KVFLOW_LIB)")
    p.add_argument("--layout", default="vllm-split",
                   choices=["vllm-split", "vllm-fused", "sglang"])
    p.add_argument("--requests", type=int, default=200)
    p.add_argument("--system-prompts", type=int, default=6)
    p.add_argument("--system-tokens", type=int, default=64)
    p.add_argument("--max-suffix", type=int, default=96)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--block-tokens", type=int, default=16)
    p.add_argument("--dtype-bytes", type=int, default=2)
    p.add_argument("--blocks", type=int, default=256)
    p.add_argument("--host-bytes", type=int, default=64 << 20)
    p.add_argument("--ssd-bytes", type=int, default=256 << 20)
    p.add_argument("--ssd-dir", default="/tmp/kvflow-py-demo")
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--port", type=int, default=8080, help="0 = free port, -1 = no dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--serve-seconds", type=int, default=0, help="0 = until Ctrl-C")
    p.add_argument("--web-root", default=None)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    cfg = Config(
        namespace="demo-model",
        chunk_tokens=args.block_tokens,
        host_bytes=args.host_bytes,
        ssd_bytes=args.ssd_bytes,
        ssd_dir=args.ssd_dir,
        simulate=args.simulate,
        o_direct=False,
        web_root=args.web_root or _default_web_root(),
    )
    engine = Engine(cfg, lib=args.lib)
    cache = MockKvCache(num_layers=args.layers, num_blocks=args.blocks,
                        block_tokens=args.block_tokens, num_kv_heads=args.heads,
                        head_dim=args.dim, dtype_bytes=args.dtype_bytes, layout=args.layout)

    if args.layout == "sglang":
        adapter = SglangAdapter(engine, cache.k_buffers, cache.v_buffers,
                                pool_size=args.blocks * args.block_tokens,
                                page_size=args.block_tokens, num_kv_heads=args.heads,
                                head_dim=args.dim, dtype_bytes=args.dtype_bytes)
    else:
        adapter = VllmAdapter(engine, cache.kv_caches, num_blocks=args.blocks,
                              block_size=args.block_tokens, num_kv_heads=args.heads,
                              head_size=args.dim, dtype_bytes=args.dtype_bytes)

    desc = adapter.describe()
    print("kvflow python demo")
    print("  backend     %s (%s)" % (desc["backend"], desc["plane_layout"]))
    print("  layout      %d layers x %d heads x %d dim, %d tokens/block, %s KV"
          % (desc["num_layers"], desc["num_kv_heads"], desc["head_dim"], desc["block_tokens"],
             "split" if desc["kv_split"] else "fused"))
    print("  page        %d bytes" % engine.page_bytes)

    stats = run_workload(engine, adapter, cache, requests=args.requests,
                         system_prompts=args.system_prompts, system_tokens=args.system_tokens,
                         max_suffix_tokens=args.max_suffix)
    m = engine.metrics()
    counters = m.get("counters", {})
    probed = counters.get("lookup_pages_probed", 0)
    hits = counters.get("lookup_pages_hit", 0)
    print("workload")
    print("  requests        %d" % stats.requests)
    print("  pages restored  %d (verified %d, mismatched %d)"
          % (stats.restored_pages, stats.verified_pages, stats.mismatched_pages))
    print("  pages computed  %d" % stats.computed_pages)
    print("  store/load      %s / %s pages" % (counters.get("store_pages", 0),
                                              counters.get("load_pages", 0)))
    print("  promotions      %s" % counters.get("promotions", 0))
    print("  evictions       %s" % counters.get("evictions", 0))
    print("  io              %s reads / %s writes" % (counters.get("io_read_ops", 0),
                                                     counters.get("io_write_ops", 0)))
    print("  hit rate        %.1f%% of probed pages"
          % (0.0 if probed == 0 else 100.0 * hits / probed))
    print("  byte-exact      %s" % ("yes" if stats.mismatched_pages == 0 else "NO"))
    if stats.mismatched_pages:
        print("restored pages did not match what was stored", file=sys.stderr)
        return 1

    if args.port < 0:
        return 0
    port = engine.start_http(args.host, args.port)
    print("dashboard  http://%s:%d/" % (args.host, port))
    print("api        /api/metrics /api/trace /api/tree /api/snapshot")
    sys.stdout.flush()

    stop = {"now": False}

    def on_signal(_sig, _frame):
        stop["now"] = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    deadline = time.time() + args.serve_seconds if args.serve_seconds > 0 else None
    while not stop["now"]:
        time.sleep(0.1)
        if deadline is not None and time.time() >= deadline:
            break
    engine.stop_http()
    engine.close()
    print("stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
