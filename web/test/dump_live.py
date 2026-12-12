"""Dump the real engine's dashboard payloads for the browser-free check.

Runs a mock workload against a live engine, starts the engine's own HTTP
server and writes every document the dashboard fetches into a directory, so
``test_live.mjs`` can push real payloads through the page's normalisers.

    python3 web/test/dump_live.py /tmp/kvflow-live
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "python"))
sys.path.insert(0, os.path.join(REPO, "python", "tests"))

from _support import CHUNK, Engine, MockKvCache, http_get, make_config, small_layout  # noqa: E402
from kvflow import VllmAdapter  # noqa: E402
from kvflow.mock_engine import run_workload  # noqa: E402

DOCS = {
    "health": "/api/health",
    "metrics": "/api/metrics",
    "trace": "/api/trace?since=0&limit=500",
    "tree": "/api/tree?max_nodes=512",
    "snapshot": "/api/snapshot",
}


def main(argv):
    out_dir = argv[1] if len(argv) > 1 else "/tmp/kvflow-live"
    os.makedirs(out_dir, exist_ok=True)

    layout = small_layout(kv_split=1)
    engine = Engine(make_config(host_bytes=256 * 1024, ssd_bytes=1 << 20,
                                ssd_dir=os.path.join(out_dir, "ssd")))
    cache = MockKvCache(num_layers=2, num_blocks=256, block_tokens=CHUNK, num_kv_heads=2,
                        head_dim=8, dtype_bytes=2, layout="vllm-split")
    adapter = VllmAdapter(engine, cache.kv_caches, num_blocks=256, block_size=CHUNK,
                          num_kv_heads=2, head_size=8, dtype_bytes=2)
    run_workload(engine, adapter, cache, requests=120, system_prompts=6, system_tokens=64,
                 max_suffix_tokens=96)

    port = engine.start_http("127.0.0.1", 0)
    try:
        for name, path in DOCS.items():
            status, body = http_get(port, path)
            if status != 200:
                raise SystemExit("%s -> %d" % (path, status))
            with open(os.path.join(out_dir, name + ".json"), "wb") as fh:
                fh.write(body)
        status, body = http_get(port, "/")
        with open(os.path.join(out_dir, "index.html"), "wb") as fh:
            fh.write(body)
    finally:
        engine.stop_http()
        engine.close()

    print("dumped %d documents and index.html (%d bytes, status %d) to %s"
          % (len(DOCS), len(body), status, out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
