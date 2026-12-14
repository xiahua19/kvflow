"""Prefix-KV benchmark on CPU vLLM, with a hard memory budget.

Runs one vLLM engine per invocation, so modes never stack in memory. For every
mode the same deterministic prompt stream is used: a shared 512-token prefix
(four 128-token pages) plus a per-request suffix, one generated token. That
isolates prefill: a full prefill, a vLLM local prefix-cache hit, and a kvflow
restore differ only in how the shared prefix's KV arrives.

Modes:
  none          - no connector, no vLLM prefix cache: full prefill each time
  local         - vLLM's own prefix cache
  kvflow-host   - kvflow host tier only (256 MiB), vLLM prefix cache off
  kvflow-tiered - kvflow 32 MiB host + 256 MiB SSD on /mnt/data (real disk)
  local-reset   - vLLM local prefix cache, cleared halfway through
  kvflow-local  - both caches; local prefix cache cleared halfway through

The last two show what an external tier adds when vLLM's own (smaller, faster)
prefix cache has been evicted: kvflow should keep serving the prefix.

Each run records wall time per request, kvflow counter deltas and latency
histograms, the loopback lookup cost, and the peak RSS of the whole process
tree plus the lowest MemAvailable observed. The sampler aborts the run if the
host drops below KVFLOW_BENCH_MIN_AVAILABLE_GIB (default 8 GiB).

Usage:
  PYTHONPATH=python python3 bench/bench_vllm_cpu.py --mode kvflow-host --out x.json
  python3 bench/bench_vllm_cpu.py --report *.json
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import threading
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "python"))

# Set before vllm is imported. 2 GiB of CPU KV cache is plenty for opt-125m
# and keeps one engine at roughly 3-4 GiB RSS instead of the default ~17 GiB.
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

MODEL = os.environ.get("KVFLOW_BENCH_MODEL", "facebook/opt-125m")
PREFIX_TOKENS = int(os.environ.get("KVFLOW_BENCH_PREFIX", "512"))
REQUESTS = int(os.environ.get("KVFLOW_BENCH_REQUESTS", "20"))
SSD_DIR = os.environ.get("KVFLOW_BENCH_SSD_DIR",
                         os.path.join(REPO, "build", "bench-ssd"))
PORT_FILE = os.environ.get("KVFLOW_BENCH_PORT_FILE", "/tmp/kvflow-bench.port")
MIN_AVAILABLE = float(os.environ.get("KVFLOW_BENCH_MIN_AVAILABLE_GIB", "8")) * (1 << 30)

MODES = ("none", "local", "kvflow-host", "kvflow-tiered", "local-reset", "kvflow-local")
RESET_MODES = ("local-reset", "kvflow-local")


def _mem_available() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


class MemorySampler:
    """Peak RSS of this process tree and the lowest MemAvailable seen."""

    def __init__(self):
        try:
            import psutil
        except ImportError:
            self._proc = None
        else:
            self._proc = psutil.Process()
        self.peak_rss = 0
        self.min_available = _mem_available()
        self.exceeded = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _rss(self) -> int:
        if self._proc is None:
            return 0
        import psutil
        total = 0
        try:
            procs = [self._proc] + self._proc.children(recursive=True)
            for p in procs:
                try:
                    total += p.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except psutil.Error:
            pass
        return total

    def _loop(self):
        while not self._stop.wait(0.2):
            self.peak_rss = max(self.peak_rss, self._rss())
            avail = _mem_available()
            self.min_available = min(self.min_available, avail)
            if avail < MIN_AVAILABLE:
                self.exceeded = True

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=2)
        self.peak_rss = max(self.peak_rss, self._rss())


def _config(mode: str):
    if mode not in ("kvflow-host", "kvflow-tiered"):
        return None, None
    extra = {"kvflow_namespace": "kvflow-bench-%s" % mode,
             "kvflow_port_file": PORT_FILE,
             "kvflow_hugepage": False}
    if mode == "kvflow-host":
        extra.update(kvflow_host_bytes=256 << 20, kvflow_ssd_bytes=0)
        return extra, None
    # A small host tier forces one of the four shared pages onto SSD, so the
    # run also exercises promotion and write-behind.
    extra.update(kvflow_host_bytes=32 << 20, kvflow_ssd_bytes=256 << 20,
                 kvflow_ssd_dir=SSD_DIR)
    return extra, SSD_DIR


def _kvflow_json(path: str):
    with open(PORT_FILE) as f:
        port = int(f.read().strip())
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=5) as r:
        return json.load(r)


def _lookup_latencies(tokens: list[int], n: int = 100):
    with open(PORT_FILE) as f:
        port = int(f.read().strip())
    import base64
    import struct
    ids = [int(t) & 0xFFFFFFFF for t in tokens]
    url = "http://127.0.0.1:%d/api/lookup?tokens_b64=%s" % (
        port, base64.urlsafe_b64encode(
            struct.pack(">%dI" % len(ids), *ids)).decode("ascii"))
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        with urllib.request.urlopen(url, timeout=5) as r:
            json.load(r)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def run(mode: str) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    extra, ssd_dir = _config(mode)
    if mode == "kvflow-local":
        extra = {"kvflow_namespace": "kvflow-bench-kvflow-local",
                 "kvflow_port_file": PORT_FILE,
                 "kvflow_hugepage": False,
                 "kvflow_host_bytes": 256 << 20,
                 "kvflow_ssd_bytes": 0}
    if ssd_dir:
        shutil.rmtree(ssd_dir, ignore_errors=True)
    kwargs = {}
    if extra is not None:
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="KvflowConnector", kv_role="kv_both",
            kv_connector_module_path="kvflow.vllm_connector",
            kv_connector_extra_config=extra)
    llm = LLM(model=MODEL, dtype="float32", max_model_len=2048,
              gpu_memory_utilization=0.3, enforce_eager=True,
              enable_prefix_caching=(mode in ("local", "local-reset", "kvflow-local")),
              **kwargs)
    tokenizer = llm.get_tokenizer()
    prefix = tokenizer.encode("The quick brown fox jumps over the lazy dog. " * 200)
    assert len(prefix) >= PREFIX_TOKENS
    prefix = prefix[:PREFIX_TOKENS]
    prompts = [prefix + tokenizer.encode(" Question %d about caching:" % i)
               for i in range(REQUESTS)]
    params = SamplingParams(temperature=0, max_tokens=1)

    times, counter_deltas, tokens = [], [], []
    prev = None
    reset_at = REQUESTS // 2 if mode in RESET_MODES else None
    for i, ids in enumerate(prompts):
        if i == reset_at:
            assert llm.reset_prefix_cache()
        t0 = time.perf_counter()
        out = llm.generate([{"prompt_token_ids": ids}], params)
        dt = (time.perf_counter() - t0) * 1000
        times.append(dt)
        tokens.append(list(out[0].outputs[0].token_ids))
        if extra is not None:
            cur = _kvflow_json("/api/metrics")["counters"]
            if prev is None:
                counter_deltas.append(cur)
            else:
                counter_deltas.append({k: cur[k] - prev[k] for k in cur})
            prev = cur
    result = {
        "mode": mode, "prefix_tokens": PREFIX_TOKENS, "requests": REQUESTS,
        "times_ms": times, "tokens": tokens,
        "deltas": counter_deltas, "reset_at": reset_at,
    }
    if extra is not None:
        m = _kvflow_json("/api/metrics")
        result["kvflow"] = {"counters": m["counters"],
                            "latency_us": m["latency_us"],
                            "memory": m["memory"],
                            "tiers": [{k: t[k] for k in ("kind", "enabled", "pages", "hits",
                                                         "misses", "evictions", "promote_in")}
                                      for t in m["tiers"]]}
        ll = _lookup_latencies(prompts[0])
        result["lookup_http_ms"] = {
            "p50": statistics.median(ll), "p90": sorted(ll)[int(len(ll) * 0.9)],
            "mean": statistics.mean(ll)}
    return result


def _p(seq, q):
    s = sorted(seq)
    return s[min(len(s) - 1, int(len(s) * q))]


def report(paths: list[str]) -> None:
    runs = []
    for p in paths:
        with open(p) as f:
            runs.append(json.load(f))
    groups: dict[str, list[dict]] = {}
    for r in runs:
        groups.setdefault(r["mode"], []).append(r)
    order = [m for m in MODES if m in groups]
    order += sorted(m for m in groups if m not in MODES)

    def warm(rs):
        return [t for r in rs for t in r["times_ms"][1:]]

    base_warm = statistics.median(warm(groups["none"])) if "none" in groups else None
    print("\nPrefix-KV benchmark: opt-125m / CPU / %d-token shared prefix / "
          "%d requests / 1 generated token (%d runs)" % (
              runs[0]["prefix_tokens"], runs[0]["requests"], len(runs)))
    print("%-15s %10s %10s %10s %9s %9s %6s" % (
        "mode", "cold ms", "warm p50", "warm p90", "vs none", "peak RSS", "runs"))
    for m in order:
        rs = groups[m]
        w = warm(rs)
        p50, p90 = statistics.median(w), _p(w, 0.9)
        speed = ("%.2fx" % (base_warm / p50)) if base_warm else "-"
        print("%-15s %10.1f %10.1f %10.1f %9s %8.2fG %6d" % (
            m, statistics.median(r["times_ms"][0] for r in rs), p50, p90, speed,
            max(r.get("mem", {}).get("peak_rss_gib", 0) for r in rs), len(rs)))

    resets = [r for m, rs in groups.items() if rs[0].get("reset_at") for r in rs]
    if resets:
        print("\nOne request right after clearing vLLM's local prefix cache "
              "(request %d):" % resets[0]["reset_at"])
        print("%-15s %14s %16s %14s" % ("mode", "at reset ms", "steady after p50",
                                        "vs no-cache"))
        for m in order:
            rs = [r for r in groups[m] if r.get("reset_at")]
            if not rs:
                continue
            k = rs[0]["reset_at"]
            at = statistics.median(r["times_ms"][k] for r in rs)
            steady = statistics.median(
                [t for r in rs for t in r["times_ms"][k + 1:]])
            ratio = ("%.2fx" % (at / base_warm)) if base_warm else "-"
            print("%-15s %14.1f %16.1f %14s" % (m, at, steady, ratio))

    print("\nkvflow data plane (C++ histograms, µs) and per-request counter deltas:")
    for m in order:
        rs = [r for r in groups[m] if "kvflow" in r]
        if not rs:
            continue
        lat = lambda name, q: statistics.median(  # noqa: E731
            r["kvflow"]["latency_us"][name][q] for r in rs)
        http = statistics.median(r["lookup_http_ms"]["p50"] for r in rs)
        print("  %-15s lookup p50=%-6s load p50=%-6s p90=%-6s store p50=%-6s p90=%-6s "
              "http-lookup p50=%.2fms" % (
                  m, lat("lookup", "p50"), lat("load", "p50"), lat("load", "p90"),
                  lat("store", "p50"), lat("store", "p90"), http))
        d = [x for r in rs for x in r["deltas"][1:]]
        mean = lambda k: statistics.mean(x[k] for x in d)  # noqa: E731
        print("     warm deltas/req: load_pages=%.1f store_pages=%.1f matched_tokens=%.0f "
              "load_bytes=%.1fMiB store_bytes=%.1fMiB promotions=%.1f evictions=%.1f "
              "rejected_no_room=%.1f" % (
                  mean("load_pages"), mean("store_pages"), mean("matched_tokens"),
                  mean("load_bytes") / (1 << 20), mean("store_bytes") / (1 << 20),
                  mean("promotions"), mean("evictions"), mean("rejected_no_room")))
        print("     tiers:", ", ".join("%s=%s%s" % (
            t["kind"], t["pages"], " (off)" if not t["enabled"] else "")
            for t in rs[-1]["kvflow"]["tiers"]))
    print("\nMemory guard: min MemAvailable across runs = %.2f GiB" % (
        min(r.get("mem", {}).get("min_available_gib", 0) for r in runs)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--out")
    p.add_argument("--report", nargs="+")
    p.add_argument("--prefix", type=int)
    p.add_argument("--requests", type=int)
    args = p.parse_args()
    if args.report:
        report(args.report)
        return
    if args.prefix:
        global PREFIX_TOKENS
        PREFIX_TOKENS = args.prefix
    if args.requests:
        global REQUESTS
        REQUESTS = args.requests
    with MemorySampler() as mem:
        result = run(args.mode)
    result["mem"] = {"peak_rss_gib": mem.peak_rss / (1 << 30),
                     "min_available_gib": mem.min_available / (1 << 30)}
    if mem.exceeded:
        raise RuntimeError("MemAvailable dropped below %.1f GiB; aborting" %
                           (MIN_AVAILABLE / (1 << 30)))
    print("%s: cold %.1f ms, warm p50 %.1f ms, peak RSS %.2f GiB, "
          "min MemAvailable %.2f GiB" % (
              args.mode, result["times_ms"][0],
              statistics.median(result["times_ms"][1:]),
              result["mem"]["peak_rss_gib"], result["mem"]["min_available_gib"]),
          flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
