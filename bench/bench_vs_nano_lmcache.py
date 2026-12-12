"""Head-to-head CPU data-plane benchmark: kvflow vs nano-lmcache.

Both sides run the *same* deterministic prompt stream (a shared system prompt
plus a per-request suffix), with the same chunk/page size, the same payload
size and the same page budget, and both are measured on the CPU only — no GPU,
no CUDA, no NVMe. That keeps the comparison on what each implementation
actually does on the match / publish / restore path.

    make bench
    python3 bench/bench_vs_nano_lmcache.py --requests 2000 --capacity 1024

Four columns, because "kvflow" is three different things depending on who is
calling it:

* ``nano-lmcache`` — its core ``ChunkedPrefixCache`` + ``MemoryKVCache``.
* ``kvflow native`` — the C++ engine called directly, no Python at all.
* ``kvflow paged`` — the ctypes adapter on the path vLLM/SGLang actually use:
  one ``load_paged``/``store_paged`` call per prompt.
* ``kvflow per-page`` — the ctypes adapter on the contiguous-page API
  (``put_page``/``get_page``), one call per page.

What is and is not comparable:

* **match** (a lookup of a whole prompt) is the fairest line: both sides derive
  a key per chunk and probe an index, and neither moves payload bytes.
* **publish** is not symmetric. kvflow copies the page into its tier; the
  nano-lmcache memory tier keeps a reference to the Python object it was given.
  kvflow does strictly more work here.
* **restore** is not symmetric either, for the same reason: kvflow copies the
  page back out, nano-lmcache hands back the object it already holds.

nano-lmcache is an educational implementation and says so; this measures its
core in-memory path, not its tensor, disk or remote tiers.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KVFLOW = os.path.dirname(HERE)
REPO = os.path.dirname(KVFLOW)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(KVFLOW, "python"))

from nano_lmcache.core.prefix_cache import ChunkedPrefixCache  # noqa: E402
from nano_lmcache.storage.memory import MemoryKVCache  # noqa: E402

from kvflow import Config, Engine, Layout, PagedView  # noqa: E402

CHUNK = 16
LAYERS = 4
HEADS = 2
DIM = 8
DTYPE = 2
BLOCK_BYTES = HEADS * CHUNK * DIM * DTYPE * 2   # fused K+V for one layer
PAGE_BYTES = LAYERS * BLOCK_BYTES               # 4096


def prompt(r: int, systems: int, system_pages: int, suffix_pages: int):
    """Token i of system prompt s is 1000 + s*7919 + i; suffix token j of request
    r is 500000 + r*104729 + j. Mirrors bench/bench_dataplane.cpp exactly."""
    s = r % systems
    tokens = [1000 + s * 7919 + i for i in range(system_pages * CHUNK)]
    tokens += [500000 + r * 104729 + j for j in range(suffix_pages * CHUNK)]
    return tokens


def token_checksum(requests: int, systems: int, system_pages: int, suffix_pages: int) -> str:
    h = 1469598103934665603
    for r in range(requests):
        for t in prompt(r, systems, system_pages, suffix_pages):
            for b in t.to_bytes(4, "little"):
                h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def patterns(pages: int):
    return [bytes((p * 17 + i) & 0xFF for i in range(PAGE_BYTES)) for p in range(pages)]


class Result:
    def __init__(self, name: str, requests: int, restore_requests: int):
        self.name = name
        self.requests = requests
        self.restore_requests = restore_requests
        self.fill_s = 0.0
        self.match_s = 0.0
        self.restore_s = 0.0
        self.fill_matched = 0
        self.fill_stored = 0
        self.match_matched = 0
        self.restored_pages = 0
        self.evictions = 0

    def row(self, key):
        if key == "fill us/request":
            return self.fill_s * 1e6 / max(1, self.requests)
        if key == "match us/prompt":
            return self.match_s * 1e6 / max(1, self.requests)
        if key == "match ns/page":
            return (self.match_s * 1e9 / self.match_matched) if self.match_matched else 0.0
        if key == "restore us/prompt":
            return self.restore_s * 1e6 / max(1, self.restore_requests)
        if key == "restore us/page":
            return (self.restore_s * 1e6 / self.restored_pages) if self.restored_pages else 0.0
        if key == "pages matched/prompt":
            return self.match_matched / max(1, self.requests)
        if key == "evictions":
            return float(self.evictions)
        raise KeyError(key)


ROWS = ["fill us/request", "match us/prompt", "match ns/page", "restore us/prompt",
        "restore us/page", "pages matched/prompt", "evictions"]


def engine_for(args) -> Engine:
    pages_per_prompt = args.system_pages + args.suffix_pages
    pages_needed = args.requests * pages_per_prompt
    cfg = Config(namespace="bench", chunk_tokens=CHUNK,
                 host_bytes=(args.capacity or pages_needed) * PAGE_BYTES, ssd_bytes=0,
                 trace_capacity=0, hugepage=False, pin_memory=False, write_behind=False,
                 promote_on_hit=False)
    eng = Engine(cfg)
    eng.set_layout(Layout(num_layers=LAYERS, num_kv_heads=HEADS, head_dim=DIM,
                          block_tokens=CHUNK, dtype_bytes=DTYPE, kv_split=0))
    if eng.page_bytes != PAGE_BYTES:
        raise SystemExit("page size is %d, expected %d" % (eng.page_bytes, PAGE_BYTES))
    return eng


def run_nano(args, pats) -> Result:
    pages_per_prompt = args.system_pages + args.suffix_pages
    storage = MemoryKVCache(max_entries=args.capacity or None)
    cache = ChunkedPrefixCache(chunk_size=CHUNK, namespace="bench", storage=storage)
    res = Result("nano-lmcache", args.requests, min(args.restore_requests, args.requests))

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        hit = cache.lookup(tokens)
        res.fill_matched += hit.matched_chunks
        values = pats[hit.matched_chunks:pages_per_prompt]
        if values:
            cache.store(tokens, values, start_chunk=hit.matched_chunks)
            res.fill_stored += len(values)
    res.fill_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        res.match_matched += cache.lookup(tokens).matched_chunks
    res.match_s = time.perf_counter() - t0

    # "Restore" here is a reference hand-back: the memory tier never copies.
    t0 = time.perf_counter()
    for r in range(res.restore_requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        res.restored_pages += len(cache.lookup(tokens).values)
    res.restore_s = time.perf_counter() - t0

    check = cache.lookup(prompt(0, args.systems, args.system_pages, args.suffix_pages))
    if check.values and check.values[0] != pats[0]:
        raise SystemExit("nano-lmcache returned the wrong payload")
    res.evictions = storage.stats.evictions
    return res


def run_kvflow_per_page(args, pats) -> Result:
    """The contiguous-page API: one ctypes call per page."""
    pages_per_prompt = args.system_pages + args.suffix_pages
    eng = engine_for(args)
    res = Result("kvflow per-page", args.requests, min(args.restore_requests, args.requests))

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        hit = eng.lookup(tokens)
        res.fill_matched += hit.matched_pages
        for p in range(hit.matched_pages, pages_per_prompt):
            eng.put_page(tokens, p, pats[p])
            res.fill_stored += 1
    res.fill_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        res.match_matched += eng.lookup(tokens).matched_pages
    res.match_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for r in range(res.restore_requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        hit = eng.lookup(tokens)
        for p in range(hit.matched_pages):
            eng.get_page(tokens, p)
            res.restored_pages += 1
    res.restore_s = time.perf_counter() - t0

    back = eng.get_page(prompt(0, args.systems, args.system_pages, args.suffix_pages), 0)
    if back != pats[0]:
        raise SystemExit("kvflow returned the wrong payload")
    res.evictions = eng.metrics()["counters"]["evictions"]
    eng.close()
    return res


def run_kvflow_paged(args, pats) -> Result:
    """The path a paged backend uses: one call per prompt, tokens marshalled once."""
    pages_per_prompt = args.system_pages + args.suffix_pages
    n_tokens = pages_per_prompt * CHUNK
    eng = engine_for(args)

    bufs = [(ctypes.c_uint8 * (pages_per_prompt * BLOCK_BYTES))() for _ in range(LAYERS)]
    view = PagedView([ctypes.addressof(b) for b in bufs], LAYERS, CHUNK, BLOCK_BYTES, False)
    slots = [(t // CHUNK) * CHUNK + (t % CHUNK) for t in range(n_tokens)]

    def write_block(p: int, data: bytes) -> None:
        for layer in range(LAYERS):
            ctypes.memmove(ctypes.addressof(bufs[layer]) + p * BLOCK_BYTES,
                           data[layer * BLOCK_BYTES:(layer + 1) * BLOCK_BYTES], BLOCK_BYTES)

    def read_block(p: int) -> bytes:
        out = bytearray()
        for layer in range(LAYERS):
            out += ctypes.string_at(ctypes.addressof(bufs[layer]) + p * BLOCK_BYTES,
                                    BLOCK_BYTES)
        return bytes(out)

    # Stand in for prefill: every block already holds the bytes the model would
    # have produced for the page that lands on it.
    for p in range(pages_per_prompt):
        write_block(p, pats[p])

    res = Result("kvflow paged", args.requests, min(args.restore_requests, args.requests))

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        hit = eng.lookup(tokens)
        res.fill_matched += hit.matched_pages
        if hit.matched_pages:
            eng.load_paged(view, tokens, slots)
        eng.store_paged(view, tokens, slots, skip_pages=hit.matched_pages)
        res.fill_stored += pages_per_prompt - hit.matched_pages
    res.fill_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    for r in range(args.requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        res.match_matched += eng.lookup(tokens).matched_pages
    res.match_s = time.perf_counter() - t0

    # Poison the blocks so a restore has to move real bytes back in.
    for p in range(pages_per_prompt):
        for layer in range(LAYERS):
            ctypes.memset(ctypes.addressof(bufs[layer]) + p * BLOCK_BYTES, 0xA5, BLOCK_BYTES)
    t0 = time.perf_counter()
    for r in range(res.restore_requests):
        tokens = prompt(r, args.systems, args.system_pages, args.suffix_pages)
        hit = eng.lookup(tokens)
        if hit.matched_pages:
            eng.load_paged(view, tokens, slots)
            res.restored_pages += hit.matched_pages
    res.restore_s = time.perf_counter() - t0

    if read_block(0) != pats[0]:
        raise SystemExit("kvflow restored the wrong bytes")
    res.evictions = eng.metrics()["counters"]["evictions"]
    eng.close()
    return res


def run_native(args) -> Result:
    binary = os.path.join(KVFLOW, "build", "kvflow_bench")
    if not os.path.exists(binary):
        return None
    cmd = [binary, "--requests", str(args.requests), "--systems", str(args.systems),
           "--system-pages", str(args.system_pages), "--suffix-pages", str(args.suffix_pages),
           "--capacity-pages", str(args.capacity),
           "--restore-requests", str(args.restore_requests)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    res = Result("kvflow native", args.requests, min(args.restore_requests, args.requests))
    for line in out.splitlines():
        head = line.split()[0]
        fields = dict(re.findall(r"(\w+)=([0-9.]+)", line))
        if head == "kvflow-native":
            res.checksum = line.split("tokens_checksum=")[1].split()[0]
        elif head == "fill":
            res.fill_s = float(fields["seconds"])
            res.fill_matched = int(fields["matched_pages"])
            res.fill_stored = int(fields["stored_pages"])
            res.evictions = int(fields["evictions"])
        elif head == "match":
            res.match_s = float(fields["seconds"])
            res.match_matched = int(fields["matched_pages"])
        elif head == "restore":
            res.restore_s = float(fields["seconds"])
            res.restored_pages = int(fields["restored_pages"])
    return res


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--systems", type=int, default=8)
    ap.add_argument("--system-pages", type=int, default=16)
    ap.add_argument("--suffix-pages", type=int, default=6)
    ap.add_argument("--capacity", type=int, default=0,
                    help="page budget; 0 = large enough that nothing is evicted")
    ap.add_argument("--restore-requests", type=int, default=200)
    args = ap.parse_args(argv[1:])

    pages_per_prompt = args.system_pages + args.suffix_pages
    pats = patterns(pages_per_prompt)
    want = token_checksum(args.requests, args.systems, args.system_pages, args.suffix_pages)

    results = [run_nano(args, pats), run_kvflow_paged(args, pats),
               run_kvflow_per_page(args, pats)]
    native = run_native(args)
    if native is not None:
        if getattr(native, "checksum", want) != want:
            raise SystemExit("the native run saw a different prompt stream: %s vs %s"
                             % (native.checksum, want))
        results.append(native)

    print("workload : %d requests, %d system prompts x %d pages + %d suffix pages "
          "(%d tokens/prompt), %d-byte pages, chunk %d tokens"
          % (args.requests, args.systems, args.system_pages, args.suffix_pages,
             pages_per_prompt * CHUNK, PAGE_BYTES, CHUNK))
    print("capacity : %s" % ("unbounded" if args.capacity == 0 else "%d pages" % args.capacity))
    print("tokens   : checksum %s, identical on every side" % want)
    print()

    width = max(len(r.name) for r in results) + 3
    print("%-22s" % "metric" + "".join("%*s" % (width, r.name) for r in results))
    for row in ROWS:
        print("%-22s" % row + "".join("%*.2f" % (width, r.row(row)) for r in results))
    print()

    base = results[0]
    for other in results[1:]:
        print("%-16s vs %-14s match %6.1fx   fill %6.1fx"
              % (other.name, base.name,
                 base.row("match us/prompt") / max(other.row("match us/prompt"), 1e-9),
                 base.row("fill us/request") / max(other.row("fill us/request"), 1e-9)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
