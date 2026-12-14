# kvflow

[简体中文](README.zh-CN.md) | English

Prompt-KV reuse for paged LLM serving, with GPU → CPU → SSD tiering.

kvflow is a C++ library that sits between a serving engine and its KV cache.
It hashes a prompt into a chain of fixed-size pages, keeps those pages in a
multi-tier cache, and hands a backend the longest prefix it can skip
recomputing. Between kvflow and vLLM/SGLang there is exactly one thin Python
adapter: it forwards token ids, tensor base pointers and a slot mapping, and
nothing else. Prefix matching, tiering, eviction, IO scheduling and
observability all happen in C++.

```
vLLM / SGLang worker
        │  tokens, block table, tensor base pointers
        ▼
python/kvflow  (ctypes, ~850 lines, no torch/numpy import)
        │  C ABI
        ▼
libkvflow      page keys · directory · tiers · IO pipeline · HTTP dashboard
        │
        ├─ gpu     device memory (needs a CUDA build)
        ├─ host    2 MiB-aligned arena, MADV_HUGEPAGE, optional mlock
        ├─ ssd     slotted segments, CRC32C, O_DIRECT
        └─ remote  one-sided region (POSIX shm today; RDMA when available)
```

## Quick start

```sh
make lib tests demo                 # build the library, the C++ tests, the demo
./build/kvflow_tests                # 45 tests
./build/kvflow_demo --requests 200 --simulate --port 8080
```

The demo runs a mock serving workload (shared system prompts, per-request
suffixes), verifies every restored page byte for byte, and then serves the
dashboard at `http://127.0.0.1:8080/`.

The same workload through the Python adapter and the mock backend:

```sh
PYTHONPATH=python python3 -m kvflow.cli --layout vllm-split --requests 200 \
    --host-bytes 1048576 --ssd-bytes 4194304 --simulate --port 8080
```

`--layout` also accepts `vllm-fused` and `sglang`. Every layout is checked
byte for byte: a restored page must equal what prefill would have produced.

Tests:

```sh
make tests          # C++ unit + property tests
make python-tests   # 70 tests through the ctypes layer and both adapters
make bench          # CPU data-plane comparison against nano-lmcache's core cache
make web-tests      # the dashboard's own headless tests + a live-payload pass
make vllm-e2e       # real vLLM (CPU) with and without the connector
make vllm-bench     # prefix-KV performance, 4+2 modes, memory-guarded
```

## vLLM integration

`python/kvflow/vllm_connector.py` is a `KVConnectorBase_V1` for vLLM V1. Load
it without patching vLLM, through `kv_connector_module_path`:

```python
from vllm import LLM
from vllm.config import KVTransferConfig

llm = LLM(model="facebook/opt-125m", kv_transfer_config=KVTransferConfig(
    kv_connector="KvflowConnector", kv_role="kv_both",
    kv_connector_module_path="kvflow.vllm_connector",
    kv_connector_extra_config={
        "kvflow_host_bytes": 8 << 30,
        "kvflow_ssd_bytes": 200 << 30,
        "kvflow_ssd_dir": "/var/kvflow/opt-125m",
        "kvflow_namespace": "opt-125m",
    },
))
```

Any `kvflow_<Config field>` key (`host_bytes`, `ssd_dir`, `eviction_policy`,
`simulate`, …) configures the C++ engine. `kvflow_namespace` defaults to a
model identity (model path, resolved revision, TP/PP/DCP sizes, block size,
KV dtype), like LMCache's `ObjectKeyIdentity`/revision tag, so different
weights or sharding never share a key chain; `kvflow_http_port`,
`kvflow_port_file`, `kvflow_lookup_timeout`, `kvflow_max_lookup_tokens` and
`kvflow_disable_store` configure the connector itself. `chunk_tokens` must
equal vLLM's `block_size` (the default does that), and the connector forces the
`LBHNC` KV cache layout so one page is one contiguous block per layer.

vLLM runs its scheduler and its worker in different processes. kvflow's engine
is an in-process C++ object, so the connector splits along that line: the
worker owns the engine and its paged tensors, while the scheduler asks that
same engine for the longest cached prefix over `GET /api/lookup` on loopback
(the port is published in `kvflow_port_file`, `/tmp` by default). This keeps a
single page directory and tier set for both roles; a failed lookup is a miss,
never a wrong answer. Restore happens in `start_load_kv` before the forward and
publish in `wait_for_save` after it, both through `VllmAdapter`.

Verified on the CPU-only vLLM 0.33 in `/mnt/data/aiinfra/project/vllm` with
`opt-125m`, `block_size=128`:

```sh
make vllm-e2e VLLM_PYTHON=/path/to/a/python/with/torch/and/vllm
```

Three prompts sharing a 384-token prefix produce identical greedy token ids
with and without the connector; kvflow reports `store_pages=9`,
`load_pages=6`, `matched_tokens=768`. Both `uni` and `mp` executors, and a
partial local-prefix hit (which uses `skip_pages` on restore), were also run.
The protocol itself is covered by `python/tests/test_vllm_connector.py` (6
tests, skipped when torch/vLLM are absent).

**Capability gaps before this is production-ready on GPUs:**

* **GPU path is untested.** `device=1` needs a `-DKVFLOW_WITH_CUDA` build; only
  CPU tensors (`cudaMemcpy`→`memcpy`) were exercised. kvflow's CUDA path uses
  synchronous `cudaMemcpy` on the caller's stream, not an async/layerwise
  pipeline, so loads and stores block the forward pass. There is no CUDA graph
  capture support for the transfer hooks.
* **No layerwise pipelining or async loads.** `save_kv_layer` /
  `wait_for_layer_load` are no-ops, `load_kv_async` is always False, and the
  scheduler does one blocking HTTP lookup per request. No overlap of KV
  transfer with compute, no `MultiConnector`-style fan-out.
* **Single KV cache group / no HMA.** Hybrid-memory-allocator models, Mamba/SSM
  groups, sliding-window groups, MLA, quantized or padded KV layouts,
  asymmetric K/V head sizes and `num_head_slots` packing are refused at
  registration. Multimodal inputs and LoRA requests are skipped because keys
  are token ids only.
* **One engine per worker process.** TP/PP/DCP topology is now part of the
  namespace, but ranks still need distinct `ssd_dir`/`port_file` values: the
  engine is per process, not shared across ranks. There is no cross-engine
  (P/D, remote) cache service, unlike LMCache's MP server.
* **No KV events or `reset_cache()`** on the vLLM side, so external hits do
  not feed vLLM's prefix-cache event stream. Lookup latency and external hit
  tokens are exported through `KVConnectorStats` (and two Prometheus metrics,
  patterned after `LMCacheMPConnectorStats`); scheduler hit accounting uses
  `HOST`/`DISK` from the lookup's `tier_mask`.
* **HTTP lookup is capped** at `kvflow_max_lookup_tokens` (8192) tokens:
  packed big-endian uint32 ids in URL-safe base64 (like LMCache's
  `token_codec`) cost ~5.33 bytes/token and stay under the dashboard server's
  64 KiB request-line limit; longer prompts get shorter matches. GET-only,
  IPv4 loopback, no authentication.
* **Failure policy.** A dropped or refused store is just a future miss, but a
  failed restore marks blocks in `get_block_ids_with_load_errors`; set
  `"kv_load_failure_policy": "recompute"` in `KVTransferConfig` so vLLM
  recomputes those tokens instead of failing the request.

## How it works

**Pages and keys.** A prompt is cut into pages of `chunk_tokens` tokens; a
partial tail is never keyed, because its KV depends on tokens that are not part
of a reusable boundary. Page *i*'s key is
`H(namespace, key[i-1], tokens of page i)`, so a key identifies a whole prefix,
not just a block of tokens. A lookup derives the chain, walks it, and stops at
the first page that is missing everywhere — which is why a hit is always a
contiguous, reusable prefix.

**Directory.** One `PageDirectory` owns every page and records one location per
tier that holds a replica. Two rules keep it cheap and safe:

* *Prefix safety, per tier.* A page is evicted from a tier only when no child
  holds a replica in that tier, so a tier never keeps a page whose parent it
  dropped. The rule is per tier on purpose: a page whose children all live in a
  slower tier is still evictable here, which is what stops a small tier from
  filling with pages it may never reclaim.
* *No orphans.* The last replica of a page that still has children is never
  evicted, and a store whose parent is not cached is refused, so a child can
  never be reachable without its parent.

Eviction order is a lazily re-keyed min-heap per tier. Heap entries carry a
snapshot of the page's score; because recency and frequency only increase, a
popped entry whose live score still equals its snapshot is the true minimum and
one whose score moved is simply re-pushed. That keeps exact LRU/LFU ordering
while recency updates stay lock-free.

**Lock-free match path.** Probing a key reads a seqlock-published snapshot and
bumps recency with atomics, so the scheduler can match prompts while workers
publish, promote and evict. Only the load path takes a lock, and only to pin the
pages whose bytes it is about to read.

**Tiers and IO.** Memory tiers are slab arenas over 2 MiB-aligned, hugepage-advised
memory with a lock-free free list. The SSD tier is a slotted log with per-record
CRC32C and O_DIRECT, recovered by scanning segments at startup. The IO pipeline
prefers `io_uring` (raw syscalls, probed at runtime, with registered buffers and
fixed files when the kernel allows) and falls back to a POSIX thread pool; both
sit behind the same interface, so everything above them is exercised either way.
A `--simulate` mode throttles each tier to a plausible device speed, which is how
the tiering behaviour is tested without hardware.

**Write-behind and promotion.** Fast tiers are written synchronously; slow tiers
are written on a background queue and keep their capacity reserved until the
write lands. A hit in a slow tier is copied into a faster one, and the copy is
charged to the parent only after room exists, so a promotion can never orphan a
child.

**Recovery.** On startup the SSD records are replayed into the directory, parents
first. A `layout.fingerprint` file next to the segments records the KV geometry
that wrote them. The same page key means different bytes under a different
layout, so a directory that carries another layout's fingerprint — or records
with no fingerprint at all — is left byte-for-byte alone: the tier is never
created, nothing is written into it, and the engine runs on its remaining tiers.
That check happens before the tier exists, because creating it would already
write segments; a layout that only ever reads a foreign directory would still
have poisoned it for the layout that owns it.

## Techniques combined

| Technique | Where | Why |
| --- | --- | --- |
| Seqlock index + per-entry seqlock snapshot | `seqlock_index.*`, `page_dir.cpp` | match path reads without taking a lock |
| Lock-free free list (Treiber stack) | `arena.*` | slot reuse without contention |
| 2 MiB-aligned arena + `MADV_HUGEPAGE`, optional `mlock` | `arena.cpp`, `tier_memory.cpp` | fewer TLB misses, pinned host memory for DMA |
| `io_uring` with probe + fallback, registered buffers, fixed files | `io_uring_engine.cpp`, `io_engine.cpp` | batched submission, no syscall per op |
| `O_DIRECT` + CRC32C per record | `tier_ssd.cpp` | no page-cache double buffering, silent corruption caught |
| Write-behind for slow tiers | `engine.cpp` | the caller never waits for SSD |
| Promotion on hit, LRU/LFU with lazy re-keying | `page_dir.cpp`, `engine.cpp` | keep hot prefixes in the fastest tier |
| Zero-transpose canonical page layout | `layout.cpp` | one copy in, one copy out, for fused and split KV |
| Atomic counters, latency histogram, lock-free trace ring | `metrics.cpp`, `trace.cpp` | observability that does not perturb the hot path |

## Validation

Everything below was run in this repository, in a container with no GPU, no
CUDA toolkit, no NVMe and no RDMA hardware.

* **C++ suite** — 45 tests, all passing at `-O2` (core primitives, page
  directory, tiers, IO engines, engine, C ABI), including a regression test that
  a foreign SSD directory is left byte-for-byte untouched.
* **Randomized soak** — 48 seeds × 6000 rounds over both eviction policies and
  per-tier caps of 1..7 pages, auditing after every operation that no page is
  live without a replica, that every exported node's parent is live, and that no
  tier exceeds its cap. Half the seeds run a single-tier directory whose size
  equals the tier's, so every new page has to evict and take the freed slot.
* **Python suite** — 70 tests: ctypes round trips, status mapping, the paged
  load/store path, eviction and prefix safety through the real engine, restart
  recovery, the layout-fingerprint guard, HTTP routes (including `/api/lookup`),
  key-derivation cross-validation against C++, all three backend layouts under
  eviction pressure, and vLLM 0.33's block-compact layout with skipped
  restores. Plus 6 connector-protocol tests against real torch tensors and
  vLLM's `KVConnectorBase_V1` when the vLLM environment is available.
* **vLLM end to end** — `opt-125m` on the CPU backend, three prompts sharing a
  384-token prefix: 6 pages restored, 768 matched tokens, and greedy tokens
  identical to a run without the connector (`make vllm-e2e`). Both the `uni`
  and `mp` executors were exercised; a partial local-prefix hit exercised
  `skip_pages`. This is a CPU-only path; see "vLLM integration" for the gaps.
* **Dashboard** — 1830 assertions from the page's own headless tests, plus 712
  assertions that push payloads dumped from a live engine through the page's
  normalisers (`make web-tests`).
* **Byte-exactness** — every restored page in the C++ demo and the Python
  workload is compared against what prefill would have produced, including at
  budgets small enough to force thousands of evictions and promotions.

What is **not** validated here, and should be treated as unproven until run on
real hardware:

* **CUDA / device pointers.** `device = 1` needs a `-DKVFLOW_WITH_CUDA` build;
  without it the engine refuses device pointers instead of `memcpy`-ing into
  them. No GPU path was executed.
* **GPUDirect Storage and RDMA.** The hooks exist (`use_gds`, `use_rdma`) and
  report their availability in `/api/metrics`; the remote tier runs on a POSIX
  shared-memory region (`rdma_mode: "mock-shm"`) and no RDMA verbs were used.
* **`io_uring`.** The engine probes for it and falls back; in this container
  `io_uring_setup` fails with `ENOMEM`, so the ring-backed engine's own test
  reports "skipped" and every run here used the POSIX pool.
* **Real SSD behaviour.** The SSD tier was exercised against a filesystem, not
  an NVMe device: no latency, bandwidth or wear claims are made.
* **Performance on the hardware it targets.** The CPU data plane is measured
  (see Benchmarks), but nothing was measured on a GPU, an NVMe device or an
  RDMA fabric.

## Benchmarks

`make bench` runs the same deterministic prompt stream — 8 shared system
prompts of 16 pages plus a 6-page per-request suffix, 352 tokens per prompt,
4 KiB pages — through kvflow and through nano-lmcache's core
`ChunkedPrefixCache` + `MemoryKVCache`, with the same page budget and the same
LRU policy. The token stream is checksummed on both sides, and the run asserts
they match; matched pages and eviction counts come out identical too, so the
columns describe the same work.

Median of a few runs in this container (CPU only, host tier, no GPU/NVMe):

| | nano-lmcache | kvflow via adapter | kvflow native |
| --- | --- | --- | --- |
| **match**, µs per prompt | 186 | 34 | 5.0 |
| **match**, ns per page | 11,300 | 2,050 | 300 |
| **fill** (match + restore + publish), µs per request | 1,360 | 85 | 24 |
| **restore**, µs per page | 12.8 | 3.4 | 0.81 |

That table is the eviction-pressure case (1024-page budget, 11,104 evictions).
Unbounded, the ordering is the same but nano-lmcache's fill drops to ~345 µs
while kvflow's stays at ~22 µs: its eviction is an O(n) leaf scan, kvflow's is a
heap pop, so pressure costs it about 4× and kvflow about nothing.

Two things make the columns asymmetric, and the harness says so in its
docstring: nano-lmcache's memory tier stores a *reference* to the payload it is
given and hands the same object back, while kvflow copies the page into a tier
and copies it out again — kvflow moves 4 KiB per page that nano-lmcache does
not. And the adapter column includes ctypes marshalling, which is still the
largest single cost on that path (the C++ match underneath it is ~5 µs).

Nothing here says anything about GPU, NVMe or RDMA throughput.

### Inference-side benchmark (`make vllm-bench`)

Real vLLM 0.33 on CPU with `opt-125m`, `block_size=128`, `dtype=float32`, a
shared prompt prefix and one generated token. Four modes: no cache, vLLM's own
prefix cache, kvflow host tier, and kvflow host+SSD tiers; plus two modes that
clear vLLM's local prefix cache halfway through. Warm p50 per request, 20
requests (one generated token), medians over repeats:

| shared prefix | no cache | vLLM local | kvflow host | kvflow host+SSD |
| --- | --- | --- | --- | --- |
| 256 tokens | 35.0 ms | 15.0 ms (2.33×) | 17.6 ms (1.99×) | – |
| 512 tokens | 53.8 ms | 14.4 ms (3.74×) | 19.5 ms (2.77×) | 34.9 ms (1.54×) |
| 1024 tokens | 120.7 ms | 15.4 ms (7.84×) | 24.7 ms (4.89×) | – |

The C++ lookup costs ~7 µs; a loopback `/api/lookup` call costs ~0.15 ms, so
the cross-process scheduler lookup is not the bottleneck. The cost is moving
KV bytes: restoring 36 MiB (four pages) takes ~3.5 ms (~11 GiB/s).
Publishing is no longer repeated per request (see below). Restore time grows
linearly with the prefix (1.5 / 3.7 / 7.2 ms for 2 / 4 / 8 pages) while
vLLM's local prefix cache stays flat at ~14 ms, because it only re-references
blocks it already owns.

Three findings that point at extensions rather than tuning:

* **Re-publishing the cached prefix was pure waste.** A scheduler-side save
  cursor (`skip_pages`, analogous to LMCache's `skip_leading_tokens`) now lets
  the worker publish only `[hit_pages, computed_pages)`: warm requests report
  `store_pages=0` instead of 4, the 1024-token case drops from 31.8 to 24.7 ms
  and the layered case from 19.3 to 15.4 ms.
* **A small fast tier caps the cache depth.** With 32 MiB host + 256 MiB SSD,
  only 3 of 4 pages are ever admitted: `Reserve` requires room in *every*
  enabled tier and protects the parent page, so each request reports
  `rejected_no_room=1` and the last 128 tokens are always prefilled. A
  slow-tier-only admission path (or bypass-on-overwrite) is needed for real
  tiering.
* **Layering works.** When vLLM's local prefix cache is cleared, the next
  request takes 51.8 ms without kvflow and 27.9 ms with it (kvflow restores
  the four pages); steady-state local hits stay at ~14 ms. The external tier
  is valuable as an overspill tier, not as a replacement for the local cache.

Memory is bounded by design: `VLLM_CPU_KVCACHE_SPACE=2` GiB, a ≤256 MiB
kvflow host arena, the SSD tier on ext4 (`build/bench-ssd`, not tmpfs), one
engine per mode, and a sampler that aborts below 8 GiB MemAvailable. Peak
process-tree RSS was 4.8–5.1 GiB and the lowest MemAvailable observed across
all runs was 29.2 GiB on a 61 GiB host.

## Behaviour worth knowing

* A store can be refused (`KVC_ERR_NOMEM` / `KVC_ERR_MISS`) when a tier that
  must hold the page is full with no evictable leaf, or when the parent is not
  cached. A refused store changes nothing — eviction is all-or-nothing.
* A page whose write-behind is in flight is pinned, and a pinned page is never
  an eviction victim, so a very small tier plus a busy queue can refuse a store;
  `kvc_flush` drains the queue and the next attempt succeeds.
* A restore can lose a race with an eviction and return `KVC_ERR_MISS` without
  writing anything; re-run the lookup and prefill the difference.
* The layout is set once per engine, and `block_tokens` must equal
  `chunk_tokens`.
* An SSD directory that belongs to another layout — or that holds records with
  no `layout.fingerprint` — is never opened or written: the tier reports
  `enabled:false` and the remaining tiers serve the workload. Point `ssd_dir`
  somewhere else to get an SSD tier back.

`docs/api.md` is the contract: HTTP routes, the metrics/trace/tree JSON, the C
ABI and the Python adapter.

## Layout

```
include/kvflow/   public headers (c_api.h is the ABI)
src/              core: keys, directory, tiers, IO, engine, HTTP, C ABI
tests/            C++ unit and property tests
bench/            CPU data-plane benchmark, incl. the nano-lmcache comparison
tools/demo.cpp    mock workload + dashboard server
python/kvflow/    ctypes binding, vLLM/SGLang adapters, mock backend, CLI
python/tests/     adapter and binding tests (unittest, no pytest needed)
web/index.html    single-file dashboard (no external requests)
web/test/         dashboard tests + live-payload dump/check
docs/api.md       interface contracts
```
