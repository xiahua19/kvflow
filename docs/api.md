# kvflow interface contracts

Three contracts are fixed: the C ABI (`include/kvflow/c_api.h`), the JSON served
by the built-in observability HTTP server, and the HTTP routes themselves.
The C++ core, the Python adapter and the web dashboard are all written against
this file.

## 1. HTTP routes

The engine can serve a dashboard from a background thread.

| Method | Path | Query | Body |
| --- | --- | --- | --- |
| GET | `/` | – | `web/index.html` (the dashboard) |
| GET | `/api/health` | – | `{"ok":true,"schema":1}` |
| GET | `/api/metrics` | – | metrics object (§2) |
| GET | `/api/trace` | `since=<seq>`, `limit=<n>` (default 200, max 5000) | trace object (§3) |
| GET | `/api/tree` | `max_nodes=<n>` (default 512, max 5000) | prefix-tree object (§4) |
| GET | `/api/snapshot` | – | `{"schema":1,"metrics":…,"trace":…,"tree":…}` |
| GET | `/api/lookup` | `tokens_b64=<URL-safe base64 of big-endian uint32>` or legacy `tokens=<comma-separated uint32>` (max 65536 tokens) | `{"schema":1,"matched_pages":…,"matched_tokens":…,"total_pages":…,"has_tail":…,"tier_mask":…,"ns_lo":…,"ns_hi":…,"chunk_tokens":…,"page_bytes":…}` |

Every response is `application/json; charset=utf-8` with
`Access-Control-Allow-Origin: *` (so a page opened from `file://` can poll a
running engine). Unknown paths return `404 {"error":"not found"}`.
Malformed query values are clamped, never fatal.

## 2. Metrics object (`/api/metrics`)

```json
{
  "schema": 1,
  "ts_unix_ms": 1733817600000,
  "uptime_ms": 61234,
  "namespace": "demo-model",
  "layout": {
    "num_layers": 28, "num_kv_heads": 8, "head_dim": 128,
    "page_tokens": 16, "dtype_bytes": 2, "kv_split": 0,
    "block_bytes": 32768, "page_bytes": 917504
  },
  "config": {
    "chunk_tokens": 16, "host_bytes": 1073741824, "ssd_bytes": 10737418240,
    "gpu_bytes": 0, "remote_bytes": 0, "eviction_policy": "lru",
    "write_behind": true, "promote_on_hit": true, "async_load": true,
    "trace_capacity": 4096, "trace_sample_every": 1
  },
  "counters": {
    "lookups": 128, "lookup_pages_probed": 900, "lookup_pages_hit": 612,
    "lookup_pages_miss": 288, "lookup_tokens": 14400, "matched_tokens": 9792,
    "store_pages": 400, "store_bytes": 367001600,
    "load_pages": 612, "load_bytes": 561512448,
    "promotions": 54, "evictions": 12, "rejected_no_room": 3,
    "rejected_missing_parent": 0, "rejected_checksum": 0,
    "io_read_ops": 612, "io_write_ops": 400,
    "io_read_bytes": 561512448, "io_write_bytes": 367001600,
    "queue_depth_peak": 64, "pending_writes": 0
  },
  "tiers": [
    {
      "kind": "gpu", "enabled": true, "capacity_bytes": 0, "used_bytes": 0,
      "pages": 0, "hits": 0, "misses": 0, "evictions": 0,
      "promote_in": 0, "promote_out": 0, "writes": 0, "read_bytes": 0,
      "write_bytes": 0,
      "latency_us": {"count": 0, "p50": 0, "p90": 0, "p99": 0, "max": 0}
    }
  ],
  "latency_us": {
    "lookup": {"count": 128, "p50": 3, "p90": 9, "p99": 21, "max": 88},
    "load":   {"count": 128, "p50": 310, "p90": 900, "p99": 2400, "max": 5100},
    "store":  {"count": 128, "p50": 40, "p90": 120, "p99": 400, "max": 900}
  },
  "io": {
    "engine": "posix-pool", "uring_available": false, "uring_enabled": false,
    "registered_buffers": false, "fixed_files": false, "o_direct": true,
    "gds_available": false, "gds_enabled": false,
    "rdma_available": false, "rdma_mode": "mock-shm",
    "workers": 8, "queue_depth": 256
  },
  "memory": {
    "hugepage_requested": true, "hugepage_active": true,
    "arena_bytes": 1073741824, "arena_used_bytes": 367001600,
    "slab_bytes": 917504, "slots_total": 1170, "slots_used": 400,
    "mlocked": false, "free_list_reuse": 120
  },
  "prefix_tree": {
    "pages": 400, "leaves": 37, "max_depth": 25, "roots": 12,
    "avg_depth": 6.4, "tier_residency": {"gpu": 0, "host": 400, "ssd": 400, "remote": 0}
  }
}
```

`tiers` is always present with exactly four entries in the order
`gpu`, `host`, `ssd`, `remote`; a disabled tier reports `enabled:false` and
zeroed numbers. `latency_us` objects are always present for `lookup`, `load`
and `store`. Percentiles are integers in microseconds; `count` is the number of
samples. All counters are monotonic.

## 3. Trace object (`/api/trace`)

```json
{
  "schema": 1,
  "events": [
    {"seq": 41, "ts_us": 90211, "type": "lookup", "req": "r-7",
     "tokens": 256, "pages": 16, "matched_pages": 12, "matched_tokens": 192,
     "lat_us": 4},
    {"seq": 42, "ts_us": 90215, "type": "page_hit", "req": "r-7", "page": 0,
     "key": "9f2c1ab4d0e37c55", "tier": "ssd", "bytes": 917504, "lat_us": 0},
    {"seq": 43, "ts_us": 90216, "type": "page_miss", "req": "r-7", "page": 12,
     "key": "51aa0f9c3d2e8b70"},
    {"seq": 44, "ts_us": 90540, "type": "load", "req": "r-7", "pages": 12,
     "bytes": 11010048, "tiers": "ssd:12", "lat_us": 325, "async": true},
    {"seq": 45, "ts_us": 90601, "type": "store", "req": "r-7", "pages": 4,
     "bytes": 3670016, "tiers": "host:4,ssd:4", "lat_us": 61, "async": true},
    {"seq": 46, "ts_us": 90640, "type": "promote", "key": "9f2c1ab4d0e37c55",
     "from": "ssd", "to": "host", "bytes": 917504, "lat_us": 39},
    {"seq": 47, "ts_us": 91002, "type": "evict", "key": "0d3f7ac81e5b2296",
     "tier": "host", "reason": "capacity", "bytes": 917504},
    {"seq": 48, "ts_us": 91004, "type": "reject", "key": "77c0aa19f4b3e812",
     "tier": "host", "reason": "no_room", "bytes": 917504},
    {"seq": 49, "ts_us": 91010, "type": "io", "op": "read", "tier": "ssd",
     "bytes": 917504, "lat_us": 120, "engine": "posix-pool"},
    {"seq": 50, "ts_us": 91100, "type": "flush", "pending": 0, "lat_us": 90},
    {"seq": 51, "ts_us": 91200, "type": "error", "what": "checksum",
     "key": "aa01bb02cc03dd04", "detail": "crc32 mismatch"}
  ],
  "last_seq": 51,
  "dropped": 0
}
```

Rules:

* `seq` is a global monotonic counter starting at 1. `since=<seq>` returns only
  events with `seq > since`. `last_seq` is the newest sequence currently
  retained, so a client can poll with `since=last_seq`.
* `dropped` counts events overwritten because the ring was full.
* `key` is the first 16 hex characters of the page key (the full key is 32 hex
  characters).
* `tiers` in `load`/`store` is a `kind:count` comma-separated summary.
* `req` is optional; it is absent for background work (promotion, eviction, io).
* Event `type` is one of `lookup`, `page_hit`, `page_miss`, `load`, `store`,
  `promote`, `evict`, `reject`, `io`, `flush`, `error`.
* Sampling may drop individual `page_hit`/`page_miss`/`io` events; `lookup`,
  `load`, `store`, `evict`, `reject`, `promote` and `error` are never sampled.

## 4. Prefix-tree object (`/api/tree`)

```json
{
  "schema": 1,
  "truncated": false,
  "max_nodes": 512,
  "nodes": [
    {"id": "9f2c1ab4d0e37c55", "parent": "", "depth": 0, "children": 3,
     "tiers": "host,ssd", "hits": 12, "last_access_us": 90215, "bytes": 917504},
    {"id": "51aa0f9c3d2e8b70", "parent": "9f2c1ab4d0e37c55", "depth": 1,
     "children": 0, "tiers": "ssd", "hits": 1, "last_access_us": 40012,
     "bytes": 917504}
  ]
}
```

* `id` is the 16-hex-character short key, unique within the response.
* `parent` is `""` for a root.
* `tiers` lists every tier currently holding a replica, comma separated, in
  `gpu,host,ssd,remote` order.
* Nodes are returned in breadth-first order from the roots, so a truncated
  response still describes connected prefixes near the roots.
* `hits` is the number of successful lookups that matched this page.

## 5. C ABI (`include/kvflow/c_api.h`)

All functions return `0` on success and a negative `kvc_status_t` on failure;
`kvc_last_error()` returns a thread-local message for the last failure.
`kvc_status_t` values: `KVC_OK = 0`, `KVC_ERR_INVALID = -1`,
`KVC_ERR_NOMEM = -2`, `KVC_ERR_IO = -3`, `KVC_ERR_MISS = -4`,
`KVC_ERR_LAYOUT = -5`, `KVC_ERR_STATE = -6`, `KVC_ERR_CHECKSUM = -7`,
`KVC_ERR_UNSUPPORTED = -8`.

Ownership: buffers passed in are borrowed for the duration of the call unless
the function name ends in `_async` (see `kvc_submit_load_paged`). Strings
returned by `kvc_last_error` and `kvc_metrics_json` are owned by the engine and
valid until the next call on the same engine.

```c
typedef struct kvc_engine kvc_engine_t;

typedef struct {
  const char* namespace_;      /* cache namespace, e.g. model identity */
  uint32_t chunk_tokens;       /* tokens per page; must equal block_tokens */
  uint64_t gpu_bytes;          /* 0 disables the tier */
  uint64_t host_bytes;         /* 0 disables the tier */
  uint64_t ssd_bytes;          /* 0 disables the tier */
  uint64_t remote_bytes;       /* 0 disables the tier */
  const char* ssd_dir;         /* NULL disables persistence */
  uint32_t eviction_policy;    /* 0 = lru, 1 = lfu */
  uint32_t write_behind;       /* 1 = slow-tier writes on a background queue */
  uint32_t promote_on_hit;     /* 1 = copy a slow-tier hit into faster tiers */
  uint32_t async_load;         /* 1 = load path uses the IO pipeline */
  uint32_t trace_capacity;     /* retained trace events, 0 disables */
  uint32_t trace_sample_every; /* sample every kth page_hit/page_miss/io */
  uint32_t io_workers;         /* 0 = auto */
  uint32_t queue_depth;        /* io_uring entries / pipeline depth */
  uint32_t o_direct;           /* 1 = try O_DIRECT for ssd */
  uint32_t hugepage;           /* 1 = try hugepage-backed host arena */
  uint32_t pin_memory;         /* 1 = try mlock / pinned host memory */
  uint32_t use_gds;            /* 1 = try GPUDirect Storage for ssd<->gpu */
  uint32_t use_rdma;           /* 1 = try RDMA for the remote tier */
  uint32_t simulate;           /* 1 = throttle IO to emulate device speeds */
  uint64_t sim_gpu_bw_mbps;    /* simulated device bandwidths, MB/s */
  uint64_t sim_host_bw_mbps;
  uint64_t sim_ssd_bw_mbps;
  uint64_t sim_remote_bw_mbps;
  uint64_t sim_latency_us;     /* simulated per-op latency */
  const char* web_root;        /* directory served at `/`; NULL = API only */
} kvc_config_t;
```

Layout and paged view:

```c
typedef struct {
  uint32_t num_layers;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t block_tokens;   /* tokens per engine block == chunk_tokens */
  uint32_t dtype_bytes;    /* 2 = fp16/bf16, 1 = fp8 */
  uint32_t kv_split;       /* 0 = one fused block per layer, 1 = separate K and V */
  uint32_t device;         /* 0 = host pointers, 1 = device pointers */
} kvc_layout_t;

typedef struct {
  const void** ptrs;       /* num_layers entries, or 2*num_layers when kv_split */
  uint32_t num_layers;
  uint32_t block_tokens;
  uint64_t block_bytes;    /* bytes of one block of one layer (one of K/V if split) */
  uint32_t kv_split;
  uint32_t device;
} kvc_paged_view_t;
```

Calls:

```c
void    kvc_config_defaults(kvc_config_t* cfg);
kvc_engine_t* kvc_create(const kvc_config_t* cfg);   /* NULL on failure */
void    kvc_destroy(kvc_engine_t* e);
const char* kvc_last_error(void);

int  kvc_set_layout(kvc_engine_t* e, const kvc_layout_t* layout);
uint64_t kvc_page_bytes(kvc_engine_t* e);

int  kvc_lookup(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
                kvc_lookup_result_t* out);
int  kvc_lookup_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
                     char* out_hex, size_t out_cap);   /* 32 hex chars per page */
int  kvc_derive_keys(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
                     char* out_hex, size_t out_cap);   /* every complete page */

/* Paged engines (vLLM / SGLang): slot_mapping has one entry per token, the
   absolute slot index inside the layer tensor (block * block_tokens + offset). */
int  kvc_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view,
                    const uint32_t* tokens, size_t n_tokens,
                    const int64_t* slot_mapping);
int  kvc_store_paged(kvc_engine_t* e, const kvc_paged_view_t* view,
                     const uint32_t* tokens, size_t n_tokens,
                     const int64_t* slot_mapping, uint32_t skip_pages);
int64_t kvc_submit_load_paged(kvc_engine_t* e, const kvc_paged_view_t* view,
                              const uint32_t* tokens, size_t n_tokens,
                              const int64_t* slot_mapping);  /* handle or <0 */
/* Restore only pages [skip_pages, matched_pages). The key chain still starts
   at token 0 and slot_mapping still covers the whole prompt; only the tail is
   written back. Needed when the serving engine already has a local prefix. */
int  kvc_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view,
                       const uint32_t* tokens, size_t n_tokens,
                       const int64_t* slot_mapping, uint32_t skip_pages);
int64_t kvc_submit_load_paged_ex(kvc_engine_t* e, const kvc_paged_view_t* view,
                                 const uint32_t* tokens, size_t n_tokens,
                                 const int64_t* slot_mapping, uint32_t skip_pages);
int  kvc_wait(kvc_engine_t* e, int64_t handle);            /* 0 = success */

/* Contiguous pages (mock engines, HF-style caches): page_data is one page. */
int  kvc_put_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
                  uint32_t page_index, const void* page_data, size_t len);
int  kvc_get_page(kvc_engine_t* e, const uint32_t* tokens, size_t n_tokens,
                  uint32_t page_index, void* out, size_t len);

int  kvc_flush(kvc_engine_t* e);          /* drain write-behind queue */
size_t kvc_metrics_json(kvc_engine_t* e, char* buf, size_t cap);
size_t kvc_trace_json(kvc_engine_t* e, char* buf, size_t cap, uint64_t since,
                      uint32_t limit);
size_t kvc_tree_json(kvc_engine_t* e, char* buf, size_t cap, uint32_t max_nodes);
size_t kvc_snapshot_json(kvc_engine_t* e, char* buf, size_t cap);
size_t kvc_metrics_json_size(kvc_engine_t* e);
size_t kvc_trace_json_size(kvc_engine_t* e, uint64_t since, uint32_t limit);
size_t kvc_tree_json_size(kvc_engine_t* e, uint32_t max_nodes);
int  kvc_start_http(kvc_engine_t* e, const char* host, int port);
int  kvc_http_port(kvc_engine_t* e);      /* bound port, 0 when down */
int  kvc_stop_http(kvc_engine_t* e);
```

Every `kvc_*_json` function returns the number of bytes the document needs,
including the terminating NUL, whether or not it wrote anything. Passing
`buf == NULL` (or `cap == 0`) therefore sizes the document; call it twice —
size, then fill — which is exactly what `kvflow.engine.Engine._json` does. The
`*_json_size` helpers are the same thing with a name that says so. A document
that does not fit in `cap` is truncated and NUL terminated; the return value is
still the full size, so a caller can detect the truncation.

`kvc_lookup_result_t`:

```c
typedef struct {
  uint32_t matched_pages;   /* complete pages found in some tier */
  uint32_t matched_tokens;  /* matched_pages * chunk_tokens */
  uint32_t total_pages;     /* complete pages in the token sequence */
  uint32_t has_tail;        /* 1 when a partial page is left over */
  uint32_t tier_mask;       /* bit0 gpu, bit1 host, bit2 ssd, bit3 remote */
} kvc_lookup_result_t;
```

Semantics that callers rely on:

* Only complete pages participate. A lookup stops at the first missing page.
* A page is reusable only if its whole ancestor chain is present, so
  `matched_pages` never skips a hole.
* `kvc_load_paged` restores `matched_pages` pages into the blocks named by
  `slot_mapping`; blocks for pages beyond the match are left untouched.
* `kvc_store_paged` publishes pages `[skip_pages, total_pages)`; it is
  idempotent, and re-storing an existing page refreshes recency.
* `kvc_destroy` drains in-flight work, then releases every tier.

Failure modes a serving loop has to expect:

* **A store can be refused.** `kvc_store_paged` / `kvc_put_page` return
  `KVC_ERR_NOMEM` when a tier that must hold the page is full and has no
  evictable leaf, and `KVC_ERR_MISS` when a page's parent is not cached. A
  refused store changes nothing: eviction is all-or-nothing, so no page was
  evicted and no partial page was published. Treat it as "this page is not
  cached", not as a fatal error.
* **A page whose write-behind is in flight is pinned**, and a pinned page is
  never an eviction victim. With a very small tier and a busy write-behind
  queue that can make a store refuse; `kvc_flush` drains the queue and the
  next attempt succeeds.
* **A restore can lose a race.** `kvc_load_paged` pins the matched pages; if
  one was evicted between `kvc_lookup` and the load it returns `KVC_ERR_MISS`
  and writes nothing. Re-run the lookup and prefill the difference.
* **The layout is set once.** A second `kvc_set_layout` returns
  `KVC_ERR_STATE`; `block_tokens` must equal `chunk_tokens`
  (`KVC_ERR_LAYOUT`); `device = 1` needs a CUDA build
  (`KVC_ERR_UNSUPPORTED`).
* **On-disk records are layout-scoped.** `kvc_set_layout` recovers SSD records
  written by a previous process, but only when `layout.fingerprint` in the
  namespace directory under `ssd_dir` matches the layout being set. The same
  page key means different bytes under a different KV layout, so a directory
  that holds another layout's records — or records with no fingerprint at all —
  is left byte-for-byte alone and the SSD tier stays disabled for that engine
  (`enabled:false` in `/api/metrics`); the other tiers still work. If the SSD
  tier was the only one configured, `kvc_set_layout` fails with
  `KVC_ERR_LAYOUT` rather than returning a silently cache-less engine.

## 6. Python adapter (`python/kvflow`)

`kvflow.engine.Engine` is a ctypes wrapper over the ABI above; it marshals
token ids, tensor base pointers and slot mappings and turns status codes into
`KvflowError` (`.code`, `.message`, `.is_miss`). No numpy, no torch, no build
step: `kvflow._ffi.load()` finds `build/libkvflow.so` or `$KVFLOW_LIB`.

```python
from kvflow import Config, Engine, Layout
from kvflow.adapter_vllm import VllmAdapter

engine = Engine(Config(namespace="llama-3-8b", chunk_tokens=16,
                       host_bytes=8 << 30, ssd_bytes=200 << 30, ssd_dir="/var/kvflow"))
adapter = VllmAdapter(engine, kv_caches, num_blocks, block_size=16,
                      num_kv_heads=8, head_size=128, dtype_bytes=2)

hit = adapter.lookup(prompt_tokens)          # longest cached prefix
blocks = scheduler.allocate(prompt_tokens)
if hit.matched_pages:
    adapter.restore(prompt_tokens, blocks)  # or submit_restore + wait
prefill(prompt_tokens[hit.matched_tokens:], blocks)
adapter.publish(prompt_tokens, blocks, skip_pages=hit.matched_pages)
```

`restore` and `submit_restore` also take `skip_pages`: the leading pages the
backend already has locally. The key chain is still derived from token 0, but
those blocks are left untouched, so a load never writes into a shared,
copy-on-write prefix-caching block.

`VllmAdapter` classifies a layer tensor as `(2, num_blocks, …)` (split K/V
planes, `kv_split = 1`) or `(num_blocks, 2, …)` (fused, `kv_split = 0`), and
accepts a `(k_tensor, v_tensor)` pair per layer. A 4D
`(num_blocks, num_kv_heads, block_size, 2 * head_size)` view — vLLM 0.33's
`LBHNC` per-layer layout — is `block-compact`: one pointer per layer with
`kv_split = 0`. Its strides are checked, since the C++ core copies one block
per `memcpy` and cannot gather a padded or permuted block. `SglangAdapter` takes the
separate K and V buffers of a `TokenToKVPool`. Both build the slot mapping the
engine expects — `block * block_tokens + offset` — from the backend's own block
table, and both refuse a block table that is too short
(`ValueError`) or a view that disagrees with the engine's layout
(`KVC_ERR_LAYOUT`).

`kvflow.keys` mirrors the C++ key derivation in pure Python, so a scheduler can
label pages before the engine has seen them; `python/tests/test_keys.py`
cross-checks the two implementations on every prompt it generates.
