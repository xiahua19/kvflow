// Fixture generators for the kvflow dashboard tests and the fixture server.
// Every shape here is taken from docs/api.md (§2 metrics, §3 trace, §4 tree);
// the numbers are scaled up / repeated so the page has something realistic
// to chew on.  No dependencies, no network.

export const PAGE_BYTES = 917504; // from docs/api.md layout.page_bytes

/** Deterministic PRNG so fixtures are reproducible across runs. */
export function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Metrics object shaped exactly like docs/api.md §2, with the four tiers the
 * contract guarantees (the doc snippet only shows the first one).
 * `scale` multiplies every monotonic counter, so two calls with different
 * scales give a metrics pair with non-zero deltas.
 */
export function makeMetrics(opts = {}) {
  const k = opts.scale === undefined ? 1 : opts.scale;
  const ts = opts.ts_unix_ms === undefined ? 1733817600000 : opts.ts_unix_ms;
  const uptime = opts.uptime_ms === undefined ? 61234 : opts.uptime_ms;
  const n = (v) => Math.round(v * k);

  return {
    schema: 1,
    ts_unix_ms: ts,
    uptime_ms: uptime,
    namespace: opts.namespace || 'demo-model',
    layout: {
      num_layers: 28, num_kv_heads: 8, head_dim: 128,
      page_tokens: 16, dtype_bytes: 2, kv_split: 0,
      block_bytes: 32768, page_bytes: PAGE_BYTES
    },
    config: {
      chunk_tokens: 16, host_bytes: 1073741824, ssd_bytes: 10737418240,
      gpu_bytes: 268435456, remote_bytes: 0, eviction_policy: 'lru',
      write_behind: true, promote_on_hit: true, async_load: true,
      trace_capacity: 4096, trace_sample_every: 1
    },
    counters: {
      lookups: n(128), lookup_pages_probed: n(900), lookup_pages_hit: n(612),
      lookup_pages_miss: n(288), lookup_tokens: n(14400), matched_tokens: n(9792),
      store_pages: n(400), store_bytes: n(367001600),
      load_pages: n(612), load_bytes: n(561512448),
      promotions: n(54), evictions: n(12), rejected_no_room: n(3),
      rejected_missing_parent: 0, rejected_checksum: 0,
      io_read_ops: n(612), io_write_ops: n(400),
      io_read_bytes: n(561512448), io_write_bytes: n(367001600),
      queue_depth_peak: 64,
      // volatile: deliberately NOT scaled by k, it drains to 0
      pending_writes: opts.pending_writes === undefined ? 0 : opts.pending_writes
    },
    tiers: [
      { kind: 'gpu', enabled: true, capacity_bytes: 268435456, used_bytes: n(146800640),
        pages: n(160), hits: n(210), misses: n(20), evictions: n(4),
        promote_in: n(31), promote_out: 0, writes: n(90), read_bytes: n(82575360),
        write_bytes: n(82575360),
        latency_us: { count: n(230), p50: 2, p90: 5, p99: 11, max: 40 } },
      { kind: 'host', enabled: true, capacity_bytes: 1073741824, used_bytes: n(367001600),
        pages: n(400), hits: n(302), misses: n(118), evictions: n(8),
        promote_in: n(23), promote_out: n(31), writes: n(400), read_bytes: n(275251200),
        write_bytes: n(367001600),
        latency_us: { count: n(420), p50: 31, p90: 88, p99: 240, max: 900 } },
      { kind: 'ssd', enabled: true, capacity_bytes: 10737418240, used_bytes: n(367001600),
        pages: n(400), hits: n(100), misses: n(150), evictions: 0,
        promote_in: 0, promote_out: n(23), writes: n(400), read_bytes: n(203685888),
        write_bytes: n(367001600),
        latency_us: { count: n(250), p50: 310, p90: 900, p99: 2400, max: 5100 } },
      // disabled tier: contract says zeroed numbers
      { kind: 'remote', enabled: false, capacity_bytes: 0, used_bytes: 0,
        pages: 0, hits: 0, misses: 0, evictions: 0,
        promote_in: 0, promote_out: 0, writes: 0, read_bytes: 0, write_bytes: 0,
        latency_us: { count: 0, p50: 0, p90: 0, p99: 0, max: 0 } }
    ],
    latency_us: {
      lookup: { count: n(128), p50: 3, p90: 9, p99: 21, max: 88 },
      load:   { count: n(128), p50: 310, p90: 900, p99: 2400, max: 5100 },
      store:  { count: n(128), p50: 40, p90: 120, p99: 400, max: 900 }
    },
    io: {
      engine: 'posix-pool', uring_available: false, uring_enabled: false,
      registered_buffers: false, fixed_files: false, o_direct: true,
      gds_available: false, gds_enabled: false,
      rdma_available: false, rdma_mode: 'mock-shm',
      workers: 8, queue_depth: 256
    },
    memory: {
      hugepage_requested: true, hugepage_active: true,
      arena_bytes: 1073741824, arena_used_bytes: n(367001600),
      slab_bytes: PAGE_BYTES, slots_total: 1170, slots_used: n(400),
      mlocked: false, free_list_reuse: 120
    },
    prefix_tree: {
      pages: n(400), leaves: 37, max_depth: 25, roots: 12, avg_depth: 6.4,
      tier_residency: { gpu: n(160), host: n(400), ssd: n(400), remote: 0 }
    }
  };
}

/** Two consecutive metrics samples with non-zero deltas everywhere. */
export function makeMetricsPair() {
  return {
    prev: makeMetrics({ scale: 1, ts_unix_ms: 1733817600000, uptime_ms: 61234, pending_writes: 12 }),
    cur:  makeMetrics({ scale: 1.37, ts_unix_ms: 1733817601000, uptime_ms: 62234, pending_writes: 0 })
  };
}

/**
 * `count` trace events with strictly increasing `seq`, cycling through all
 * eleven event types from docs/api.md §3.  Returns the full /api/trace body.
 */
export function makeTrace(opts = {}) {
  const count = opts.count === undefined ? 400 : opts.count;
  const firstSeq = opts.first_seq === undefined ? 41 : opts.first_seq;
  const rnd = mulberry32(opts.seed === undefined ? 7 : opts.seed);
  const keys = [];
  for (let i = 0; i < 24; i++) {
    keys.push(('0000000000000000' + Math.floor(rnd() * 0xffffffffffff).toString(16)).slice(-16));
  }
  const tiers = ['gpu', 'host', 'ssd'];
  const events = [];
  let ts = 90211;
  for (let i = 0; i < count; i++) {
    const seq = firstSeq + i;
    const req = 'r-' + (7 + (i % 13));
    const key = keys[i % keys.length];
    const tier = tiers[i % tiers.length];
    const t = i % 11;
    ts += 3 + Math.floor(rnd() * 400);
    let e;
    switch (t) {
      case 0: e = { type: 'lookup', req, tokens: 256, pages: 16, matched_pages: 12,
                    matched_tokens: 192, lat_us: 4 }; break;
      case 1: e = { type: 'page_hit', req, page: i % 16, key, tier,
                    bytes: PAGE_BYTES, lat_us: 0 }; break;
      case 2: e = { type: 'page_miss', req, page: 12, key }; break;
      case 3: e = { type: 'load', req, pages: 12, bytes: 12 * PAGE_BYTES,
                    tiers: 'ssd:12', lat_us: 325, async: true }; break;
      case 4: e = { type: 'store', req, pages: 4, bytes: 4 * PAGE_BYTES,
                    tiers: 'host:4,ssd:4', lat_us: 61, async: true }; break;
      case 5: e = { type: 'promote', key, from: 'ssd', to: 'host',
                    bytes: PAGE_BYTES, lat_us: 39 }; break;
      case 6: e = { type: 'evict', key, tier: 'host', reason: 'capacity',
                    bytes: PAGE_BYTES }; break;
      case 7: e = { type: 'reject', key, tier: 'host', reason: 'no_room',
                    bytes: PAGE_BYTES }; break;
      case 8: e = { type: 'io', op: i % 2 ? 'read' : 'write', tier,
                    bytes: PAGE_BYTES, lat_us: 120, engine: 'posix-pool' }; break;
      case 9: e = { type: 'flush', pending: i % 4, lat_us: 90 }; break;
      default: e = { type: 'error', what: 'checksum', key, detail: 'crc32 mismatch' }; break;
    }
    // `seq` and `ts_us` lead, exactly like the contract's examples.
    events.push(Object.assign({ seq, ts_us: ts }, e));
  }
  return {
    schema: 1,
    events,
    last_seq: firstSeq + count - 1,
    dropped: opts.dropped === undefined ? 0 : opts.dropped
  };
}

/**
 * A breadth-first prefix tree with `count` nodes, in the exact shape of
 * docs/api.md §4.  `max_nodes` truncates it the way the engine does:
 * keep the first N nodes (BFS keeps the connected prefixes near the roots)
 * and report truncated:true.
 */
export function makeTree(opts = {}) {
  const count = opts.count === undefined ? 420 : opts.count;
  const maxNodes = opts.max_nodes === undefined ? 512 : opts.max_nodes;
  const rnd = mulberry32(opts.seed === undefined ? 11 : opts.seed);
  const roots = opts.roots === undefined ? 12 : opts.roots;
  const ids = new Set();
  const newId = () => {
    let id;
    do {
      id = '';
      for (let i = 0; i < 4; i++) id += ('0000' + Math.floor(rnd() * 65536).toString(16)).slice(-4);
    } while (ids.has(id));
    ids.add(id);
    return id;
  };
  const pickTiers = () => {
    const out = [];
    if (rnd() < 0.3) out.push('gpu');
    if (rnd() < 0.75) out.push('host');
    if (rnd() < 0.7) out.push('ssd');
    if (rnd() < 0.1) out.push('remote');
    return out.join(',');           // already in gpu,host,ssd,remote order
  };
  const nodes = [];
  const queue = [];
  const mk = (parent, depth) => {
    const n = {
      id: newId(), parent, depth, children: 0, tiers: pickTiers(),
      hits: Math.floor(rnd() * rnd() * 80),
      last_access_us: Math.floor(rnd() * 120000),
      bytes: PAGE_BYTES
    };
    nodes.push(n);
    return n;
  };
  for (let i = 0; i < roots; i++) queue.push(mk('', 0));
  while (nodes.length < count) {
    if (!queue.length) { queue.push(mk('', 0)); continue; }
    const p = queue.shift();
    let k = p.depth >= 9 ? 0 : Math.floor(rnd() * 4.2);
    k = Math.max(k, p.depth >= 9 ? 0 : 1);      // keep the tree connected
    k = Math.min(k, count - nodes.length);
    p.children = k;
    for (let i = 0; i < k; i++) queue.push(mk(p.id, p.depth + 1));
  }
  const truncated = nodes.length > maxNodes;
  return {
    schema: 1,
    truncated,
    max_nodes: maxNodes,
    nodes: nodes.slice(0, maxNodes)
  };
}
