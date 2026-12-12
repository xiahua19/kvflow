// Headless test for the pure half of web/index.html.
//
//   node test/test_pure.mjs
//
// It extracts the single inline <script> from index.html, evaluates it in a
// bare `vm` context (document/window/fetch are stubs that would throw if the
// script touched them at load time), then exercises globalThis.KVFLOW_PURE
// against fixtures generated from docs/api.md.

import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import {
  makeMetrics, makeMetricsPair, makeTrace, makeTree, PAGE_BYTES
} from './fixtures.mjs';

const HTML_PATH = fileURLToPath(new URL('../index.html', import.meta.url));
const html = readFileSync(HTML_PATH, 'utf8');

/* ---------------- tiny assertion harness ---------------- */
let pass = 0;
const failures = [];
function ok(cond, msg) {
  if (cond) pass++;
  else failures.push(msg);
}
function eq(actual, expected, msg) {
  const a = JSON.stringify(actual), b = JSON.stringify(expected);
  ok(a === b, msg + ' (got ' + a + ', want ' + b + ')');
}
function near(actual, expected, tol, msg) {
  ok(Math.abs(actual - expected) <= tol, msg + ' (got ' + actual + ', want ~' + expected + ')');
}
function section(name) { console.log('  · ' + name); }

/* ---------------- 0. file hygiene: one inline script, zero external refs ---------------- */
section('file hygiene');
const scripts = html.match(/<script\b[^>]*>/g) || [];
eq(scripts.length, 1, 'exactly one <script> tag');
ok(scripts[0] === '<script>', 'the script tag has no attributes (no src=)');
ok(!/<link\b/i.test(html), 'no <link> tags (no external stylesheets/fonts)');
ok(!/@import/i.test(html), 'no CSS @import');
ok(!/<img\b/i.test(html), 'no <img> tags');
ok(!/<iframe\b/i.test(html), 'no <iframe> tags');
ok(!/url\(/i.test(html.split('<script>')[0]), 'no CSS url() references');
// Two http(s) strings are allowed and neither is ever fetched: the SVG
// namespace identifier, and the `?api=` hint shown in the offline banner.
const urls = (html.match(/https?:\/\/[^\s"'<>)]+/g) || [])
  .filter(u => u !== 'http://www.w3.org/2000/svg' && u !== 'http://127.0.0.1:9110');
eq(urls, [], 'no external URLs besides the SVG namespace and the ?api= hint');
ok(!/https:\/\//.test(html), 'no https URLs at all');
const m = html.match(/<script>([\s\S]*?)<\/script>/);
ok(!!m, 'inline script extracted');
const src = m[1];

/* ---------------- 1. evaluate in a bare vm context ---------------- */
section('vm evaluation');
const registered = {};
let domTouched = false;
const boom = (name) => () => { domTouched = true; throw new Error('DOM API used at load time: ' + name); };
const sandbox = {
  document: {
    addEventListener: (type, fn) => { registered[type] = fn; },
    getElementById: boom('getElementById'),
    querySelector: boom('querySelector'),
    querySelectorAll: boom('querySelectorAll'),
    createElement: boom('createElement'),
    body: { classList: { toggle: boom('classList.toggle') } }
  },
  window: { addEventListener: boom('window.addEventListener'), devicePixelRatio: 1 },
  fetch: () => { throw new Error('fetch must not be called at load time'); },
  location: { protocol: 'file:', search: '' },
  setTimeout: () => 0, clearTimeout: () => {}, setInterval: () => 0, clearInterval: () => {},
  requestAnimationFrame: () => 0,
  console
};
vm.createContext(sandbox);
vm.runInContext(src, sandbox, { filename: 'index.html#inline-script' });

const P = sandbox.KVFLOW_PURE;
ok(!!P, 'globalThis.KVFLOW_PURE is exposed');
ok(typeof registered.DOMContentLoaded === 'function', 'a DOMContentLoaded handler is registered');
ok(!domTouched, 'no DOM API touched at load time');
ok(Object.keys(P).length > 30, 'KVFLOW_PURE exposes the pure surface');

/* ---------------- 2. formatting ---------------- */
section('formatting');
eq(P.fmtBytes(0), '0 B', 'fmtBytes 0');
eq(P.fmtBytes(917504), '896 KiB', 'fmtBytes page');
eq(P.fmtBytes(1073741824), '1.00 GiB', 'fmtBytes GiB');
eq(P.fmtInt(14400), '14,400', 'fmtInt');
eq(P.fmtPct(0.68, 1), '68.0%', 'fmtPct');
eq(P.fmtUs(4), '4 µs', 'fmtUs small');
eq(P.fmtUs(2400), '2.40 ms', 'fmtUs ms');
eq(P.fmtUptime(61234), '1m 01s', 'fmtUptime');
eq(P.fmtBytes(NaN), '–', 'fmtBytes NaN is a dash, not "NaN"');
eq(P.fmtInt(undefined), '–', 'fmtInt undefined is a dash');
eq(P.fmtPct(null), '–', 'fmtPct null is a dash');

/* ---------------- 3. normalisation / partial payloads ---------------- */
section('normalisation');
const doc = makeMetrics({ scale: 1 });
const nm = P.normalizeMetrics(doc);
eq(nm.tiers.map(t => t.kind), ['gpu', 'host', 'ssd', 'remote'], 'tiers normalised to gpu,host,ssd,remote');
eq(nm.tiers.length, 4, 'exactly four tiers');
eq(nm.tiers[3].enabled, false, 'remote tier is disabled');
eq(nm.counters.lookup_pages_hit, 612, 'counter passthrough');
eq(nm.io.engine, 'posix-pool', 'io.engine passthrough');
eq(nm.latency_us.lookup.p99, 21, 'percentile passthrough');
eq(nm.prefix_tree.tier_residency.host, 400, 'tier_residency passthrough');

eq(P.normalizeMetrics(null), null, 'null metrics -> null');
eq(P.normalizeMetrics([]), null, 'array metrics -> null');
eq(P.normalizeMetrics('{}'), null, 'string metrics -> null');
const partial = P.normalizeMetrics({ counters: { lookups: 5 }, tiers: [{ kind: 'host', hits: 3 }] });
eq(partial.tiers.length, 4, 'partial payload still yields four tiers');
eq(partial.tiers[1].hits, 3, 'partial tier field survives');
eq(partial.tiers[0].hits, 0, 'missing tier is zeroed');
eq(partial.counters.lookups, 5, 'partial counter survives');
eq(partial.counters.evictions, 0, 'missing counter is zeroed');
eq(partial.latency_us.store.p50, 0, 'missing latency is zeroed');
// tiers in the wrong order must still come back in contract order
const shuffled = P.normalizeMetrics({ tiers: [{ kind: 'remote' }, { kind: 'ssd' }, { kind: 'host' }, { kind: 'gpu' }] });
eq(shuffled.tiers.map(t => t.kind), ['gpu', 'host', 'ssd', 'remote'], 'tier order is repaired by kind');

/* ---------------- 4. KPI rates ---------------- */
section('kpi rates');
const k = P.kpiRates(nm);
ok(k.pageHitRate >= 0 && k.pageHitRate <= 1, 'page hit rate within [0,1]');
ok(k.tokenReuse >= 0 && k.tokenReuse <= 1, 'token reuse within [0,1]');
near(k.pageHitRate, 612 / 900, 1e-12, 'page hit rate = lookup_pages_hit / lookup_pages_probed');
near(k.tokenReuse, 9792 / 14400, 1e-12, 'token reuse = matched_tokens / lookup_tokens');
eq(P.kpiRates(P.normalizeMetrics({})).pageHitRate, null, 'no probes -> null hit rate');
const over = P.kpiRates(P.normalizeMetrics({ counters: { lookup_pages_probed: 10, lookup_pages_hit: 99 } }));
eq(over.pageHitRate, 1, 'a hit count above the probe count is clamped to 1');

/* ---------------- 5. counter deltas / series points ---------------- */
section('deltas and series points');
const { prev, cur } = makeMetricsPair();
ok(!P.detectReset(prev, cur).reset, 'a growing sample is not a reset');
eq(P.buildPoint(null, cur, cur.ts_unix_ms, 1000), null, 'no point without a baseline');
const pt = P.buildPoint(prev, cur, cur.ts_unix_ms, 1000);
ok(pt.hitRate >= 0 && pt.hitRate <= 1, 'interval hit rate within [0,1]');
near(pt.hitRate, (cur.counters.lookup_pages_hit - prev.counters.lookup_pages_hit) /
                 (cur.counters.lookup_pages_probed - prev.counters.lookup_pages_probed), 1e-12,
     'interval hit rate uses deltas, not lifetime totals');
ok(pt.readBps > 0, 'read bytes/s is positive');
ok(pt.writeBps > 0, 'write bytes/s is positive');
near(pt.readBps, (cur.counters.io_read_bytes - prev.counters.io_read_bytes) / 1.0, 1e-6,
     'read bytes/s = delta bytes / delta seconds');
ok(pt.hit_gpu > 0 && pt.hit_host > 0 && pt.hit_ssd > 0, 'per-tier hit deltas are non-zero');
eq(pt.hit_remote, 0, 'disabled tier contributes no hits');
eq(pt.lat_lookup_p50, cur.latency_us.lookup.p50, 'latency p50 is passed through');
eq(pt.lat_load_p99, cur.latency_us.load.p99, 'latency p99 is passed through');
eq(pt.lat_store_p50, cur.latency_us.store.p50, 'store p50 is passed through');
// no probes in the interval -> 0, never NaN
const idle = P.buildPoint(prev, P.normalizeMetrics(Object.assign({}, cur, {
  counters: Object.assign({}, cur.counters, { lookup_pages_probed: prev.counters.lookup_pages_probed })
})), cur.ts_unix_ms, 1000);
eq(idle.hitRate, 0, 'idle interval reports 0, not NaN');
ok(Number.isFinite(idle.readBps), 'idle interval keeps finite rates');

/* ---------------- 6. series downsample ---------------- */
section('series');
const s = new P.Series(300);
for (let i = 0; i < 1000; i++) {
  s.push({ t: 1000 * i, hitRate: i % 2, hit_gpu: 10, readBps: 100, lat_load_p50: 300 });
}
ok(s.pts.length >= 150 && s.pts.length <= 300, 'series length stays near the cap (' + s.pts.length + ')');
eq(s.pts.length <= 300, true, 'series never exceeds max points');
ok(s.pts[0].t < s.pts[s.pts.length - 1].t, 'history is downsampled, not truncated');
near(s.pts[s.pts.length - 1].t, 999000, 1000, 'the newest sample is still on the chart');
/* Each halving doubles the time a point covers, so a summed per-interval
 * count doubles too — the point is a count over a wider bucket, not an
 * average.  Rates (bytes/s, hit rate, percentiles) must stay put. */
ok(s.pts[0].hit_gpu > 10 && s.pts[0].hit_gpu % 10 === 0, 'per-interval counts are summed when downsampling');
eq(s.pts[0].readBps, 100, 'rates are averaged when downsampling');
eq(s.pts[0].hitRate, 0.5, 'hit rate is averaged when downsampling');
ok(s.pts.every(p => Object.keys(p).every(kk => Number.isFinite(p[kk]))), 'no NaN in the series');
// exact behaviour on a small series
const small = new P.Series(4);
for (let i = 0; i < 5; i++) small.push({ t: i, hitRate: i % 2, hit_host: 10 });
eq(small.pts.length, 3, '5 points with max 4 halve to 3');
eq(small.pts.map(p => p.hitRate), [0.5, 0.5, 0], 'rates averaged pairwise, odd tail kept');
eq(small.pts.map(p => p.hit_host), [20, 20, 10], 'counts summed pairwise, odd tail kept');
small.clear();
eq(small.pts.length, 0, 'clear() empties the series');

/* ---------------- 7. counter reset detection ---------------- */
section('reset detection');
const back = P.normalizeMetrics(Object.assign({}, cur, { uptime_ms: prev.uptime_ms - 5 }));
ok(P.detectReset(prev, back).reset, 'uptime going backwards is a reset');
const dec = P.normalizeMetrics(Object.assign({}, cur, {
  counters: Object.assign({}, cur.counters, { io_read_bytes: prev.counters.io_read_bytes - 1 })
}));
ok(P.detectReset(prev, dec).reset, 'a decreasing monotonic counter is a reset');
eq(P.detectReset(prev, dec).reason.includes('io_read_bytes'), true, 'reset reason names the counter');
const tierDec = P.normalizeMetrics(Object.assign({}, cur, {
  tiers: cur.tiers.map((t, i) => i === 1 ? Object.assign({}, t, { hits: prev.tiers[1].hits - 1 }) : t)
}));
ok(P.detectReset(prev, tierDec).reset, 'a decreasing tier counter is a reset');
const drain = P.normalizeMetrics(Object.assign({}, cur, {
  counters: Object.assign({}, cur.counters, { pending_writes: 0, queue_depth_peak: 1 })
}));
ok(!P.detectReset(prev, drain).reset, 'pending_writes / queue_depth_peak draining is NOT a reset');
const shrink = P.normalizeMetrics(Object.assign({}, cur, {
  tiers: cur.tiers.map((t, i) => i === 1 ? Object.assign({}, t, { pages: 1, used_bytes: 1 }) : t)
}));
ok(!P.detectReset(prev, shrink).reset, 'pages / used_bytes shrinking on eviction is NOT a reset');
ok(!P.detectReset(null, cur).reset, 'no baseline -> no reset');

/* ---------------- 8. tier string parsing ---------------- */
section('tier parsing');
eq(P.parseTiers('host,ssd'), ['host', 'ssd'], 'parseTiers');
eq(P.parseTiers('ssd,host'), ['host', 'ssd'], 'parseTiers canonicalises the order');
eq(P.parseTiers(''), [], 'parseTiers empty');
eq(P.parseTiers(undefined), [], 'parseTiers undefined');
eq(P.parseTiers('gpu,bogus'), ['gpu'], 'parseTiers drops unknown tiers');
eq(P.tierMask('gpu,remote'), 1 | 8, 'tierMask bits');
eq(P.parseTierSummary('host:4,ssd:4'), [{ kind: 'host', count: 4 }, { kind: 'ssd', count: 4 }], 'parseTierSummary');
eq(P.parseTierSummary('garbage'), [], 'parseTierSummary garbage');

/* ---------------- 9. tree normalisation + layout ---------------- */
section('tree layout');
const tree = makeTree({ count: 420 });
const nt = P.normalizeTree(tree);
eq(nt.nodes.length, 420, 'all tree nodes kept');
eq(nt.truncated, false, 'not truncated');
const lay = P.layoutTree(nt);
eq(lay.nodes.length, 420, 'layout covers every node');
ok(lay.nodes.every(n => Number.isFinite(n.x) && Number.isFinite(n.y) && Number.isFinite(n.r)),
   'no NaN coordinates');
ok(lay.nodes.every(n => n.r > 0), 'every node has a positive radius');
ok(Number.isFinite(lay.width) && lay.width > 0 && Number.isFinite(lay.height) && lay.height > 0,
   'layout box is finite and positive');
const byId = new Map(lay.nodes.map(n => [n.id, n]));
let roots = 0;
for (const n of lay.nodes) {
  if (n.parent === '') { roots++; continue; }
  const p = byId.get(n.parent);
  ok(!!p, 'parent of ' + n.id + ' is present in the layout');
  ok(n.x !== p.x, 'child x differs from parent x (' + n.id + ')');
  ok(n.y > p.y, 'child y is below parent y (' + n.id + ')');
  ok(n.depth > p.depth, 'child depth is greater than parent depth');
}
ok(roots >= 12, 'layout keeps every root (' + roots + ')');
eq(lay.edges.length, lay.nodes.length - roots, 'one edge per non-root node');
ok(lay.edges.every(e => Number.isFinite(e.x1) && Number.isFinite(e.x2)), 'edges are finite');
eq(new Set(lay.nodes.map(n => n.id)).size, lay.nodes.length, 'layout node ids are unique');

// a unary chain would stack parent and child vertically without the nudge
const chain = P.normalizeTree({ nodes: [
  { id: 'a', parent: '', depth: 0, children: 1, tiers: 'host', hits: 1, last_access_us: 1, bytes: 1 },
  { id: 'b', parent: 'a', depth: 1, children: 1, tiers: 'host', hits: 1, last_access_us: 1, bytes: 1 },
  { id: 'c', parent: 'b', depth: 2, children: 0, tiers: 'host', hits: 1, last_access_us: 1, bytes: 1 }
]});
const chainLay = P.layoutTree(chain);
eq(chainLay.edges.length, 2, 'chain has two edges');
ok(chainLay.nodes[1].x !== chainLay.nodes[0].x, 'unary chain child is nudged off its parent');
ok(chainLay.nodes[2].x !== chainLay.nodes[1].x, 'unary chain grandchild is nudged off its parent');

// defensive: a broken depth field and a dangling parent must not produce NaN
const broken = P.normalizeTree({ nodes: [
  { id: 'x', parent: '', depth: 5, children: 1, tiers: '', hits: 0, last_access_us: 0, bytes: 0 },
  { id: 'y', parent: 'x', depth: 1, children: 0, tiers: 'ssd', hits: 0, last_access_us: 0, bytes: 0 },
  { id: 'z', parent: 'missing', depth: 2, children: 0, tiers: 'ssd', hits: 0, last_access_us: 0, bytes: 0 }
]});
const brokenLay = P.layoutTree(broken);
ok(brokenLay.nodes.every(n => Number.isFinite(n.x) && Number.isFinite(n.y)), 'broken tree still lays out');
ok(brokenLay.nodes[1].y > brokenLay.nodes[0].y, 'inconsistent depth is repaired below the parent');
eq(brokenLay.nodes[2].parent, '', 'a dangling parent becomes a root');

// truncated response
const truncTree = P.normalizeTree(makeTree({ count: 900, max_nodes: 512 }));
eq(truncTree.truncated, true, 'truncated flag survives');
eq(truncTree.nodes.length, 512, 'truncated tree keeps max_nodes nodes');
const truncLay = P.layoutTree(truncTree);
ok(truncLay.nodes.every(n => Number.isFinite(n.x) && Number.isFinite(n.y)), 'truncated tree lays out cleanly');
// BFS truncation keeps parents: every non-root node's parent must be present
const ids = new Set(truncTree.nodes.map(n => n.id));
ok(truncTree.nodes.every(n => n.parent === '' || ids.has(n.parent)),
   'truncated tree is still connected near the roots');

// empty / junk trees
eq(P.layoutTree(null).nodes.length, 0, 'layout of null tree');
eq(P.layoutTree({ nodes: [] }).nodes.length, 0, 'layout of empty tree');
eq(P.normalizeTree({ nodes: [{ id: 'a' }, { id: 'a' }, null, 7] }).nodes.length, 1, 'duplicate/junk nodes dropped');

/* ---------------- 10. arc paths ---------------- */
section('arc paths');
const arc = P.arcPath(10, 20, 12, -Math.PI / 2, 0);
ok(arc.startsWith('M') && arc.includes('A') && !arc.includes('NaN'), 'arcPath is a valid path string');
eq(P.arcPath(NaN, 0, 1, 0, 1), '', 'arcPath rejects NaN');
eq(P.arcPath(0, 0, 0, 0, 1), '', 'arcPath rejects a zero radius');

/* ---------------- 11. axis ticks ---------------- */
section('ticks');
for (const [lo, hi] of [[0, 1], [0, 0], [0, 1234567], [-5, 5], [3, 3]]) {
  const t = P.niceTicks(lo, hi, 4, false);
  ok(t.length >= 1 && t.every(Number.isFinite), 'linear ticks finite for [' + lo + ',' + hi + ']');
  // a degenerate range is deliberately widened to lo..lo+1 so the axis exists
  const top = lo === hi ? hi + 1 : hi;
  ok(t.every(v => v >= lo - 1e-9 && v <= top + 1e-9), 'linear ticks inside the range for [' + lo + ',' + hi + ']');
}
const lt = P.niceTicks(1, 5000, 4, true);
ok(lt.length >= 2 && lt.every(Number.isFinite), 'log ticks finite');
ok(lt.every(v => v >= 1 && v <= 5000), 'log ticks inside the range');
eq(P.niceTicks(NaN, 1, 4, false), [], 'NaN range yields no ticks');

/* ---------------- 12. events ---------------- */
section('events');
const trace = makeTrace({ count: 400 });
const ntr = P.normalizeTrace(trace);
eq(ntr.events.length, 400, 'all events kept');
eq(ntr.last_seq, 440, 'last_seq passthrough');
ok(ntr.events.every((e, i) => i === 0 || e.seq > ntr.events[i - 1].seq), 'events are sorted by seq');
const types = new Set(ntr.events.map(e => e.type));
eq(types.size, 11, 'fixture covers all eleven event types');
for (const t of P.EVENT_TYPES) ok(types.has(t), 'fixture contains a ' + t + ' event');

const hits = P.filterEvents(ntr.events, ['page_hit'], '');
eq(hits.length, ntr.events.filter(e => e.type === 'page_hit').length, 'type filter returns the right subset');
ok(hits.every(e => e.type === 'page_hit'), 'type filter is exact');
const two = P.filterEvents(ntr.events, ['lookup', 'error'], '');
ok(two.every(e => e.type === 'lookup' || e.type === 'error'), 'multi-type filter');
eq(two.length, ntr.events.filter(e => e.type === 'lookup' || e.type === 'error').length, 'multi-type count');
eq(P.filterEvents(ntr.events, null, '').length, 400, 'null type filter returns everything');
const text = P.filterEvents(ntr.events, null, 'ssd');
ok(text.length > 0 && text.length < 400, 'text filter narrows the set');
ok(text.every(e => P.eventHaystack(e).includes('ssd')), 'text filter matches the haystack');
const both = P.filterEvents(ntr.events, ['page_hit'], 'ssd');
ok(both.every(e => e.type === 'page_hit' && P.eventHaystack(e).includes('ssd')), 'type + text filters combine');
eq(P.filterEvents(ntr.events, ['page_hit'], 'zzz-nothing').length, 0, 'no matches -> empty');
eq(P.filterEvents(ntr.events, ['page_hit'], 'REQ=R-7').length,
   P.filterEvents(ntr.events, ['page_hit'], 'r-7').length, 'text filter is case-insensitive');
eq(P.filterEvents(null, null, '').length, 0, 'filtering null is safe');

for (const t of P.EVENT_TYPES) {
  const e = ntr.events.find(x => x.type === t);
  const d = P.describeEvent(e);
  ok(typeof d === 'string' && d.length > 0 && !d.includes('undefined'), 'describeEvent(' + t + ') is a clean string');
}
ok(P.describeEvent(ntr.events.find(e => e.type === 'store')).includes('host:4,ssd:4'), 'store summary shows the tier mix');

// incremental append: no duplicates, cap trims the oldest
let buf = [];
buf = P.appendEvents(buf, ntr.events.slice(0, 300), 5000);
eq(buf.length, 300, 'first append');
buf = P.appendEvents(buf, ntr.events.slice(200, 400), 5000);   // overlapping replay
eq(buf.length, 400, 'overlapping replay does not duplicate');
eq(buf[buf.length - 1].seq, 440, 'newest seq after append');
ok(buf.every((e, i) => i === 0 || e.seq > buf[i - 1].seq), 'buffer stays sorted');
const capped = P.appendEvents(buf, [], 100);
eq(capped.length, 100, 'cap trims to the newest N');
eq(capped[0].seq, buf[300].seq, 'cap keeps the newest events');

// normalisation edge cases
eq(P.normalizeTrace(null), null, 'null trace -> null');
eq(P.normalizeTrace({}).events.length, 0, 'empty trace object');
eq(P.normalizeTrace({ events: 'nope' }).events.length, 0, 'non-array events');
eq(P.normalizeTrace({ events: [{ seq: 3, type: 'io' }] }).last_seq, 3, 'last_seq derived when absent');
eq(P.normalizeTrace({ events: [null, 5, { seq: 1, type: 'io' }] }).events.length, 1, 'junk events dropped');
eq(P.normalizeTrace({ events: [{ seq: 2, type: 'io' }, { seq: 1, type: 'io' }] }).events[0].seq, 1,
   'out-of-order events are sorted');
const dropped = P.normalizeTrace(makeTrace({ count: 10, dropped: 17 }));
eq(dropped.dropped, 17, 'dropped passthrough');

/* ---------------- 13. synthetic demo source ---------------- */
section('demo source');
const demo = P.createDemo(42);
const now = Date.now();
const d1 = demo.metrics(now);
const d2 = demo.metrics(now + 1000);
eq(d1.tiers.map(t => t.kind), ['gpu', 'host', 'ssd', 'remote'], 'demo has four tiers');
ok(d2.counters.lookups > d1.counters.lookups, 'demo counters advance');
ok(d2.uptime_ms > d1.uptime_ms, 'demo uptime advances');
ok(!P.detectReset(d1, d2).reset, 'demo never looks like a reset');
const dpt = P.buildPoint(d1, d2, d2.ts_unix_ms, 1000);
ok(dpt.hitRate >= 0 && dpt.hitRate <= 1, 'demo hit rate within [0,1]');
ok(P.kpiRates(d2).pageHitRate <= 1, 'demo lifetime hit rate within [0,1]');
const dtree = P.normalizeTree(demo.tree(512));
eq(dtree.truncated, true, 'demo tree is truncated at 512 nodes');
eq(dtree.nodes.length, 512, 'demo tree honours max_nodes');
ok(dtree.nodes.every(n => n.parent === '' || dtree.nodes.some(x => x.id === n.parent)),
   'demo tree is connected');
const dtr = P.normalizeTrace(demo.trace(0, 500));
ok(dtr.events.length > 0, 'demo trace produces events');
ok(dtr.events.every((e, i) => i === 0 || e.seq > dtr.events[i - 1].seq), 'demo trace seq increases');
const more = P.normalizeTrace(demo.trace(dtr.last_seq, 500));
ok(more.events.every(e => e.seq > dtr.last_seq), 'demo honours since=');

/* ---------------- 14. a full dashboard cycle on real fixtures ---------------- */
section('end to end');
const series = new P.Series(300);
let prevM = null;
for (let i = 0; i < 60; i++) {
  const mm = P.normalizeMetrics(makeMetrics({ scale: 1 + i * 0.37, ts_unix_ms: 1733817600000 + i * 1000,
                                              uptime_ms: 60000 + i * 1000 }));
  const p = P.buildPoint(prevM, mm, mm.ts_unix_ms, 1000);
  if (p) series.push(p);
  prevM = mm;
}
eq(series.pts.length, 59, 'one point per interval after the first');
ok(series.pts.every(p => p.hitRate >= 0 && p.hitRate <= 1), 'every charted hit rate within [0,1]');
ok(series.pts.every(p => Object.values(p).every(Number.isFinite)), 'every charted value is finite');
eq(series.values('hit_gpu').length, series.pts.length, 'series length matches for the tier chart');
eq(series.values('readBps').length, series.pts.length, 'series length matches for the io chart');
eq(series.values('lat_load_p99').length, series.pts.length, 'series length matches for the latency chart');
const fullTree = P.layoutTree(P.normalizeTree(makeTree({ count: 512 })));
ok(fullTree.nodes.length === 512 && fullTree.nodes.every(n => Number.isFinite(n.x)), '512-node layout is clean');

/* ---------------- report ---------------- */
console.log('');
if (failures.length) {
  console.log('FAIL — ' + failures.length + ' assertion(s) failed, ' + pass + ' passed');
  for (const f of failures) console.log('  ✗ ' + f);
  process.exit(1);
}
console.log('PASS — ' + pass + ' assertions, 0 failures');
