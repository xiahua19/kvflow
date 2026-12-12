// Pushes payloads from a *live* kvflow engine through the dashboard's own
// normalisers, so the page is checked against the real schema rather than
// against fixtures that were written from the same document.
//
//   python3 web/test/dump_live.py /tmp/kvflow-live
//   node web/test/test_live.mjs /tmp/kvflow-live
//
// The engine must be built first (`make lib`), because dump_live.py drives it
// through the Python ctypes layer.

import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const dir = process.argv[2] || '/tmp/kvflow-live';
const HTML_PATH = fileURLToPath(new URL('../index.html', import.meta.url));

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
function readJson(name) {
  return JSON.parse(readFileSync(path.join(dir, name + '.json'), 'utf8'));
}

/* ---------------- the page, evaluated without a DOM ---------------- */
const html = readFileSync(HTML_PATH, 'utf8');
const src = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const boom = (name) => () => { throw new Error('DOM API used at load time: ' + name); };
const sandbox = {
  document: {
    addEventListener: () => {},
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
ok(!!P, 'the page exposes KVFLOW_PURE');

/* ---------------- the engine served the page itself ---------------- */
const served = readFileSync(path.join(dir, 'index.html'), 'utf8');
eq(served.length, html.length, 'the engine serves the same index.html byte for byte');
ok(served === html, 'served page is identical to web/index.html');

/* ---------------- health ---------------- */
const health = readJson('health');
eq(health, { ok: true, schema: 1 }, '/api/health matches what the page expects');

/* ---------------- metrics ---------------- */
const rawMetrics = readJson('metrics');
const m = P.normalizeMetrics(rawMetrics);
ok(m !== null, 'the live metrics payload normalises');
eq(m.tiers.map(t => t.kind), ['gpu', 'host', 'ssd', 'remote'], 'four tiers in contract order');
eq(m.tiers.length, 4, 'four tiers');
ok(m.tiers.some(t => t.enabled), 'at least one tier is enabled');
eq(m.namespace, rawMetrics.namespace, 'namespace passthrough');
eq(m.layout.page_bytes, rawMetrics.layout.page_bytes, 'layout.page_bytes passthrough');
ok(m.counters.lookup_pages_probed >= m.counters.lookup_pages_hit, 'probed >= hit');
ok(m.counters.store_pages > 0, 'the workload stored pages');
ok(m.counters.evictions > 0, 'the workload evicted pages');
eq(m.io.engine, rawMetrics.io.engine, 'io.engine passthrough');
ok(typeof m.memory.hugepage_active === 'boolean', 'memory.hugepage_active is a boolean');
ok(m.prefix_tree.pages > 0, 'the prefix tree has pages');

const rates = P.kpiRates(m);
ok(rates.pageHitRate === null || (rates.pageHitRate >= 0 && rates.pageHitRate <= 1),
   'page hit rate is null or within [0,1]');
ok(rates.tokenReuse === null || (rates.tokenReuse >= 0 && rates.tokenReuse <= 1),
   'token reuse is null or within [0,1]');

const point = P.buildPoint(m, m, m.ts_unix_ms, 1000);
ok(point === null || Object.values(point).every(v => v === null || Number.isFinite(v)),
   'a series point built from the live payload is finite');
ok(!P.detectReset(m, m).reset, 'the same sample twice is not a reset');
eq(P.fmtBytes(m.layout.page_bytes).length > 0, true, 'page size formats');
eq(P.fmtUptime(m.uptime_ms).length > 0, true, 'uptime formats');

/* ---------------- trace ---------------- */
const rawTrace = readJson('trace');
const t = P.normalizeTrace(rawTrace);
ok(t !== null, 'the live trace payload normalises');
ok(t.events.length > 0, 'the trace has events');
ok(t.events.every((e, i) => i === 0 || e.seq > t.events[i - 1].seq), 'events are sorted by seq');
const seen = new Set(t.events.map(e => e.type));
for (const type of seen) ok(P.EVENT_TYPES.includes(type), 'event type "' + type + '" is known to the page');
for (const type of P.EVENT_TYPES) {
  const e = t.events.find(x => x.type === type);
  if (!e) continue;
  const d = P.describeEvent(e);
  ok(typeof d === 'string' && d.length > 0 && !d.includes('undefined'),
     'describeEvent(' + type + ') is a clean string');
}
eq(P.filterEvents(t.events, null, '').length, t.events.length, 'no filter keeps every event');
ok(P.filterEvents(t.events, ['store'], '').every(e => e.type === 'store'), 'type filter is exact');
const appended = P.appendEvents([], t.events, 5000);
eq(appended.length, t.events.length, 'append keeps every live event');
ok(appended.every((e, i) => i === 0 || e.seq > appended[i - 1].seq), 'appended buffer stays sorted');

/* ---------------- tree ---------------- */
const rawTree = readJson('tree');
const tree = P.normalizeTree(rawTree);
ok(tree !== null, 'the live tree payload normalises');
ok(tree.nodes.length > 0, 'the tree has nodes');
eq(tree.truncated, rawTree.truncated, 'truncated passthrough');
const ids = new Set(tree.nodes.map(n => n.id));
for (const n of tree.nodes) {
  ok(n.parent === '' || ids.has(n.parent), 'node ' + n.id + ' has a live parent');
  ok(Array.isArray(P.parseTiers(n.tiers)), 'tiers parse for node ' + n.id);
}
const lay = P.layoutTree(tree);
eq(lay.nodes.length, tree.nodes.length, 'layout covers every live node');
ok(lay.nodes.every(n => Number.isFinite(n.x) && Number.isFinite(n.y) && Number.isFinite(n.r)),
   'no NaN coordinates from real data');
ok(Number.isFinite(lay.width) && lay.width > 0 && Number.isFinite(lay.height) && lay.height > 0,
   'layout box is finite and positive');

/* ---------------- snapshot ---------------- */
const snap = readJson('snapshot');
ok(P.normalizeMetrics(snap.metrics) !== null, 'snapshot.metrics normalises');
ok(P.normalizeTrace(snap.trace) !== null, 'snapshot.trace normalises');
ok(P.normalizeTree(snap.tree) !== null, 'snapshot.tree normalises');

/* ---------------- report ---------------- */
console.log('live payload: %d events, %d tree nodes, %d pages cached, %d evictions',
  t.events.length, tree.nodes.length, m.prefix_tree.pages, m.counters.evictions);
console.log('event types seen: ' + [...seen].sort().join(', '));
if (failures.length) {
  for (const f of failures) console.log('  FAIL ' + f);
  console.log('FAIL — ' + pass + ' assertions passed, ' + failures.length + ' failed');
  process.exit(1);
}
console.log('PASS — ' + pass + ' assertions, 0 failures');
