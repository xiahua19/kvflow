// Tiny stand-in for the kvflow engine's observability HTTP server.
//
//   node test/fixture_server.mjs [port]        (default 9111)
//
// Serves web/index.html at / and the JSON routes from test/fixtures.mjs, with
// the same headers the real engine uses (application/json; charset=utf-8 and
// Access-Control-Allow-Origin: *).  Counters advance with wall-clock time so
// the dashboard's charts actually move; the trace grows as `since` advances.
//
// This is fixture data, not real engine telemetry.

import http from 'node:http';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { makeMetrics, makeTrace, makeTree } from './fixtures.mjs';

const PORT = Number(process.argv[2]) || 9111;
const HTML = readFileSync(fileURLToPath(new URL('../index.html', import.meta.url)), 'utf8');
const T0 = Date.now();

// A fixed pool of 5000 events; the server reveals more of it over time.
const TRACE_POOL = makeTrace({ count: 5000, first_seq: 1, seed: 3 });
const TREE_POOL = makeTree({ count: 900, max_nodes: 5000, seed: 5 });

function clampInt(raw, def, lo, hi) {
  const n = Number(raw);
  if (raw === null || raw === '' || !Number.isFinite(n)) return def;   // malformed -> default
  return Math.max(lo, Math.min(hi, Math.floor(n)));
}
function json(res, obj, code) {
  const body = JSON.stringify(obj);
  res.writeHead(code || 200, {
    'Content-Type': 'application/json; charset=utf-8',
    'Access-Control-Allow-Origin': '*',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store'
  });
  res.end(body);
}

function currentMetrics() {
  const now = Date.now();
  const elapsed = (now - T0) / 1000;
  // 0.37 scale units per second: every monotonic counter grows, so the
  // dashboard sees non-zero deltas on every poll.
  return makeMetrics({
    scale: 1 + elapsed * 0.37,
    ts_unix_ms: now,
    uptime_ms: Math.round(now - T0),
    pending_writes: Math.floor(elapsed * 3) % 17
  });
}
function currentTrace(since, limit) {
  const elapsed = (Date.now() - T0) / 1000;
  const newest = Math.min(TRACE_POOL.last_seq, 200 + Math.floor(elapsed * 40));
  const events = [];
  for (const e of TRACE_POOL.events) {
    if (e.seq > since && e.seq <= newest) {
      events.push(e);
      if (events.length >= limit) break;
    }
  }
  return { schema: 1, events, last_seq: newest, dropped: 0 };
}
function currentTree(maxNodes) {
  // Same truncation rule as the engine: keep the BFS prefix, report truncated.
  return {
    schema: 1,
    truncated: TREE_POOL.nodes.length > maxNodes,
    max_nodes: maxNodes,
    nodes: TREE_POOL.nodes.slice(0, maxNodes)
  };
}

const server = http.createServer((req, res) => {
  let url;
  try { url = new URL(req.url, 'http://localhost'); }
  catch (e) { return json(res, { error: 'not found' }, 404); }
  const q = url.searchParams;

  switch (url.pathname) {
    case '/':
    case '/index.html': {
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Access-Control-Allow-Origin': '*',
        'Content-Length': Buffer.byteLength(HTML),
        'Cache-Control': 'no-store'
      });
      return res.end(HTML);
    }
    case '/api/health':
      return json(res, { ok: true, schema: 1 });
    case '/api/metrics':
      return json(res, currentMetrics());
    case '/api/trace':
      return json(res, currentTrace(clampInt(q.get('since'), 0, 0, Number.MAX_SAFE_INTEGER),
                                    clampInt(q.get('limit'), 200, 1, 5000)));
    case '/api/tree':
      return json(res, currentTree(clampInt(q.get('max_nodes'), 512, 1, 5000)));
    case '/api/snapshot':
      return json(res, {
        schema: 1,
        metrics: currentMetrics(),
        trace: currentTrace(0, 500),
        tree: currentTree(512)
      });
    default:
      return json(res, { error: 'not found' }, 404);
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log('kvflow fixture server (FIXTURE DATA, not a real engine)');
  console.log('  dashboard : http://127.0.0.1:' + PORT + '/');
  console.log('  metrics   : http://127.0.0.1:' + PORT + '/api/metrics');
  console.log('  trace     : http://127.0.0.1:' + PORT + '/api/trace?since=0&limit=500');
  console.log('  tree      : http://127.0.0.1:' + PORT + '/api/tree?max_nodes=512');
  console.log('  snapshot  : http://127.0.0.1:' + PORT + '/api/snapshot');
});
