// Optional browser smoke test for the DOM half of index.html.
//
//   node test/test_browser.mjs
//
// Skips itself (exit 0) when playwright + a chromium build are not installed.
// It boots test/fixture_server.mjs on port 9112 and drives the real page:
// polls, rendering, filters, tree zoom, pause, demo mode, export, the
// file:// + ?api= path and the offline state.

import { spawn } from 'node:child_process';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const PORT = 9112;

function loadPlaywright() {
  const tries = [
    createRequire(import.meta.url),
    createRequire(path.join(path.dirname(path.dirname(process.execPath)), 'lib', 'node_modules') + path.sep)
  ];
  for (const r of tries) {
    try { return r('playwright'); } catch (e) { /* try the next location */ }
  }
  return null;
}
const pw = loadPlaywright();
if (!pw) { console.log('SKIP — playwright not installed'); process.exit(0); }

let pass = 0;
const failures = [];
const ok = (c, m) => { if (c) pass++; else failures.push(m); };
const eq = (a, b, m) => ok(JSON.stringify(a) === JSON.stringify(b), m + ' (got ' + JSON.stringify(a) + ')');

const server = spawn(process.execPath, [path.join(ROOT, 'test', 'fixture_server.mjs'), String(PORT)],
  { cwd: ROOT, stdio: 'ignore' });
const stopServer = () => { try { server.kill(); } catch (e) { /* already gone */ } };
process.on('exit', stopServer);

async function waitPort() {
  for (let i = 0; i < 50; i++) {
    try {
      const r = await fetch('http://127.0.0.1:' + PORT + '/api/health');
      if (r.ok) return;
    } catch (e) { /* not up yet */ }
    await new Promise(r => setTimeout(r, 100));
  }
  throw new Error('fixture server did not start');
}

let browser;
try {
  await waitPort();
  browser = await pw.chromium.launch();
  const ctx = await browser.newContext({ viewport: { width: 1500, height: 1900 }, acceptDownloads: true });
  const page = await ctx.newPage();
  const errors = [];
  // The offline check deliberately points at a dead port, so connection
  // refusals are expected there; everything else is a real error.
  const real = (t) => !/ERR_CONNECTION_REFUSED|ERR_EMPTY_RESPONSE/.test(t);
  page.on('console', m => { if (m.type() === 'error' && real(m.text())) errors.push(m.text()); });
  page.on('pageerror', e => errors.push('pageerror: ' + e.message));

  await page.goto('http://127.0.0.1:' + PORT + '/');
  await page.waitForTimeout(7500);       // metrics @1s, tree @5s

  if (process.env.SCREENSHOT) await page.screenshot({ path: process.env.SCREENSHOT, fullPage: true });

  console.log('  · initial render');
  eq(await page.locator('#status-dot').getAttribute('class'), 'dot ok', 'status dot is green');
  eq(await page.locator('.kpi').count(), 6, 'six KPI cards');
  eq(await page.locator('#tier-body tr').count(), 4, 'four tier rows');
  eq(await page.locator('#badges .badge').count(), 11, 'capability badges rendered');
  ok((await page.locator('#tree g.node').count()) > 100, 'prefix tree drew nodes');
  ok((await page.locator('#tree path').count()) > 100, 'prefix tree drew edges/ring arcs');
  ok((await page.locator('#ev-inner .ev-row').count()) > 0, 'event rows rendered');
  eq(await page.locator('#chips .chip').count(), 12, 'all chip + 11 type chips');
  ok((await page.locator('#tree-info').innerText()).includes('TRUNCATED'), 'truncated tree is labelled');
  ok((await page.locator('#banner').getAttribute('class')).indexOf('show') < 0, 'no banner when healthy');

  const painted = await page.evaluate(() => {
    let n = 0;
    for (const id of ['c-hit', 'c-tierhit', 'c-io', 'c-lat']) {
      const c = document.getElementById(id);
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
    }
    return n;
  });
  ok(painted > 500, 'all four canvases have pixels (' + painted + ')');

  console.log('  · interactions');
  const shownBefore = await page.locator('#ev-count').innerText();
  const rowsBefore = await page.locator('#ev-inner .ev-row').count();
  await page.locator('#chips .chip[data-type="page_hit"]').click();
  await page.waitForTimeout(200);
  const afterChip = await page.locator('#ev-count').innerText();
  const shown = s => Number(/(\d+)\s+shown/i.exec(s)[1]);
  ok(shown(afterChip) < shown(shownBefore), 'chip toggling re-filters (' + shownBefore + ' -> ' + afterChip + ')');
  await page.locator('#chips .chip[data-type="__all"]').click();
  await page.locator('#ev-filter').fill('ssd');
  await page.waitForTimeout(300);
  const filtered = await page.locator('#ev-inner .ev-row').count();
  ok(filtered > 0 && filtered <= rowsBefore, 'text filter narrows the table (' + filtered + ' rows)');
  await page.locator('#ev-inner .ev-row').first().dispatchEvent('mousedown');
  ok((await page.locator('#ev-detail').innerText()).includes('"seq"'), 'clicking a row fills the detail panel');
  await page.locator('#ev-clear').click();

  const vb0 = await page.locator('#tree').getAttribute('viewBox');
  await page.locator('#tree').hover({ position: { x: 400, y: 200 } });
  await page.mouse.wheel(0, -400);
  await page.waitForTimeout(200);
  const vb1 = await page.locator('#tree').getAttribute('viewBox');
  ok(vb0 !== vb1, 'wheel zooms the tree');
  await page.locator('#btn-fit').click();
  const vbFit = await page.locator('#tree').getAttribute('viewBox');
  const wOf = s => Number(s.split(' ')[2]);
  ok(vbFit.startsWith('0.0 0.0'), 'Fit returns to the top-left corner');
  ok(wOf(vbFit) >= wOf(vb0), 'Fit shows at least as much as the initial view');
  ok((await page.locator('#tree-mini #mini-vp').count()) === 1, 'minimap shows a viewport rectangle');
  ok((await page.locator('#tree-mini rect').count()) > 100, 'minimap draws the whole tree');

  await page.locator('#btn-pause').click();
  eq(await page.locator('#status-dot').getAttribute('class'), 'dot warn', 'pause turns the dot amber');
  const up1 = await page.locator('#uptime').innerText();
  await page.waitForTimeout(2500);
  eq(await page.locator('#uptime').innerText(), up1, 'nothing polls while paused');
  await page.locator('#btn-pause').click();

  const [dl] = await Promise.all([
    page.waitForEvent('download', { timeout: 8000 }),
    page.locator('#btn-export').click()
  ]);
  ok(/kvflow-snapshot-\d+\.json/.test(dl.suggestedFilename()), 'export downloads a snapshot json');
  const dlPath = await dl.path();
  const { readFileSync } = await import('node:fs');
  const snap = JSON.parse(readFileSync(dlPath, 'utf8'));
  eq(snap.schema, 1, 'snapshot has schema 1');
  ok(!!snap.metrics && !!snap.trace && !!snap.tree, 'snapshot carries metrics, trace and tree');

  console.log('  · demo mode');
  await page.locator('#chk-demo').check();
  await page.waitForTimeout(2500);
  ok((await page.locator('#banner').innerText()).includes('SYNTHETIC DEMO DATA'), 'demo mode is labelled');
  eq(await page.locator('#ns').innerText(), 'demo-synthetic', 'demo namespace is obvious');
  await page.locator('#chk-demo').uncheck();

  console.log('  · offline');
  await page.goto('http://127.0.0.1:' + PORT + '/?api=http://127.0.0.1:9199');
  await page.waitForTimeout(2500);
  ok((await page.locator('#banner').innerText()).includes('engine offline'), 'offline banner appears');
  eq(await page.locator('#status-dot').getAttribute('class'), 'dot bad', 'offline dot is red');
  await page.locator('#banner-demo').click();
  await page.waitForTimeout(1500);
  ok((await page.locator('#banner').innerText()).includes('SYNTHETIC'), 'offline banner offers demo data');

  console.log('  · file:// with ?api=');
  const filePage = await ctx.newPage();
  filePage.on('pageerror', e => errors.push('file:// pageerror: ' + e.message));
  await filePage.goto('file://' + path.join(ROOT, 'index.html') + '?api=http://127.0.0.1:' + PORT);
  await filePage.waitForTimeout(4000);
  eq(await filePage.locator('#status-dot').getAttribute('class'), 'dot ok', 'file:// page polls the engine over CORS');
  ok((await filePage.locator('.kpi').count()) === 6, 'file:// page renders KPIs');

  ok(errors.length === 0, 'no console/page errors: ' + errors.slice(0, 3).join(' | '));
} catch (e) {
  failures.push('exception: ' + (e && e.stack ? e.stack.split('\n').slice(0, 3).join(' ') : e));
} finally {
  if (browser) await browser.close();
  stopServer();
}

console.log('');
if (failures.length) {
  console.log('FAIL — ' + failures.length + ' failed, ' + pass + ' passed');
  for (const f of failures) console.log('  ✗ ' + f);
  process.exit(1);
}
console.log('PASS — ' + pass + ' browser assertions, 0 failures');
