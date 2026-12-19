import test from 'node:test';
import assert from 'node:assert/strict';
import { ASSETS, STRATEGIES, capitalAmounts, formatDate, formatMonth, halfStepAllocation, loadPublication, validatePublication } from '../web/publication.mjs';

function fixture() {
  const dates = Array.from({ length:25 }, (_, i) => new Date(Date.UTC(2024, i, 0)).toISOString().slice(0, 10));
  const series = Object.fromEntries(STRATEGIES.map(({ id }, n) => [id, dates.map((_, i) => 1 + i * (n + 1) / 100)]));
  return {
    manifest: { schema_version:1, release_id:'20260101T120000_aabbccdd', created_at:'2026-01-01T12:00:00Z', model_metadata:{ dataset_start:'2018-01-31', dataset_end:'2025-12-31', trained_at:'2026-01-01T10:00:00Z' }, files:{ prediction:'prediction.json', holdout:'holdout.json', equity_curves:'equity-curves.json' } },
    prediction: { month:'2026-01', allocation:{ arg:0.1, ced:0.5, sp500:0.3, gold:0.1 }, prediction:{ signal_date:'2025-12-31', target_period:'2026-01' } },
    report: { risk_free_rate:0, training_end:dates[0], holdout_start:dates[1], holdout_end:dates.at(-1), holdout_months:24, results:STRATEGIES.map(({ id }) => ({ strategy:id, total_return:series[id].at(-1) - 1, final_value:series[id].at(-1), sharpe:1.25, cagr:0.15 })) },
    curves: { dates, series },
  };
}
const check = data => validatePublication(data.manifest, data.prediction, data.report, data.curves);

test('version-1 publication has all six aligned strategies', () => {
  const data = fixture();
  assert.equal(check(data).report.holdout_months, 24);
  assert.equal(check(data).curves.dates.length, 25);
});

test('incompatible or inconsistent files are rejected', () => {
  const changes = [
    data => { data.manifest.schema_version = 2; },
    data => { data.manifest.model_metadata.trained_at = null; },
    data => { data.manifest.model_metadata.dataset_start = 'invalid'; },
    data => { data.report.risk_free_rate = 0.05; },
    data => { data.prediction.month = '2025-12'; },
    data => { data.prediction.allocation.gold = -0.1; },
    data => { data.prediction.allocation.arg = NaN; },
    data => { data.prediction.allocation.arg = 0.9; },
    data => { data.report.results.pop(); },
    data => { data.report.results[0].sharpe = Infinity; },
    data => { data.curves.dates[1] = data.curves.dates[0]; },
    data => { data.curves.series.model_b.pop(); },
    data => { data.curves.series.model_b[3] = null; },
    data => { data.curves.series.model_b[0] = 0; },
    data => { data.curves.series.model_b[24] += 0.1; },
    data => { data.report.holdout_end = '2026-01-31'; },
  ];
  changes.forEach(change => { const data = fixture(); change(data); assert.throws(() => check(data)); });
});

test('capital calculations preserve cents, including zeros and rounding', () => {
  const allocation = fixture().prediction.allocation;
  for (const value of [0, 0.01, 100000.01, 999999999999.99]) {
    const amounts = capitalAmounts(value, allocation);
    assert.equal(ASSETS.reduce((sum, { id }) => sum + Math.round(amounts[id] * 100), 0), Math.round(value * 100));
    assert.ok(Object.values(amounts).every(amount => amount >= 0));
  }
  assert.deepEqual(capitalAmounts(123.45, { arg:0, ced:0, sp500:0, gold:1 }), { arg:0, ced:0, sp500:0, gold:123.45 });
  for (const value of ['', ' ', -1, 'invalid', Infinity, 1e13]) assert.equal(capitalAmounts(value, allocation), null);
});

test('dates and months are displayed in Spanish without shifting month-end', () => {
  assert.match(formatDate('2025-12-31'), /31.*dic.*2025/);
  assert.equal(formatMonth('2026-01'), 'enero de 2026');
});

test('half step uses entered pre-trade weights only when they sum to 100', () => {
  const target = { arg:0, ced:0, sp500:0, gold:1 };
  const weights = halfStepAllocation({ arg:'40', ced:'20', sp500:'20', gold:'20' }, target);
  assert.deepEqual(weights, { arg:0.2, ced:0.1, sp500:0.1, gold:0.6 });
  for (const arg of ['', '-1', '50']) {
    assert.equal(halfStepAllocation({ arg, ced:'20', sp500:'20', gold:'20' }, target), null);
  }
});

test('loading reads current once then four fixed versioned GET files', async () => {
  const data = fixture();
  const files = { 'current.json':{schema_version:1,release_id:data.manifest.release_id}, 'manifest.json':data.manifest, 'prediction.json':data.prediction, 'holdout.json':data.report, 'equity-curves.json':data.curves };
  const requests = [];
  const loaded = await loadPublication('http://localhost/data/', async (url, options) => {
    requests.push({ url:String(url), options });
    return { ok:true, json:async () => files[url.pathname.split('/').at(-1)] };
  });
  assert.equal(loaded.prediction.month, '2026-01');
  assert.equal(requests.length, 5);
  assert.ok(requests.every(({ url, options }) => url.startsWith('http://localhost/data/') && !options.method));
  assert.equal(requests[0].options.cache, 'no-store');
  assert.ok(requests.slice(1).every(({url,options}) => url.includes(`/releases/${data.manifest.release_id}/`) && options.cache === 'default'));
});

test('missing files and external manifest paths fail closed', async () => {
  await assert.rejects(loadPublication('http://localhost/data/', async () => ({ ok:false })));
  const data = fixture(); data.manifest.files.prediction = 'https://example.com/file.json';
  let requests = 0;
  await assert.rejects(loadPublication('http://localhost/data/', async () => {
    requests++; return { ok:true, json:async () => data.manifest };
  }));
  assert.equal(requests, 2);
});

test('activation during loading cannot mix releases and reload reads new current', async () => {
  const data = fixture();
  const first = data.manifest.release_id, second = '20260102T120000_deadbeef';
  let active = first, pointers = 0;
  const paths = [];
  const request = async url => {
    paths.push(url.pathname);
    if (url.pathname.endsWith('/current.json')) {
      pointers++;
      const selected = active; active = second;
      return {ok:true,json:async()=>({schema_version:1,release_id:selected})};
    }
    const files = {'manifest.json':{...data.manifest,release_id:url.pathname.includes(first)?first:second},'prediction.json':data.prediction,'holdout.json':data.report,'equity-curves.json':data.curves};
    return {ok:true,json:async()=>files[url.pathname.split('/').at(-1)]};
  };
  const loaded = await loadPublication('http://localhost/data/', request);
  assert.equal(loaded.manifest.release_id, first);
  assert.equal(pointers,1);
  assert.ok(paths.slice(1).every(path=>path.includes(first)));
  const refreshed = await loadPublication('http://localhost/data/', request);
  assert.equal(refreshed.manifest.release_id,second);
});

test('invalid pointers and mismatched version identity fail before data requests', async () => {
  for (const id of ['../model','https://example.com','',null]) {
    let requests=0;
    await assert.rejects(loadPublication('http://localhost/data/',async()=>{
      requests++; return {ok:true,json:async()=>({schema_version:1,release_id:id})};
    }));
    assert.equal(requests,1);
  }
  const data=fixture(); let requests=0;
  await assert.rejects(loadPublication('http://localhost/data/',async url=>{
    requests++;
    return {ok:true,json:async()=>url.pathname.endsWith('/current.json')
      ? {schema_version:1,release_id:'20260102T120000_deadbeef'} : data.manifest};
  }));
  assert.equal(requests,2);
});
