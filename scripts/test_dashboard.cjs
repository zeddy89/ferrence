// Offline browser regression test for both embedded dashboards.
// See docs/api-and-dashboard.md for setup. No GPU, model, server or auth required.
const assert = require('node:assert/strict');
const path = require('node:path');
const { readFileSync } = require('node:fs');
const { chromium } = require('playwright-core');

const origin = 'http://ferrence.test';
const baseDir = path.resolve(__dirname, '..');
const model = 'Qwen4-35B-A3B-NVFP4';

// TP2 also builds from its own directory, so both crates carry the static files.
for (const asset of ['app.css', 'app.js', 'assets/emblem.png', 'assets/hero-bg.webp']) {
  const a = readFileSync(path.join(baseDir, 'web', asset));
  const b = readFileSync(path.join(baseDir, 'tp2/web', asset));
  assert(a.equals(b), 'Embedded files differ for ' + asset);
}

function fixture(tick = 0) {
  const rate = 490 + 134 * Math.sin(tick * 1.9);
  const recent = Array.from({ length: 20 }, (_, i) => ({
    id: 'req-' + (20 - i), model, endpoint: 'chat', time_hms: '09:16:' + (59 - i),
    prompt_tokens: 4000 - i * 100, cached_tokens: 500, output_tokens: 600 + i * 50,
    decode_tps: 632 - i * 10, prefill_tps: 7600, prefill_s: 0.45, duration_s: 1.8,
    finish_reason: i % 3 === 0 ? 'tool_calls' : 'stop', copy_hits: i % 7,
    dflash_accept: i === 1 ? 0 : 6 - i / 5,
  }));
  const sequence = Array.from({ length: 60 }, (_, i) => 450 + 90 * Math.sin(i + Math.floor(tick / 4)));
  const gpus = [0, 1].map(i => ({
    name: 'GPU ' + i, index: i, is_hot: !i, vram_used_gib: 14, vram_total_gib: 16,
    power_w: 220, power_limit_w: 350, temp_c: 65, util_pct: 70, experts_held: 5120,
  }));
  const heat = Array.from({ length: 10240 }, (_, i) => (i * 97 + tick * 31) % 256);
  return {
    state: 'Generating', active_model_id: model, models: [{ id: model, name: model + ' · TP=2 C8' }],
    mode: 'TP=2 NVFP4', host: 'test.local', max_ctx: 1048576, kv_quant: 'q8', runtime: 'CUDA TP=2',
    version: 'Test', model_name: model, max_batch: 2048, regime: 'TP=2 Peer', uptime_s: 2000 + tick / 4,
    requests_served: 20, tokens_written: 20000, prompt_tokens_total: 65000, reused_from_cache_total: 6000,
    avg_decode_tps: 530, avg_prefill_tps: 8192, time_reading_s: 8, time_generating_s: 38,
    active: {
      id: 'req-21', endpoint: 'chat', model, prompt_tokens: 12345, cached_tokens: 500, max_tokens: 32768,
      output_tokens: 1000 + 120 * tick, ctx_pos: 13345 + 120 * tick, elapsed_s: 2 + tick / 4, temp: 0.3,
      dflash_accept: 5.5 + Math.sin(tick * 1.27), decode_tps: rate, prefill_tps: 9123,
    },
    queue_depth: 0, last_request: recent[0], recent_requests: recent,
    live_decode_tps: rate, live_prefill_tps: 0, best_decode_tps: 710, best_prefill_tps: 9700,
    decode_series: sequence, prefill_series: sequence.map((n, i) => i % 5 ? 0 : n * 16),
    dflash: {
      enabled: true, avg_accept: 4.5, total_rounds: 1000, total_commits: 4500, verify_mode: 'auto',
      copy_commits: 630, copy_draft_hits: 100, last_draft_ms: 0.9, last_verify_ms: 8.1,
      m_hist: [0, 0, 20, 60, 120, 240, 260, 190, 110],
    },
    prefix_cache: { enabled: true, used_mb: 1800, entries: 6, hits_live: 1, hits_ckpt_fast: 2, hits_ckpt_full: 3, misses: 14, evictions: 0 },
    hardware: { gpus, cpu_model: 'Test CPU', cpu_pct: 12, ram_used_gib: 23, ram_total_gib: 64 },
    hybrid: { is_hybrid: false, total_experts: 10240, experts_per_layer: 256, hot_experts_total: 5120,
      cold_experts_total: 5120, hot_per_layer: 128, cold_per_layer: 128, hot_hit_pct: 50, cold_hit_pct: 50 },
    expert_map: { layers: 40, experts_per_layer: 256, top_k: 8, samples: 42 + tick, heat },
    hex_heat: heat.slice(0, 640), hex_tiers: heat.slice(0, 640).map(h => h % 2),
    logs: [
      { ts: '09:14:33', msg: 'Loaded model', source: 'model', level: 'info' },
      { ts: '09:14:40', msg: '<img src=x onerror=alert(0)>', source: 'engine', level: 'warn' },
    ],
    warn_count: 1,
  };
}

async function monitor(browser, root) {
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  const state = { data: fixture(), posts: [], errors: [], polls: 0, animate: false, fail: false };
  page.setDefaultTimeout(5000);
  page.on('pageerror', error => state.errors.push(error.message));
  await page.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    const file = url.pathname === '/' ? '/index.html' : url.pathname;
    if (url.origin === origin && file === '/api/metrics') {
      state.polls++;
      if (state.fail) return route.fulfill({ status: 503, body: '' });
      const data = state.animate ? fixture(state.polls) : state.data;
      if (state.animate === 'prefill') {
        data.state = 'Prefilling';
        data.live_prefill_tps = 8300 + 1320 * Math.sin(state.polls * 1.13);
        data.active.dflash_accept = 0;
        data.active.decode_tps = 0;
        data.active.output_tokens = 0;
      }
      return route.fulfill({ json: data });
    }
    if (url.origin === origin && request.method() === 'POST' && file.startsWith('/api/models/')) {
      state.posts.push([file, request.postData()]);
      return route.fulfill({ json: {} });
    }
    if (url.origin === origin && ['/index.html', '/app.js', '/app.css', '/assets/hero-bg.webp', '/assets/emblem.png'].includes(file)) {
      return route.fulfill({ path: path.join(baseDir, root, file) });
    }
    state.errors.push('Unexpected request ' + url);
    return route.abort();
  });
  const waitFor = (id, text) => page.waitForFunction(([id, text]) =>
    document.getElementById(id)?.textContent === text, [id, text]);
  return { page, state, waitFor };
}

async function checkTP2(browser) {
  const { page, state, waitFor } = await monitor(browser, 'tp2/web');
  const click = id => page.locator('#' + id).click();
  await page.goto(origin + '/#experts');
  await page.locator('#pane-experts').waitFor();
  await waitFor('map-rows', '42');
  await waitFor('lbl-tier0', 'GPU 0 · Rank 0');
  await waitFor('lbl-tier1', 'GPU 1 · Rank 1');
  assert.equal(await page.isVisible('#shared-width'), true);
  assert.equal(await page.locator('#model-select').isVisible(), false);
  assert.equal(await page.textContent('#pre-kpi'), '9,123');
  assert.equal(await page.textContent('#df-kpi'), '5.50');
  assert.equal(await page.textContent('#tab-df-badge'), '4.50/8');
  await page.selectOption('#expert-range', '192');
  await page.locator('#expert-map').focus();
  await page.keyboard.press('End');
  await page.keyboard.press('ArrowDown');
  await waitFor('map-readout', 'Layer 1 · Expert 255 · Heat 159 / 255');

  await click('tab-dflash');
  await waitFor('df-neural-yield', '4.30');
  await waitFor('df-copy-yield', '6.30');
  assert.equal(await page.locator('#scatter-grid i').count(), 19);
  await page.focus('#scatter-grid');
  await page.keyboard.press('ArrowRight');
  await waitFor('scatter-readout', 'req-18 · 5.60/8 · 612.0 tok/s');

  await click('tab-requests');
  await click('toggle-recent');
  assert.equal(await page.locator('#req-tbody tr').count(), 20);
  await click('pause-feed');
  await waitFor('hdr-state', 'Paused');
  const frozen = state.polls;
  state.data.active.id = 'req-22';
  state.data.live_decode_tps = state.data.active.decode_tps = 690.1;
  await page.waitForTimeout(400);
  assert.equal(state.polls, frozen);
  await click('pause-feed');
  await waitFor('dec-kpi', '690.1');
  assert.equal(await page.textContent('#act-id'), 'req-22');
  state.fail = true;
  await waitFor('hdr-state', 'Reconnecting');
  assert.equal(await page.isVisible('#feed-alert'), true);
  state.fail = false;
  await waitFor('hdr-state', 'Generating');

  await click('tab-logs');
  await click('log-warn');
  assert.equal(await page.locator('.log-line').count(), 1);
  assert.equal(await page.locator('#log-list img').count(), 0);
  await click('log-live');
  state.data.logs.push({ source: 'engine', msg: 'A newer warning', level: 'warn' });
  const before = state.polls;
  await page.waitForTimeout(450);
  assert(state.polls > before);
  assert.equal(await page.locator('.log-line').count(), 1);
  await click('log-live');
  assert.equal(await page.locator('.log-line').count(), 2);

  await page.emulateMedia({ reducedMotion: 'reduce' });
  state.data.live_decode_tps = state.data.active.decode_tps = 700;
  await waitFor('dec-kpi', '700.0');
  await click('tab-requests');
  assert.equal(await page.textContent('#act-rate'), '700.0 tok/s');
  state.data.state = 'Generating (C8: 3 slots)';
  state.data.active.dflash_accept = 0;
  await waitFor('dec-scope', '3 slots');
  assert.equal(await page.textContent('#df-scope'), 'Session');
  state.data.requests_served = 145872;
  state.data.warn_count = 176;
  await waitFor('tab-log-badge', '176 warn');
  for (const width of [320, 390, 536, 640, 690, 691, 695, 768, 800, 890, 891, 1150, 1440]) {
    await page.setViewportSize({ width, height: 844 });
    for (const name of ['requests', 'dflash', 'experts', 'hardware', 'logs']) {
      await click('tab-' + name);
      const overflow = await page.evaluate(() => {
        const nodes = document.querySelectorAll('.stat, .tabbar, .instruments .panel, .topbar, .flash .caption');
        return [document.body, ...nodes].filter(n => n.scrollWidth > n.clientWidth + 1).map(n => [n.className, n.scrollWidth, n.clientWidth]);
      });
      assert.deepEqual(overflow, [], name + ' overflow at ' + width + 'px');
    }
  }

  state.data = {
    ...state.data, state: 'Idle', active: null, expert_map: null, recent_requests: [], last_request: null,
    dflash: { ...state.data.dflash, enabled: false, total_rounds: 0, total_commits: 0, copy_commits: 0, copy_draft_hits: 0 },
  };
  await waitFor('hdr-state', 'Idle');
  await waitFor('dec-kpi', '—');
  await waitFor('df-kpi', '—');
  await click('tab-dflash');
  assert.equal(await page.isVisible('#scatter'), false);
  await click('tab-experts');
  await waitFor('map-title', 'Expert activity · Illustration');
  state.data.hardware.gpus = [];
  await waitFor('tab-hw-cnt', '');
  assert.equal(await page.isVisible('#lbl-tier0'), false);
  assert.equal(await page.isVisible('#lbl-tier1'), false);
  assert.equal(await page.isVisible('#shared-width'), false);
  await click('tab-dflash');
  assert.equal(await page.isVisible('#lbl-hyb-cold'), false);
  assert.deepEqual(state.posts, []);
  assert.deepEqual(state.errors, []);
  await page.close();
}

async function checkHybrid(browser) {
  const { page, state, waitFor } = await monitor(browser, 'web');
  Object.assign(state.data, { state: 'Idle', mode: 'HYBRID CUDA+HIP', active: null });
  state.data.hybrid.is_hybrid = true;
  delete state.data.dflash.copy_commits;
  delete state.data.expert_map;
  state.data.models.push({ id: 'other', name: 'Another model' });
  await page.goto(origin + '/#experts');
  await waitFor('map-title', 'Grouped activity');
  assert.equal(await page.isVisible('#tier-legend'), true);
  await page.locator('#tab-dflash').click();
  assert.equal(await page.textContent('#df-copy-yield'), '—');
  await page.selectOption('#model-select', 'other');
  await page.locator('#btn-unload').click();
  assert.deepEqual(state.posts, [
    ['/api/models/load', '{"model":"other"}'], ['/api/models/unload', null],
  ]);
  assert.deepEqual(state.errors, []);
  await page.close();
}

// Match src/server.rs mode names and src/telemetry.rs device records.
// Change snapshots in place to expose stale rows when inventory changes.
async function checkDevices(browser) {
  const { page, state, waitFor } = await monitor(browser, 'web');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  const sample = state.data;
  const defaults = sample.hardware.gpus[0];
  const apu = {
    ...defaults, vendor: 'AMD', name: 'Radeon 8060S (gfx1151)', short_name: '8060S',
    role: 'Primary ROCm HIP Inference', is_hot: true, experts_held: 10240,
  };
  const discrete = {
    ...defaults, index: 1, vendor: 'AMD', name: 'Radeon AI PRO R9700 (gfx1201)', short_name: 'R9700',
    role: 'Hot Experts · Spine · KV · DFlash2', is_hot: true, experts_held: 8000,
  };
  const cold = { ...apu, role: 'Cold MoE Worker · Unified RAM', is_hot: false, experts_held: 2240 };
  const cuda = { ...discrete, index: 0, vendor: 'NVIDIA', name: 'RTX 4080', short_name: 'RTX 4080' };
  Object.assign(sample, {
    active: null, state: 'Idle', mode: 'HIP', regime: 'Single GPU', runtime: 'ROCm HIP',
    model_name: 'Qwen4', models: [{ id: model, name: 'Qwen4' }],
  });
  delete sample.dflash.copy_commits;
  delete sample.expert_map;
  const single = {
    ...sample.hybrid, hot_per_layer: 256, cold_per_layer: 0, hot_hit_pct: 100, cold_hit_pct: 0,
    hot_experts_total: 10240, cold_experts_total: 0,
  };
  const dual = {
    ...sample.hybrid, is_hybrid: true, hot_per_layer: 200, cold_per_layer: 56, hot_hit_pct: 86.5,
    cold_hit_pct: 13.5, hot_experts_total: 8000, cold_experts_total: 2240,
  };
  sample.hex_tiers[0] = 1;
  sample.hex_heat[0] = 194;

  const tab = name => page.locator('#tab-' + name).click();
  const read = async (id, expected) => {
    const el = page.locator('#' + id);
    assert.equal(await el.isVisible(), expected != null, sample.host + ' visibility of ' + id);
    assert.equal(await el.textContent(), expected ?? '', sample.host + ' text of ' + id);
  };
  async function load(host, gpus, hybrid, fields = {}) {
    Object.assign(sample, { host, hybrid, ...fields });
    sample.hardware.gpus = gpus;
    if (page.url() === 'about:blank') await page.goto(origin);
    await waitFor('hdr-host', host);
    await read('tab-hw-cnt', gpus.length ? gpus.length + (gpus.length === 1 ? ' GPU' : ' GPUs') : null);
    await tab('hardware');
    const names = await page.locator('#hw-grid .panel:not(.host-panel) h2').allTextContents();
    assert.deepEqual(names, gpus.map(g => g.name));
    assert.equal(await page.isVisible('#gpu-missing'), !gpus.length);
  }
  async function singleView(primary) {
    await tab('dflash');
    await read('lbl-hyb-hot', primary ? '8060S · Experts / layer' : null);
    await read('hyb-hot-l', primary ? '256' : null);
    await read('lbl-hyb-cold', null);
    await read('hyb-cold-l', null);
    assert.equal(await page.isVisible('#hybrid-timing'), false);
    await tab('experts');
    await read('lbl-tier0', primary ? '8060S' : null);
    await read('pct-tier0', primary ? '100.0%' : null);
    await read('lbl-tier1', null);
    await read('pct-tier1', null);
    assert.equal(await page.isVisible('#expert-map'), false);
    assert.equal(await page.isVisible('#shared-width'), false);
    await tab('requests');
    await read('preview-caption', 'Routing activity unavailable');
    assert.equal(await page.isVisible('#expert-preview'), false);
  }
  async function hybridView(hot) {
    assert.equal(await page.locator('#hw-grid .peer h2').textContent(), apu.name);
    await tab('dflash');
    await read('lbl-hyb-hot', hot + ' · Hot experts / layer');
    await read('lbl-hyb-cold', '8060S · Cold experts / layer');
    await read('hyb-hot-l', '200 / 256');
    await read('hyb-cold-l', '56 / 256');
    assert.equal(await page.isVisible('#hybrid-timing'), true);
    await tab('experts');
    await read('lbl-tier0', hot + ' · Hot');
    await read('lbl-tier1', '8060S · Cold');
    await read('pct-tier0', '86.5%');
    await read('pct-tier1', '13.5%');
    await read('map-dims', '40 layers × 16 groups');
    assert.equal(await page.isVisible('#tier-legend'), true);
    await page.locator('#expert-map').focus();
    await page.keyboard.press('Home');
    await read('map-readout', 'Layer 0 · Group 0 · Cold · Heat 194 / 255');
    await tab('requests');
    await read('preview-caption', 'Hot and cold groups');
    assert.equal(await page.isVisible('#expert-preview'), true);
  }

  await load('single.test', [apu], single);
  assert.match(await page.innerText('#hw-grid'), /Unified VRAM \+ GTT/);
  await singleView(true);

  // Deliberately enumerate the APU before the hot discrete card.
  await load('dual.test', [cold, discrete], dual, { mode: 'DUAL-HIP HYBRID', regime: 'Dual-HIP Overflow' });
  await hybridView('R9700');
  const standby = { ...cold, role: 'Standby APU (All-Hot on Discrete GPU)', experts_held: 0 };
  await load('allhot.test', [standby, { ...discrete, experts_held: 10240 }],
    { ...single, is_hybrid: true }, { regime: 'All-Hot Single-GPU' });
  await tab('experts');
  await read('lbl-tier0', 'R9700 · Hot');
  await read('lbl-tier1', null);
  await read('pct-tier1', null);

  await load('mixed.test', [cuda, { ...cold, index: 1 }], dual,
    { mode: 'HYBRID CUDA+HIP', regime: 'Hybrid Overflow', runtime: 'CUDA + ROCm HIP' });
  await hybridView('RTX 4080');
  // A hybrid sampler can mark multiple NVIDIA cards as hot. It provides
  // no way to attribute the same expert count to a particular one.
  await load('ambiguous.test', [cuda, { ...cuda, index: 1 }, { ...cold, index: 2 }], dual);
  await read('gpu0-experts', '—');
  await read('gpu1-experts', '—');
  await read('gpu2-experts', '2,240');
  await tab('experts');
  await read('lbl-tier0', null);
  await read('lbl-tier1', '8060S · Cold');
  await tab('dflash');
  await read('lbl-hyb-hot', null);
  await read('lbl-hyb-cold', '8060S · Cold experts / layer');

  // An unresolved discrete card also has is_hot=false. It is not a cold worker.
  const unresolved = { ...discrete, role: 'Placement unconfirmed', is_hot: false, experts_held: 0 };
  await load('uncertain.test', [cold, unresolved, { ...unresolved, index: 2 }], dual,
    { mode: 'DUAL-HIP HYBRID', regime: 'Dual-HIP Overflow' });
  await read('gpu1-experts', '—');
  await read('gpu2-experts', '—');
  await tab('experts');
  await read('lbl-tier0', null);
  await read('lbl-tier1', '8060S · Cold');
  await tab('dflash');
  await read('lbl-hyb-hot', null);
  await read('lbl-hyb-cold', '8060S · Cold experts / layer');

  const nvidia = { ...cuda, role: 'Standby eGPU', is_hot: false, experts_held: 0 };
  const cards = [nvidia, { ...nvidia, index: 1 }, { ...apu, index: 2 }];
  await load('standby.test', cards, single, { mode: 'HIP', regime: 'Single GPU', runtime: 'ROCm HIP' });
  await singleView(true);
  await load('missing.test', [], single);
  await singleView(false);
  const integrated = { ...apu, is_integrated: true, role: 'Standby APU', name: 'AMD Radeon APU',
    short_name: 'AMD APU', index: 2, is_hot: false, experts_held: 0 };
  await load('unloaded.test', [nvidia, { ...nvidia, index: 1 }, integrated],
    { ...single, total_experts: 0, experts_per_layer: 0 },
    { state: 'Unloaded', active_model_id: null, regime: 'Unloaded', model_name: 'No model loaded' });
  await read('gpu2-experts', '—');
  assert.match(await page.innerText('#hw-grid'), /Unified VRAM \+ GTT/);
  await singleView(false);
  const inactive = { ...dual, total_experts: 0, experts_per_layer: 0, hot_per_layer: 0, cold_per_layer: 0 };
  await load('startup.test', [cuda, { ...cold, index: 1 }], inactive, { mode: 'HYBRID CUDA+HIP' });
  await read('gpu0-experts', '—');
  await read('gpu1-experts', '—');
  await singleView(false);
  assert.deepEqual(state.errors, []);
  await page.close();
}

async function benchmark(browser) {
  const { page, state, waitFor } = await monitor(browser, 'tp2/web');
  await page.goto(origin + '/');
  await waitFor('hdr-state', 'Generating');
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: width === 1440 ? 900 : 844 });
    for (const [tab, mode] of [['requests', 'decode'], ['experts', 'decode'], ['requests', 'prefill']]) {
      state.animate = mode;
      await page.locator('#tab-' + tab).click();
      await page.evaluate(() => scrollTo(0, 0));
      await page.waitForTimeout(750);
      const polls = state.polls;
      const metrics = await page.evaluate(mode => new Promise(resolve => {
        const counter = document.getElementById(mode === 'decode' ? 'dec-kpi' : 'pre-kpi');
        const draft = document.getElementById('df-kpi');
        const intervals = [];
        let start, last, rate, yieldLabel, changed = 0, yieldChanged = 0;
        function sample(now) {
          if (last !== undefined) {
            intervals.push(now - last);
            if (counter.textContent !== rate) changed++;
            if (draft.textContent !== yieldLabel) yieldChanged++;
          } else start = now;
          rate = counter.textContent;
          yieldLabel = draft.textContent;
          last = now;
          if (now - start < 5500) return requestAnimationFrame(sample);
          const seconds = (now - start) / 1000;
          intervals.sort((a, b) => a - b);
          resolve({
            framesPerSecond: (intervals.length / seconds).toFixed(2),
            rateChangesPerSecond: (changed / seconds).toFixed(2),
            yieldChangesPerSecond: mode === 'decode' ? (yieldChanged / seconds).toFixed(2) : null,
            p95FrameMs: intervals[Math.floor(intervals.length * .95)].toFixed(2),
            intervalsOver25ms: intervals.filter(v => v > 25).length,
          });
        }
        requestAnimationFrame(sample);
      }), mode);
      console.log({ width, tab, mode, polls: state.polls - polls, ...metrics });
      assert(Number(metrics.rateChangesPerSecond) > 10, 'counter must interpolate between polls');
    }
  }
  assert.deepEqual(state.errors, []);
  await page.close();
}

(async () => {
  const chrome = process.env.CHROME ? { executablePath: process.env.CHROME } : { channel: 'chrome' };
  const browser = await chromium.launch({ ...chrome, headless: true });
  try {
    console.log('Chromium', browser.version());
    await checkTP2(browser);
    await checkHybrid(browser);
    await checkDevices(browser);
    if (process.argv.includes('--timings')) await benchmark(browser);
    console.log('Dashboard checks passed');
  } finally {
    await browser.close();
  }
})().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
