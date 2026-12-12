(() => {
  'use strict';

  const $ = id => document.getElementById(id);
  const integer = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 }).format;
  const one = value => value.toFixed(1);
  const two = value => value.toFixed(2);
  const ms = value => two(value) + ' ms';
  const percent = value => one(value) + '%';
  const yieldText = value => two(value) + ' / 8';
  const compact = value => value >= 1e6 ? one(value / 1e6) + 'M'
    : value >= 1e3 ? (value / 1e3).toFixed(value >= 1e4 ? 0 : 1) + 'k' : integer(value);
  const duration = value => value < 60 ? one(value) + ' s'
    : value < 3600 ? one(value / 60) + ' min' : one(value / 3600) + ' h';
  const ratio = (num, den) => den > 0 ? Math.min(1, num / den) : 0;

  function write(element, value) {
    const node = typeof element === 'string' ? $(element) : element;
    if (node.textContent !== value) node.textContent = value;
  }

  function make(tag, value, className) {
    const node = document.createElement(tag);
    if (value != null) node.textContent = value;
    if (className) node.className = className;
    return node;
  }

  let snapshot = null;
  let tab = 'requests';
  let paused = false;
  let offline = false;
  let modelAction = '';
  let snapshotAt = 0;

  // One repaint callback for every changing value. Duplicate polls never restart a tween.
  // A new request, model or measurement scope starts at its actual value.
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const values = new Map();
  const moving = new Set();
  let frame = 0;
  let snapNext = true;
  const tweenMs = 260;

  function paint(item, value) {
    item.current = value;
    write(item.node, item.format(value));
    if (item.onFrame) item.onFrame(value);
  }

  function tick(now) {
    for (const item of moving) {
      const t = Math.max(0, (now - item.started) / tweenMs);
      if (t >= 1) {
        paint(item, item.target);
        moving.delete(item);
      } else {
        paint(item, item.start + (item.target - item.start) * t * (2 - t));
      }
    }
    frame = moving.size ? requestAnimationFrame(tick) : 0;
  }

  function settle() {
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
    for (const item of moving) paint(item, item.target);
    moving.clear();
  }

  function metric(id, target, format, scope = '', onFrame = null, empty = '—') {
    let item = values.get(id);
    if (!Number.isFinite(target)) {
      moving.delete(item);
      values.delete(id);
      write(id, empty);
      if (onFrame) onFrame(0);
      return;
    }
    if (!item || item.scope !== scope || snapNext || paused || offline || reduceMotion.matches || document.hidden) {
      moving.delete(item);
      item = { node: $(id), target, format, scope, onFrame };
      values.set(id, item);
      paint(item, target);
    } else if (target !== item.target) {
      Object.assign(item, { start: item.current, target, started: performance.now(), format, onFrame });
      moving.add(item);
      if (!frame) frame = requestAnimationFrame(tick);
    }
  }

  reduceMotion.addEventListener('change', settle);

  const segments = Array.from($('yield-meter').children);
  function drawMeter(value) {
    segments.forEach((node, i) => {
      const fill = String(Math.max(0, Math.min(1, value - i)));
      if (fill !== node.style.getPropertyValue('--fill')) node.style.setProperty('--fill', fill);
    });
  }

  // Series come from one-second server samples. Only draw new data and keep
  // the SVG paths mounted. Interpolating the counters never rebuilds a chart.
  function plot(prefix, format) {
    const box = $(prefix + '-plot');
    const line = box.querySelector('.line');
    const area = box.querySelector('.area');
    const tip = box.querySelector('.tip');
    const readout = box.querySelector('.readout');
    let series = [];
    let points = [];
    let selected = null;
    let live = false;

    function inspect(index) {
      if (!points.length) return;
      const end = points.length - 1;
      selected = index == null ? null : Math.min(end, Math.max(0, index));
      const i = selected ?? end;
      const [x, y] = points[i];
      tip.hidden = selected == null && (!live || series[end] === 0);
      tip.style.left = (x / 4.8) + '%';
      tip.style.top = (y / .8) + '%';
      readout.hidden = selected == null;
      if (selected != null) write(readout, `${end - i}s ago · ${format(series[i])} tok/s`);
    }

    box.addEventListener('pointermove', event => {
      const rect = box.getBoundingClientRect();
      inspect(Math.round((event.clientX - rect.left) / rect.width * (points.length - 1)));
    });
    box.addEventListener('pointerleave', () => inspect(null));
    box.addEventListener('focus', () => inspect(points.length - 1));
    box.addEventListener('blur', () => inspect(null));
    box.addEventListener('keydown', event => {
      const i = selected ?? (points.length - 1);
      const keys = { ArrowLeft: i - 1, ArrowRight: i + 1, Home: 0, End: points.length - 1, Escape: null };
      if (Object.hasOwn(keys, event.key)) {
        event.preventDefault();
        inspect(keys[event.key]);
      }
    });

    return (samples, running) => {
      if (running === live && samples.length === series.length && samples.every((v, i) => v === series[i])) return;
      live = running;
      series = samples;
      const peak = Math.max(...series, 1);
      write(prefix + '-peak', ' · Peak ' + format(Math.max(...series, 0)));
      points = series.map((v, i) => [
        +(480 * i / Math.max(series.length - 1, 1)).toFixed(2),
        +(78 - 74 * v / peak).toFixed(2),
      ]);
      let path = points.length ? 'M' + points[0] : '';
      for (let i = 1; i < points.length; ++i) {
        const [x0, y0] = points[i - 1];
        const [x1, y1] = points[i];
        const dx = (x1 - x0) / 3;
        // Clamp tangent handles to the neighboring sample range. No invented peaks.
        const clamp = y => Math.max(Math.min(y0, y1), Math.min(Math.max(y0, y1), y)).toFixed(2);
        const a = clamp(y0 + (y1 - (points[i - 2]?.[1] ?? y0)) / 6);
        const b = clamp(y1 - ((points[i + 1]?.[1] ?? y1) - y0) / 6);
        path += ` C${(x0 + dx).toFixed(2)},${a} ${(x1 - dx).toFixed(2)},${b} ${x1},${y1}`;
      }
      line.setAttribute('d', path);
      area.setAttribute('d', path ? path + ' L480,80 L0,80 Z' : '');
      if (!points.length) tip.hidden = readout.hidden = true;
      inspect(selected);
    };
  }

  const decodePlot = plot('dec', one);
  const prefillPlot = plot('pre', integer);

  function scope(id, text, live) {
    write(id, text);
    $(id).classList.toggle('live', live);
  }

  function renderInstruments(d) {
    const a = d.active;
    const r = d.last_request;
    const df = d.dflash;
    const isDecode = !!a && (d.state.startsWith('Generating') || d.state === 'Thinking');
    const livePre = d.state === 'Prefilling' && d.live_prefill_tps > 0;
    const dec = isDecode ? d.live_decode_tps : r?.decode_tps;
    const activePre = !!a && a.prefill_tps > 0;
    const pre = livePre ? d.live_prefill_tps : activePre ? a.prefill_tps : r?.prefill_tps;
    const batch = d.state.match(/C8:\s*(\d+)/)?.[1] || (d.state.includes('C2') ? '2' : '');
    scope('dec-scope', isDecode ? (batch ? batch + ' slots' : 'Live') : (r ? 'Last request' : 'Waiting'), isDecode);
    scope('pre-scope', livePre ? 'Live' : activePre && !batch ? 'This prompt' : (r || activePre ? 'Last prompt' : 'Waiting'), livePre);
    metric('dec-kpi', dec > 0 ? dec : null, one);
    metric('pre-kpi', pre > 0 ? pre : null, integer);
    metric('best-decode', d.best_decode_tps || null, one);
    metric('best-prefill', d.best_prefill_tps || null, integer);
    decodePlot(d.decode_series, isDecode);
    prefillPlot(d.prefill_series, livePre);

    const hasDraft = df.enabled && a?.dflash_accept > 0;
    const session = df.enabled && df.total_rounds ? df.avg_accept : null;
    scope('df-scope', !df.enabled ? 'Disabled' : hasDraft ? 'This request' : 'Session', hasDraft);
    metric('df-kpi', hasDraft ? a.dflash_accept : session, two, hasDraft ? a.id : 'session', drawMeter);
    metric('df-draft-ms', df.enabled && df.total_rounds ? df.last_draft_ms : null, ms);
    metric('df-verify-ms', df.enabled && df.total_rounds ? df.last_verify_ms : null, ms);
    metric('tab-df-badge', session, x => two(x) + '/8', '', null, df.enabled ? 'On' : 'Off');
    metric('mobile-session', hasDraft ? session : null, x => 'Session ' + two(x) + '/8', '', null, '');
    write('tab-req-cnt', integer(d.requests_served));
    const n = inventory(d).length;
    write('tab-hw-cnt', n ? n + (n === 1 ? ' GPU' : ' GPUs') : '');
    write('tab-log-badge', d.warn_count ? integer(d.warn_count) + ' warn' : '');
  }

  function uptime(seconds) {
    const pad = n => String(Math.floor(n)).padStart(2, '0');
    return pad(seconds / 3600) + ':' + pad(seconds / 60 % 60) + ':' + pad(seconds % 60);
  }

  // Timers share a low-rate clock, independent of the render loop. Stop them
  // at the last snapshot when disconnected or deliberately paused.
  let clock = 0;
  let activeBase = 0;
  function syncClocks() {
    clearTimeout(clock);
    if (!snapshot || document.hidden || paused || offline) return;
    const elapsed = (performance.now() - snapshotAt) / 1000;
    const loading = snapshot.state === 'Loading';
    const a = tab === 'requests' && snapshot.active;
    if (loading) write('act-timer', one(snapshot.loading_elapsed_s + elapsed) + ' s');
    if (a) write('act-time', one(activeBase + elapsed) + ' s');
    if (a || loading) clock = setTimeout(syncClocks, 100);
  }

  const modelSelect = $('model-select');
  const switchable = document.body.hasAttribute('data-model-controls');
  let modelSignature = '';
  function renderModel(d) {
    const activeId = d.active_model_id;
    const chosen = d.loading_model_id || activeId || '';
    const name = d.models.find(m => m.id === chosen)?.name || d.model_name || 'No model loaded';
    const parts = name.match(/^(.*) · TP=2 C(\d+)$/);
    write('model-name', parts ? parts[1] : name);
    write('model-label', d.state === 'Unloaded' ? 'Model' : d.state === 'Loading' ? 'Loading model' : 'Active model');
    write('hdr-mode', d.mode);
    write('hdr-regime', parts ? parts[2] + (parts[2] === '1' ? ' slot' : ' slots') : d.regime);
    write('context', compact(d.max_ctx) + ' context');
    $('context').title = integer(d.max_ctx) + ' tokens';
    write('kv', d.kv_quant.toUpperCase() + ' KV');
    if (!switchable) return;

    const sig = JSON.stringify(d.models);
    if (sig !== modelSignature) {
      modelSignature = sig;
      modelSelect.replaceChildren(new Option('Select model…', ''), ...d.models.map(m => new Option(m.name || m.id, m.id)));
      modelSelect.options[0].disabled = true;
    }
    if (!modelAction) modelSelect.value = chosen;
    const busy = !!(modelAction || d.active || d.loading_model_id || paused || offline);
    modelSelect.parentElement.hidden = !d.models.length;
    modelSelect.disabled = busy;
    $('btn-unload').hidden = !activeId;
    $('btn-unload').disabled = busy;
  }

  function renderState() {
    const state = snapshot?.state || 'Connecting';
    const label = paused ? 'Paused' : offline ? 'Reconnecting' : state;
    write('hdr-state', label);
    $('hdr-state').className = paused ? 'paused' : offline ? 'error'
      : state === 'Prefilling' ? 'prefill' : state === 'Loading' ? 'loading'
      : state === 'Idle' ? 'idle' : snapshot?.active ? 'active' : '';
    const alert = $('feed-alert');
    alert.hidden = !offline || paused;
    if (offline) write(alert, snapshot
      ? 'Connection interrupted. Showing the last snapshot while reconnecting.'
      : 'Cannot reach the metrics endpoint. Retrying…');
    if (paused || offline) {
      for (const id of ['dec-scope', 'pre-scope', 'df-scope']) {
        if ($(id).classList.contains('live')) scope(id, paused ? 'Paused' : 'Last update', false);
      }
    }
    if (snapshot) renderModel(snapshot);
    syncClocks();
  }

  function renderBanner(d) {
    const banner = $('activity-banner');
    const action = modelAction || (d.state === 'Loading' ? 'Loading' : d.last_error ? 'Error'
      : d.state === 'Unloaded' ? 'Unloaded' : '');
    banner.hidden = !action;
    banner.classList.toggle('error', action === 'Error');
    write('act-badge', action);
    write('act-text', modelAction ? 'Waiting for the engine…' : action === 'Error' ? d.last_error : d.status_detail || '');
    if (d.state !== 'Loading') write('act-timer', '');
  }

  function toast(kind, title, detail, ts = '') {
    const stack = $('toast-stack');
    if (stack.children.length >= 3) stack.firstElementChild.remove();
    const node = make('button', null, 'toast ' + (kind === 'error' ? 'error' : ''));
    node.append(make('b', title), make('small', ts), make('span', detail));
    node.title = 'Dismiss';
    node.onclick = () => node.remove();
    stack.append(node);
    setTimeout(() => node.remove(), kind === 'error' ? 10000 : 6500);
  }

  async function changeModel(id) {
    modelAction = id ? 'Switching' : 'Unloading';
    renderModel(snapshot);
    renderBanner(snapshot);
    try {
      const response = await fetch('/api/models/' + (id ? 'load' : 'unload'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: id ? JSON.stringify({ model: id }) : undefined,
      });
      if (!response.ok) throw new Error((await response.json()).error?.message || response.statusText);
    } catch (error) {
      toast('error', 'Model change failed', error.message);
    } finally {
      modelAction = '';
      renderModel(snapshot);
      renderBanner(snapshot);
      schedule(50);
    }
  }
  if (switchable) {
    modelSelect.onchange = () => { if (modelSelect.value) changeModel(modelSelect.value); };
    $('btn-unload').onclick = () => changeModel(null);
  }

  function renderActive(d) {
    const a = d.active;
    const waiting = d.queue_depth;
    const queue = $('queue-line');
    write(queue, waiting ? integer(waiting) + ' queued' : 'Queue empty');
    queue.classList.toggle('warn', waiting > 0);
    $('idle-note').hidden = !!a;
    $('active-slot-box').hidden = !a;
    if (!a) {
      write('idle-note', d.state === 'Loading' ? 'Loading model…'
        : d.state === 'Unloaded' ? 'No model loaded' : waiting ? 'Preparing next request…' : 'Waiting for requests');
      return;
    }
    write('act-id', a.id);
    write('act-meta', `${a.model} · ${a.endpoint} · T ${two(a.temp)}`);
    metric('act-rate', a.decode_tps || null, x => one(x) + ' tok/s', a.id, null, d.state);
    metric('act-out', a.output_tokens, integer, a.id, n => {
      $('act-fill').style.transform = 'scaleX(' + ratio(n, a.max_tokens) + ')';
    });
    write('act-max', integer(a.max_tokens));
    write('act-prompt', integer(a.prompt_tokens) + ' prompt · ' + integer(a.cached_tokens) + ' cached');
    write('act-ctx', 'Context ' + compact(a.ctx_pos) + ' / ' + compact(d.max_ctx)
      + ' (' + percent(ratio(a.ctx_pos, d.max_ctx) * 100) + ')');
  }

  let expanded = false;
  const narrow = matchMedia('(max-width: 690px)');
  narrow.addEventListener('change', () => { if (snapshot) renderHistory(snapshot.recent_requests); });
  let recentSignature = '';
  const toggleRecent = $('toggle-recent');
  toggleRecent.onclick = () => {
    expanded = !expanded;
    renderHistory(snapshot.recent_requests);
  };

  function modelTag(model) {
    const s = model || '—';
    return s.length <= 14 ? s : s.match(/\d+B(?:-A\d+B)?(?:-\w+)?/i)?.[0]?.slice(0, 14) || s.slice(0, 13) + '…';
  }

  function renderHistory(recent) {
    const limit = narrow.matches ? 4 : 8;
    const sig = JSON.stringify([expanded, limit, recent]);
    if (sig === recentSignature) return;
    recentSignature = sig;
    const records = expanded ? recent : recent.slice(0, limit);
    toggleRecent.hidden = recent.length <= limit;
    toggleRecent.setAttribute('aria-expanded', String(expanded));
    write(toggleRecent, expanded ? 'Show fewer' : 'Show all ' + integer(recent.length));
    $('empty-table').hidden = !!recent.length;
    $('req-tbody').replaceChildren(...records.map(r => {
      const tr = make('tr');
      const id = make('td', r.id);
      if (r.copy_hits) {
        const copies = make('span', '+' + integer(r.copy_hits), 'copies');
        copies.title = 'Copy rounds';
        id.append(copies);
      }
      const name = make('td', modelTag(r.model));
      name.title = r.model || r.endpoint;
      const finish = make('td');
      const kind = r.finish_reason === 'tool_calls' ? 'tools' : r.finish_reason === 'length' ? 'length' : 'stop';
      finish.append(make('span', r.finish_reason, 'finish ' + kind));
      const output = make('td', integer(r.output_tokens), 'num');
      output.title = integer(r.prompt_tokens) + ' prompt · ' + integer(r.cached_tokens) + ' cached';
      tr.append(make('td', r.time_hms), id, name, finish, output,
        make('td', r.dflash_accept > 0 ? two(r.dflash_accept) : '—', 'num yield'),
        make('td', one(r.decode_tps), 'num tps'), make('td', one(r.duration_s) + ' s', 'num'));
      return tr;
    }));

    const items = recent.slice(0, 14).reverse();
    const peak = Math.max(1, ...items.map(r => r.prompt_tokens + r.output_tokens));
    write('bars-sub', items.length ? 'Last ' + items.length : 'Waiting');
    $('bars-chart').replaceChildren(...items.map(r => {
      const bar = make('div', null, 'bar');
      bar.title = r.id + ' · ' + integer(r.prompt_tokens) + ' prompt · ' + integer(r.output_tokens) + ' generated';
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', bar.title);
      for (const count of [r.prompt_tokens, r.output_tokens]) {
        const part = make('i');
        part.style.height = (100 * count / peak) + '%';
        bar.append(part);
      }
      return bar;
    }));
  }

  function renderRequests(d) {
    renderActive(d);
    write('tot-uptime', uptime(d.uptime_s));
    renderHistory(d.recent_requests);
    renderMap(d, true);
    const r = d.last_request;
    write('last-model', r?.model || '—');
    write('last-prompt', r ? integer(r.prompt_tokens) + ' in ' + two(r.prefill_s) + ' s' : '—');
    write('last-cache', r ? percent(100 * ratio(r.cached_tokens, r.prompt_tokens)) : '—');
    write('last-decode', r ? one(r.decode_tps) + ' tok/s' : '—');
    const pc = d.prefix_cache;
    write('pc-cached', pc.enabled ? integer(pc.entries) + ' · ' + two(pc.used_mb / 1024) + ' GiB' : 'Disabled');
    write('pc-hits', [pc.hits_live, pc.hits_ckpt_fast + pc.hits_ckpt_full, pc.misses].map(integer).join(' / '));
    write('pc-evict', integer(pc.evictions));
    for (const [id, n] of Object.entries({
      reqs: d.requests_served, out: d.tokens_written, in: d.prompt_tokens_total, cached: d.reused_from_cache_total,
    })) metric('tot-' + id, n, integer);
    metric('tot-read-t', d.time_reading_s, duration);
    metric('tot-gen-t', d.time_generating_s, duration);
    metric('tot-avg-dec', d.avg_decode_tps || null, x => one(x) + ' tok/s');
    metric('tot-avg-pre', d.avg_prefill_tps || null, x => integer(x) + ' tok/s');
  }

  function gpuName(gpu) {
    return gpu?.short_name || gpu?.name || (Number.isInteger(gpu?.index) ? 'GPU ' + gpu.index : '');
  }

  function inventory(d) {
    const reported = d.hardware?.gpus;
    return Array.isArray(reported) ? reported.filter(gpuName) : [];
  }

  const unassigned = g => /standby|unconfirmed/i.test(g.role);

  // Hardware lists every detected device, including standby cards. Placement
  // uses only unambiguous execution roles. DRM enumeration order is not rank.
  function devices(d) {
    const gpus = inventory(d);
    const tp = d.mode.includes('TP=2');
    const hybrid = d.hybrid.is_hybrid;
    const configured = d.hybrid.total_experts > 0 && d.state !== 'Loading' && d.state !== 'Unloaded';
    if (!configured) return { gpus, tp, hybrid, configured, main: null, peer: null };
    const active = gpus.filter(g => !unassigned(g));
    const unique = (vendor, matches) => {
      const candidates = active.filter(g => (!g.vendor || g.vendor === vendor) && matches(g));
      return candidates.length === 1 ? candidates[0] : null;
    };
    if (tp) {
      // TP2 reports NVIDIA indices 0 and 1. Other detected GPUs are not ranks.
      const rank = i => unique('NVIDIA', g => g.index === i);
      return { gpus, tp, hybrid, configured, main: rank(0), peer: rank(1) };
    }
    const vendor = d.mode === 'HIP' || d.mode.includes('DUAL-HIP') ? 'AMD' : 'NVIDIA';
    const main = unique(vendor, g => hybrid ? g.is_hot === true : g.is_hot !== false);
    const peer = hybrid && d.hybrid.cold_per_layer > 0 ? unique('AMD', g => g.is_hot === false) : null;
    return { gpus, tp, hybrid, configured, main, peer };
  }

  function deviceRow(labelId, valueId, gpu, suffix, text) {
    $(labelId).hidden = $(valueId).hidden = !gpu;
    write(labelId, gpu ? gpuName(gpu) + suffix : '');
    if (text !== undefined) write(valueId, gpu ? text : '');
  }

  const histogram = [];
  for (let m = 2; m <= 8; ++m) {
    const row = make('div', null, 'hist-row');
    const track = make('div', null, 'track');
    const fill = make('div');
    const count = make('span');
    count.id = 'm-cnt-' + m;
    track.append(fill);
    row.append(make('span', 'M' + m), track, count);
    $('m-hist-bars').append(row);
    histogram.push({ m, fill, count });
  }

  // Both servers return the latest 20 completed requests, newest first.
  // dflash_accept is zero on requests with no verify rounds.
  const scatter = $('scatter-grid');
  let observations = [];
  let highlighted = 0;
  let scatterSignature = '';
  function inspectRequest(i) {
    if (!observations.length) return;
    highlighted = Math.min(observations.length - 1, Math.max(0, i));
    observations.forEach(({ dot }, idx) => dot.classList.toggle('selected', idx === highlighted));
    const { request: r } = observations[highlighted];
    write('scatter-readout', `${r.id} · ${two(r.dflash_accept)}/8 · ${one(r.decode_tps)} tok/s`);
  }
  function selectNearest(event) {
    const rect = scatter.getBoundingClientRect();
    let distance = Infinity;
    let nearest = 0;
    observations.forEach(({ x, y }, i) => {
      const dx = rect.left + x * rect.width - event.clientX;
      const dy = rect.top + y * rect.height - event.clientY;
      const d = dx * dx + dy * dy;
      if (d < distance) { nearest = i; distance = d; }
    });
    if (nearest !== highlighted) inspectRequest(nearest);
  }
  scatter.addEventListener('pointermove', selectNearest);
  scatter.addEventListener('pointerdown', selectNearest);
  scatter.addEventListener('keydown', event => {
    const keys = { ArrowRight: highlighted + 1, ArrowLeft: highlighted - 1, Home: 0, End: observations.length - 1 };
    if (!Object.hasOwn(keys, event.key)) return;
    event.preventDefault();
    inspectRequest(keys[event.key]);
    scatter.setAttribute('aria-label', 'Recent request. ' + $('scatter-readout').textContent);
  });

  function renderScatter(recent) {
    const requests = recent.filter(r => r.dflash_accept > 0 && r.dflash_accept <= 8 && r.decode_tps > 0);
    const sig = JSON.stringify(requests);
    if (sig === scatterSignature) return;
    scatterSignature = sig;
    const peak = Math.max(...requests.map(r => r.decode_tps), 1);
    const step = 10 ** Math.floor(Math.log10(peak));
    const max = Math.ceil(peak * 1.05 / step) * step;
    write('scatter-max', integer(max));
    write('scatter-count', requests.length ? requests.length + ' with DFlash2' : '');
    $('scatter').hidden = !requests.length;
    observations = requests.map(request => {
      const dot = make('i');
      const x = request.dflash_accept / 8;
      const y = 1 - request.decode_tps / max;
      dot.style.left = (100 * x) + '%';
      dot.style.top = (100 * y) + '%';
      return { request, dot, x, y };
    });
    scatter.replaceChildren(...observations.map(o => o.dot));
    if (observations.length) inspectRequest(0);
    else write('scatter-readout', 'No completed requests with DFlash2 yet.');
  }

  function renderDFlash(d) {
    const df = d.dflash;
    const copies = df.copy_draft_hits;
    const neural = df.total_rounds - copies;
    renderScatter(d.recent_requests);
    write('df-status', df.enabled ? 'Enabled' : 'Disabled');
    write('df-mode', df.verify_mode || '—');
    metric('df-acc', df.total_rounds ? df.avg_accept : null, yieldText);
    metric('df-rounds', df.total_rounds, integer);
    metric('df-copy', copies, integer);
    metric('df-copy-yield', copies && df.copy_commits != null ? df.copy_commits / copies : null, two);
    metric('df-neural-yield', neural && df.copy_commits != null ? (df.total_commits - df.copy_commits) / neural : null, two);
    const peak = Math.max(...df.m_hist.slice(2), 1);
    for (const { m, fill, count } of histogram) {
      const n = df.m_hist[m] || 0;
      fill.style.transform = 'scaleX(' + n / peak + ')';
      metric(count.id, n, integer);
    }

    const h = d.hybrid;
    const { tp, hybrid, configured, main, peer } = devices(d);
    write('hyb-head', tp ? 'Tensor parallelism' : hybrid ? 'Hybrid execution' : 'GPU execution');
    write('hyb-regime', d.regime || d.mode);
    const layerLabel = hybrid ? ' · Hot experts / layer' : ' · Experts / layer';
    const layerCount = hybrid ? h.hot_per_layer + ' / ' + h.experts_per_layer : integer(h.experts_per_layer);
    deviceRow('lbl-hyb-hot', 'hyb-hot-l', main, tp ? ' · Rank 0' : layerLabel,
      !h.total_experts ? '—' : tp ? '50% width' : layerCount);
    deviceRow('lbl-hyb-cold', 'hyb-cold-l', peer, tp ? ' · Rank 1' : ' · Cold experts / layer',
      !h.total_experts ? '—' : tp ? '50% width' : h.cold_per_layer + ' / ' + h.experts_per_layer);
    $('hybrid-timing').hidden = !hybrid || !configured;
    if (hybrid && configured) {
      metric('hyb-hit', h.hot_hit_pct, percent);
      metric('hyb-zc', h.zero_cold_pct, percent);
      metric('hyb-evtx', h.ev_tx_ms || null, ms);
      metric('hyb-hip', h.hip_cold_ms || null, ms);
      metric('hyb-enq', h.cuda_enq_ms || null, ms);
    }
  }

  function hardwarePanel(id, role, name, note, fields, cls) {
    const panel = make('section', null, 'panel ' + cls);
    const track = make('div', null, 'track');
    const fill = make('div');
    fill.id = id + '-memory';
    track.append(fill);
    const list = make('dl');
    for (const [key, label] of Object.entries(fields)) {
      const value = make('dd');
      value.id = id + '-' + key;
      list.append(make('dt', label), value);
    }
    panel.append(make('div', role, 'eyebrow'), make('h2', name), make('div', note, 'hw-role'), track, list);
    return panel;
  }

  let hardwareSignature = '';
  function renderHardware(d) {
    const hw = d.hardware || {};
    const { gpus, tp, configured, main, peer } = devices(d);
    const assigned = g => g === main || g === peer;
    const rank = g => tp && assigned(g);
    const integrated = g => g.is_integrated ?? g.name?.includes('8060S');
    // Some builds mark every detected card of the same vendor as primary.
    // Avoid multiplying the placement across unconfirmed devices.
    function role(g) {
      if (assigned(g) || unassigned(g)) return g.role;
      if (!configured) return 'No active expert configuration';
      return g.experts_held === 0 ? 'No experts assigned' : 'Placement unconfirmed';
    }
    $('gpu-missing').hidden = gpus.length > 0;
    const sig = JSON.stringify([d.host, hw.cpu_model, d.mode, configured,
      gpus.map(g => [g.index, g.name, g.short_name, role(g), integrated(g), g === main, g === peer])]);
    if (sig !== hardwareSignature) {
      hardwareSignature = sig;
      settle();
      values.clear();
      $('hw-grid').replaceChildren(...gpus.map((g, i) => hardwarePanel(
        'gpu' + i, Number.isInteger(g.index) ? 'GPU ' + g.index : 'GPU', g.name || gpuName(g),
        role(g), {
          vram: integrated(g) ? 'Unified VRAM + GTT' : 'VRAM',
          power: 'Power', util: 'Utilization', temp: 'Temperature', link: 'Link',
          experts: rank(g) ? 'Expert width' : 'Experts held', driver: 'Driver',
        }, g === peer ? 'peer' : ''
      )), hardwarePanel('cpu', 'CPU', hw.cpu_model || 'Host system', d.host, {
        ram: 'System RAM', util: 'Utilization', experts: 'Experts resident',
        regime: 'Regime', runtime: 'Runtime', ctx: 'Context · KV', batch: 'Max batch',
      }, 'host-panel'));
    }
    gpus.forEach((g, i) => {
      const id = 'gpu' + i + '-';
      const frac = ratio(g.vram_used_gib, g.vram_total_gib);
      $(id + 'memory').style.transform = 'scaleX(' + frac + ')';
      metric(id + 'vram', g.vram_used_gib, v => one(v) + ' / ' + one(g.vram_total_gib) + ' GiB');
      metric(id + 'power', g.power_w, v => one(v) + (g.power_limit_w ? ' / ' + integer(g.power_limit_w) : '') + ' W');
      metric(id + 'util', g.util_pct, percent);
      metric(id + 'temp', g.temp_c, x => one(x) + ' °C');
      write(id + 'link', g.link || '—');
      write(id + 'driver', g.driver || '—');
      const held = configured && Number.isFinite(g.experts_held)
        && (assigned(g) || (g.experts_held === 0 && !/unconfirmed/i.test(g.role)));
      write(id + 'experts', rank(g) ? '50%' : held ? integer(g.experts_held) : '—');
    });
    $('cpu-memory').style.transform = 'scaleX(' + ratio(hw.ram_used_gib, hw.ram_total_gib) + ')';
    metric('cpu-ram', hw.ram_used_gib, x => one(x) + ' / ' + one(hw.ram_total_gib) + ' GiB');
    metric('cpu-util', hw.cpu_pct, percent);
    const h = d.hybrid;
    write('cpu-experts', configured ? integer(h.hot_experts_total + h.cold_experts_total) + ' / ' + integer(h.total_experts) : '—');
    write('cpu-regime', d.regime || '—');
    write('cpu-runtime', d.runtime || d.mode);
    write('cpu-ctx', integer(d.max_ctx) + ' · ' + d.kv_quant.toUpperCase());
    write('cpu-batch', integer(d.max_batch));
  }

  // One bitmap per visible map. The numeric animation loop never iterates
  // over expert cells. Cache the last 8-bit value and repaint changed cells.
  const palette = Array.from({ length: 768 }, (_, value) => {
    const heat = value % 256;
    // Hybrid histograms encode a representative hot/cold tier and intensity.
    if (value >= 256) {
      const color = value >= 512 ? '114,194,255' : '102,232,187';
      return 'rgba(' + color + ',' + (.25 + .75 * heat / 255) + ')';
    }
    const stops = [[27, 42, 53], [19, 101, 147], [39, 194, 180], [113, 237, 185], [255, 234, 176]];
    const x = heat * 4 / 255;
    const i = Math.min(3, Math.floor(x));
    const color = stops[i].map((channel, c) => Math.round(channel + (stops[i + 1][c] - channel) * (x - i)));
    return 'rgb(' + color.join(',') + ')';
  });

  function matrix(id) {
    const canvas = $(id);
    const ctx = canvas.getContext('2d');
    let previous = null;
    return (map, first, end, group) => {
      const cols = Math.ceil((end - first) / group);
      const rows = map.layers;
      const width = 10 * cols;
      const height = 12 * rows;
      if (!previous || canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        previous = new Int16Array(cols * rows).fill(-1);
      }
      for (let layer = 0; layer < rows; ++layer) {
        const base = layer * map.experts_per_layer;
        for (let col = 0; col < cols; ++col) {
          const start = first + col * group;
          const last = Math.min(end, start + group);
          let heat = map.heat[base + start];
          for (let e = start + 1; e < last; ++e) heat = Math.max(heat, map.heat[base + e]);
          const index = layer * cols + col;
          if (map.tiers) heat += map.tiers[base + start] === 1 ? 512 : 256;
          if (previous[index] === heat) continue;
          previous[index] = heat;
          if (map.tiers) ctx.clearRect(col * 10, layer * 12, 8, 10);
          ctx.fillStyle = palette[heat];
          ctx.fillRect(col * 10, layer * 12, 8, 10);
        }
      }
    };
  }

  const paintPreview = matrix('expert-preview');
  const paintFull = matrix('expert-map');
  const mapCanvas = $('expert-map');
  const range = $('expert-range');
  const locator = document.querySelector('.locator');
  let currentMap = null;
  let cursor = null;

  function inspectCell(row, column) {
    if (!currentMap) return;
    const { map, first, end, real } = currentMap;
    if (row == null) {
      cursor = null;
      locator.hidden = true;
      write('map-readout', real ? 'Layers ↓  ·  Expert IDs →'
        : map.tiers ? 'Layers ↓  ·  Expert groups →' : 'No individual routing samples');
      return;
    }
    const layer = Math.max(0, Math.min(map.layers - 1, row));
    const expert = Math.max(first, Math.min(end - 1, column));
    cursor = { layer, expert };
    locator.hidden = false;
    locator.style.top = (100 * (layer + .5) / map.layers) + '%';
    locator.style.left = (100 * (expert - first + .5) / (end - first)) + '%';
    const heat = map.heat[layer * map.experts_per_layer + expert];
    const name = real ? 'Expert ' : 'Group ';
    const tier = map.tiers ? (map.tiers[layer * map.experts_per_layer + expert] ? ' · Cold' : ' · Hot') : '';
    write('map-readout', 'Layer ' + layer + ' · ' + name + expert + tier + ' · Heat ' + heat + ' / 255');
  }

  function pointerCell(event) {
    if (!currentMap) return;
    const rect = mapCanvas.getBoundingClientRect();
    const { map, first, end } = currentMap;
    inspectCell(Math.floor((event.clientY - rect.top) / rect.height * map.layers),
      first + Math.floor((event.clientX - rect.left) / rect.width * (end - first)));
  }
  mapCanvas.addEventListener('pointermove', pointerCell);
  mapCanvas.addEventListener('pointerdown', pointerCell);
  mapCanvas.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') inspectCell(null); });
  mapCanvas.addEventListener('focus', () => { if (!cursor) inspectCell(0, 0); });
  mapCanvas.addEventListener('blur', () => inspectCell(null));
  mapCanvas.addEventListener('keydown', event => {
    if (!currentMap) return;
    const { layer, expert } = cursor || { layer: 0, expert: currentMap.first };
    const keys = {
      ArrowUp: [layer - 1, expert], ArrowDown: [layer + 1, expert],
      ArrowLeft: [layer, expert - 1], ArrowRight: [layer, expert + 1],
      Home: [layer, currentMap.first], End: [layer, currentMap.end - 1], Escape: [null],
    };
    if (Object.hasOwn(keys, event.key)) {
      event.preventDefault();
      inspectCell(...keys[event.key]);
      mapCanvas.setAttribute('aria-label', 'Expert activity. ' + $('map-readout').textContent);
    }
  });
  range.onchange = () => { cursor = null; renderMap(snapshot, false); };

  function ticks(id, first, end, step, prefix) {
    const labels = [];
    for (let i = first; i < end - 1; i += step) labels.push(make('span', prefix + i));
    labels.push(make('span', prefix + (end - 1)));
    $(id).replaceChildren(...labels);
  }

  function renderPlacement(d) {
    const { tp, hybrid, configured, main, peer } = devices(d);
    const h = d.hybrid;
    $('shared-width').hidden = !(tp && main && peer);
    write('expert-title', tp ? 'Width per expert' : hybrid ? 'Expert hit rate' : 'Placement');
    function tier(i, gpu, suffix, hitRate) {
      deviceRow('lbl-tier' + i, 'pct-tier' + i, gpu, suffix);
      const value = gpu && h.total_experts ? (tp ? 50 : hitRate) : null;
      metric('pct-tier' + i, value, percent, gpuName(gpu), null, gpu ? '—' : '');
    }
    tier(0, main, tp ? ' · Rank 0' : hybrid ? ' · Hot' : '', h.hot_hit_pct);
    tier(1, peer, tp ? ' · Rank 1' : ' · Cold', h.cold_hit_pct);
    write('pct-tier2', configured ? 'mmap' : '—');
    write('experts-total', configured ? integer(h.total_experts) : '—');
    write('experts-layer', configured && h.experts_per_layer ? integer(h.experts_per_layer) : '—');
    write('exp-profile-tag', !configured ? '—' : !hybrid ? d.mode : !h.cold_per_layer ? d.regime || d.mode
      : h.profiled ? 'Profiled' : 'Contiguous split');
  }

  function renderMap(d, preview) {
    const source = d.expert_map;
    const real = !!(source?.layers && source.experts_per_layer && source.heat?.length === source.layers * source.experts_per_layer);
    // Hybrid builds publish relative activity in 16 groups per layer.
    // Older TP2 servers only pulse an illustration. Never infer expert IDs from it.
    const h = d.hybrid;
    const legacy = d.hex_heat?.length === 640;
    const grouped = !real && legacy && d.hex_tiers?.length === 640 && h.is_hybrid
      && h.total_experts > 0 && h.experts_per_layer > 0 && d.state !== 'Loading' && d.state !== 'Unloaded';
    const available = real || grouped || (!switchable && legacy);
    if (preview) {
      $('expert-preview').hidden = !available;
      $('preview-scale').hidden = grouped || !available;
      write('open-map', available ? 'Inspect ↗' : 'Details →');
    } else {
      renderPlacement(d);
      $('map-body').hidden = !available;
      $('routing-samples').hidden = !real;
    }
    if (!available) {
      if (preview) {
        write('preview-caption', 'Routing activity unavailable');
      } else {
        currentMap = null;
        cursor = null;
        $('range-control').hidden = true;
        write('map-title', 'Expert activity');
        write('map-note', 'This engine has no expert activity samples to display.');
      }
      return;
    }
    const map = real ? source : {
      layers: grouped ? Math.min(40, Math.ceil(h.total_experts / h.experts_per_layer)) : 40,
      experts_per_layer: 16, heat: d.hex_heat, tiers: grouped ? d.hex_tiers : null,
    };
    const cols = map.experts_per_layer;
    const rows = map.layers;

    if (preview) {
      const group = Math.ceil(cols / 64);
      const caption = real ? `${rows} layers · Peak of ${group} per cell`
        : grouped ? (h.cold_per_layer ? 'Hot and cold groups' : 'Hot groups') : 'Illustrative activity';
      write('preview-caption', caption);
      const canvas = $('expert-preview');
      canvas.title = real ? 'Most recent sampled hit in each group of ' + group + ' neighboring experts'
        : grouped ? 'Mint and blue show the hot and cold tiers' : 'This engine does not report individual router samples';
      canvas.setAttribute('aria-label', caption);
      paintPreview(map, 0, cols, group);
      return;
    }

    const configChanged = !currentMap || real !== currentMap.real
      || cols !== currentMap.map.experts_per_layer || rows !== currentMap.map.layers;
    if (configChanged) {
      cursor = null;
      range.replaceChildren(new Option('All ' + cols, 'all'));
      for (let i = 0; i < cols; i += 64) {
        range.add(new Option(i + '–' + (Math.min(i + 64, cols) - 1), String(i)));
      }
      if (narrow.matches && cols > 64) range.value = '0';
    }
    $('range-control').hidden = !real || cols <= 64;
    const first = Number(range.value) || 0;
    const end = range.value === 'all' ? cols : Math.min(cols, first + 64);
    if (configChanged || first !== currentMap.first || end !== currentMap.end) {
      ticks('layer-axis', 0, rows, Math.ceil(rows / 4), 'L');
      ticks('expert-axis', first, end, Math.ceil((end - first) / 4), '');
    }
    currentMap = { map, first, end, real };
    paintFull(map, first, end, 1);
    inspectCell(cursor?.layer, cursor?.expert);
    $('heat-legend').hidden = grouped;
    $('tier-legend').hidden = !grouped;
    $('tier-legend').firstElementChild.hidden = !h.cold_per_layer;
    write('map-title', real ? 'Expert activity' : grouped ? 'Grouped activity' : 'Expert activity · Illustration');
    write('map-dims', real
      ? `${rows} layers × ${cols} experts · ${integer((end - first) * rows)} cells shown`
      : grouped ? `${rows} layers × 16 groups` : '640 activity cells · No router samples');
    write('sample-count', real ? integer(map.samples) + ' decoded rows sampled' : '');
    write('map-note', real
      ? 'Heat records the most recent sampled selection. It starts at 255, halves after about 350 ms and fades to zero in about 2.8 s. Prefill and unverified guesses are excluded.'
      : grouped ? 'Brightness shows relative activity in each group. The color identifies one representative expert’s tier.'
      : 'Illustrative activity only. Individual expert selections are unavailable on this engine.');
    write('map-k', real ? integer(map.top_k) : '—');
    write('map-rows', real ? integer(map.samples) : '—');
    write('map-interval', real ? '≥ 50 ms' : '—');
  }

  let logFilter = 'all';
  let logsPaused = null;
  let logSignature = '';
  function renderLogs(d) {
    const logs = logsPaused || d.logs;
    const sig = JSON.stringify([logFilter, !!logsPaused, logs]);
    if (sig === logSignature) return;
    logSignature = sig;
    const selected = logs.filter(l => logFilter === 'all' || (logFilter === 'warn'
      ? l.level === 'warn' || l.level === 'error' : l.source === 'model' || /Switching|Loaded |Unloaded|Loading /i.test(l.msg)));
    const modelCount = logs.filter(l => l.source === 'model').length;
    write('log-count-hint', (logsPaused ? 'Paused · ' : '') + selected.length + ' entries · '
      + modelCount + (modelCount === 1 ? ' model event' : ' model events'));
    const list = $('log-list');
    list.replaceChildren(...selected.reverse().map(l => {
      const kind = ['warn', 'error'].includes(l.level) ? 'warn' : l.source === 'model' ? 'model' : '';
      const line = make('div', null, 'log-line ' + kind);
      line.append(make('time', l.ts), make('b', l.source), make('span', l.msg));
      return line;
    }));
    if (!selected.length) list.append(make('p', 'No matching log entries'));
  }
  const filters = ['all', 'models', 'warn'];
  function selectFilter(filter) {
    logFilter = filter;
    for (const id of filters) $('log-' + id).setAttribute('aria-pressed', String(id === filter));
    if (snapshot) renderLogs(snapshot);
  }
  for (const filter of filters) $('log-' + filter).onclick = () => selectFilter(filter);
  $('log-live').onclick = () => {
    logsPaused = logsPaused ? null : snapshot?.logs || [];
    $('log-live').setAttribute('aria-pressed', String(!logsPaused));
    if (snapshot) renderLogs(snapshot);
  };

  const panes = {
    requests: renderRequests, dflash: renderDFlash, hardware: renderHardware,
    experts: d => renderMap(d, false), logs: renderLogs,
  };
  const tabs = Object.keys(panes);
  function switchTab(name, jump = false, focus = true) {
    settle();
    tab = name;
    for (const id of tabs) {
      const active = id === name;
      $('tab-' + id).setAttribute('aria-selected', String(active));
      $('tab-' + id).tabIndex = active ? 0 : -1;
      $('pane-' + id).hidden = !active;
    }
    if (snapshot) {
      snapNext = true;
      panes[tab](snapshot);
      snapNext = false;
    }
    if (!focus) return;
    if (location.hash !== '#' + name) history.replaceState(null, '', '#' + name);
    const btn = $('tab-' + name);
    btn.focus({ preventScroll: true });
    btn.scrollIntoView({ block: jump ? 'start' : 'nearest', inline: 'nearest' });
    syncClocks();
  }
  tabs.forEach((name, i) => {
    const button = $('tab-' + name);
    button.onclick = () => switchTab(name);
    button.onkeydown = event => {
      const indexes = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 };
      if (!Object.hasOwn(indexes, event.key)) return;
      event.preventDefault();
      switchTab(tabs[(indexes[event.key] + tabs.length) % tabs.length]);
    };
  });
  $('open-map').onclick = () => switchTab('experts', true);
  $('ticker-btn').onclick = () => { selectFilter('all'); switchTab('logs', true); };
  $('activity-banner').onclick = () => { selectFilter('models'); switchTab('logs', true); };

  function render(d) {
    const previous = snapshot;
    const restarted = previous && d.uptime_s < previous.uptime_s;
    if (restarted || d.active_model_id !== previous?.active_model_id) {
      settle();
      values.clear();
      snapNext = true;
    }
    snapshot = d;
    const now = performance.now();
    // A long prefill can report zero elapsed on multiple consecutive polls.
    const prevElapsed = activeBase;
    activeBase = d.active?.elapsed_s || 0;
    if (d.active && previous?.active?.id === d.active.id && !restarted && d.state === 'Prefilling'
        && previous.state === d.state && !activeBase) activeBase = prevElapsed + (now - snapshotAt) / 1000;
    snapshotAt = now;
    offline = false;
    if (previous && !restarted && d.last_event && d.last_event.seq > (previous.last_event?.seq || 0)) {
      const ev = d.last_event;
      if (ev.kind !== 'rebalance') toast(ev.kind, ev.title, ev.detail, ev.ts);
    }
    write('hdr-host', d.host);
    write('hdr-uptime', uptime(d.uptime_s));
    renderState();
    renderBanner(d);
    renderInstruments(d);
    panes[tab](d);
    write('ticker-text', d.ticker_line || 'Ready');
    write('foot-cfg', [d.runtime, d.version].filter(Boolean).join(' · '));
    snapNext = false;
  }

  // No overlapping polls. A slow or failed fetch must not leave a stale
  // "Generating" state, advancing timers or an enabled model selector.
  let timer = 0;
  let request = null;
  function schedule(delay) {
    clearTimeout(timer);
    if (!paused && !document.hidden) timer = setTimeout(poll, delay);
  }

  async function poll() {
    if (request || paused || document.hidden) return;
    const controller = new AbortController();
    request = controller;
    const timeout = setTimeout(() => controller.abort(), 5000);
    let delay = 1000;
    try {
      const response = await fetch('/api/metrics', { cache: 'no-store', signal: controller.signal });
      if (!response.ok) throw new Error(response.statusText);
      const d = await response.json();
      if (request !== controller) return;
      if (!d.dflash || !d.hybrid || !d.state) throw new Error('Invalid metrics snapshot');
      render(d);
      delay = d.active || d.state === 'Loading' || d.queue_depth || modelAction ? 250 : 600;
    } catch (error) {
      if (request !== controller) return;
      if (!offline) console.warn('Metrics unavailable', error);
      offline = true;
      snapNext = true;
      settle();
      renderState();
    } finally {
      clearTimeout(timeout);
      if (request === controller) {
        request = null;
        schedule(delay);
      }
    }
  }

  function updateFeed() {
    if (request) request.abort();
    request = null;
    clearTimeout(timer);
    clearTimeout(clock);
    settle();
    snapNext = true;
    if (!paused && !document.hidden) poll();
  }

  $('pause-feed').onclick = () => {
    paused = !paused;
    const button = $('pause-feed');
    button.title = paused ? 'Resume dashboard updates' : 'Pause dashboard updates';
    button.setAttribute('aria-label', button.title);
    button.querySelector('use').setAttribute('href', paused ? '#play' : '#pause');
    renderState();
    updateFeed();
  };
  function followHash() {
    const name = location.hash.slice(1);
    const target = tabs.includes(name) ? name : 'requests';
    if (target !== tab) switchTab(target, false, false);
  }
  window.addEventListener('hashchange', followHash);
  followHash();
  document.addEventListener('visibilitychange', updateFeed);
  updateFeed();
})();
