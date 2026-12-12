(() => {
  const $ = (id) => document.getElementById(id);

  function escHtml(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function fmtInt(n) {
    return Math.round(n || 0).toLocaleString('en-US');
  }

  function fmtCompact(n) {
    const v = Number(n) || 0;
    if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M';
    if (v >= 1e3) return (v / 1e3).toFixed(v >= 1e4 ? 0 : 1) + 'k';
    return String(Math.round(v));
  }

  function fmtDur(s) {
    const v = Number(s) || 0;
    if (v < 1) return v.toFixed(2) + ' s';
    if (v < 60) return v.toFixed(1) + ' s';
    if (v < 3600) return (v / 60).toFixed(1) + ' min';
    return (v / 3600).toFixed(1) + ' h';
  }

  function niceCeil(val, floor) {
    const v = Math.max(val || 0, floor);
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
      if (m * mag >= v * 1.1) return m * mag;
    }
    return 10 * mag;
  }

  function shortModelTag(id) {
    const s = String(id || '').trim();
    if (!s) return { label: '-', cls: '' };
    const low = s.toLowerCase();
    if (low.includes('177b')) {
      return { label: '177B Q4', cls: 'q4' };
    }
    if (low.includes('uncensored') && low.includes('q8')) {
      return { label: 'Q8 Unc', cls: 'q8' };
    }
    if (low.includes('uncensored') && low.includes('q4')) {
      return { label: 'Q4 Unc', cls: 'q4' };
    }
    if (low.includes('q8')) {
      return { label: 'Q8_0', cls: 'q8' };
    }
    if (low.includes('q5') || low.includes('ud-q5')) {
      return { label: 'UD-Q5', cls: 'q4' };
    }
    if (low.includes('q4') || low.includes('ud-q4')) {
      return { label: 'UD-Q4', cls: 'q4' };
    }
    if (low.includes('bf16')) {
      return { label: 'BF16', cls: '' };
    }
    if (low.includes('35b')) {
      return { label: '35B-A3B', cls: 'q4' };
    }
    return { label: s.length > 12 ? s.slice(0, 12) + '…' : s, cls: '' };
  }

  // Smooth 60fps exponential interpolator for numeric telemetry
  class SmoothNum {
    constructor(speed = 10, eps = 0.03) {
      this.cur = 0;
      this.target = 0;
      this.speed = speed;
      this.eps = eps;
      this.hasValue = false;
      this.dirty = false;
    }
    set(val, snap = false) {
      if (val === null || val === undefined || Number.isNaN(val)) {
        this.hasValue = false;
        this.cur = 0;
        this.target = 0;
        this.dirty = false;
        return;
      }
      if (!this.hasValue || snap) {
        this.cur = snap ? val : val * 0.78;
        this.hasValue = true;
        this.dirty = true;
      }
      if (this.target !== val) {
        this.target = val;
        this.dirty = true;
      }
    }
    clear() {
      this.hasValue = false;
      this.cur = 0;
      this.target = 0;
      this.dirty = false;
    }
    step(dt) {
      if (!this.hasValue) return false;
      const diff = this.target - this.cur;
      if (Math.abs(diff) <= this.eps) {
        if (this.cur !== this.target || this.dirty) {
          this.cur = this.target;
          this.dirty = false;
          return true;
        }
        return false;
      }
      const alpha = 1 - Math.exp(-dt * this.speed);
      this.cur += diff * alpha;
      this.dirty = false;
      return true;
    }
  }

  // Animated KPIs & chart scales
  const animDec = new SmoothNum(11, 0.04);
  const animPre = new SmoothNum(11, 0.4);
  const animTier0 = new SmoothNum(9, 0.04);
  const animTier1 = new SmoothNum(9, 0.04);
  const animActRate = new SmoothNum(12, 0.05);
  const animActOut = new SmoothNum(14, 0.4);
  const animDecMax = new SmoothNum(7, 0.5);
  const animPreMax = new SmoothNum(7, 1.0);

  // Live state for rAF loop
  let lastSnapshot = null;
  let lastFrameTs = performance.now();
  let loadingClockBaseS = 0;
  let loadingClockSyncMs = 0;
  let isCurrentlyLoading = false;
  let actClockBaseS = 0;
  let actClockSyncMs = 0;
  let hasActiveRequest = false;
  let sparkDecState = { series: [], live: false };
  let sparkPreState = { series: [], live: false };
  let sparkDecDirty = false;
  let sparkPreDirty = false;

  // Tabs & log controls
  let activeTab = 'requests';
  let logFilter = 'all'; // 'all' | 'models' | 'warn'
  let logLive = true;
  let lastLogsSig = '';
  let lastReqSig = '';
  let lastHwSig = '';
  let lastBarsSig = '';

  function switchTab(tabName) {
    activeTab = tabName;
    document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
    document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + tabName));
  }

  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  $('ticker-btn').addEventListener('click', () => switchTab('logs'));

  function setLogFilter(mode) {
    logFilter = mode;
    $('log-all').classList.toggle('active', mode === 'all');
    $('log-models').classList.toggle('active', mode === 'models');
    $('log-warn').classList.toggle('active', mode === 'warn');
    lastLogsSig = '';
    if (lastSnapshot) renderLogs(lastSnapshot, true);
  }

  $('log-all').addEventListener('click', () => setLogFilter('all'));
  $('log-models').addEventListener('click', () => setLogFilter('models'));
  $('log-warn').addEventListener('click', () => setLogFilter('warn'));
  $('log-live').addEventListener('click', () => {
    logLive = !logLive;
    $('log-live').classList.toggle('active', logLive);
    if (logLive && lastSnapshot) {
      lastLogsSig = '';
      renderLogs(lastSnapshot, true);
    }
  });

  // Clicking the activity banner jumps straight to Logs -> Models filter
  const actBanner = $('activity-banner');
  if (actBanner) {
    actBanner.style.cursor = 'pointer';
    actBanner.title = 'Click to view model switch logs';
    actBanner.addEventListener('click', () => {
      switchTab('logs');
      setLogFilter('models');
    });
  }

  // Build static 640-hexagon honeycomb SVG (32 cols x 20 rows, pointy-top)
  const HEX_COLS = 32;
  const HEX_ROWS = 20;
  const hexNodes = [];
  function initHexGrid() {
    const svg = $('hex-grid');
    const r = 6.7;
    const dx = Math.sqrt(3) * r + 1.8;
    const dy = 1.5 * r + 1.2;
    const ox = 10;
    const oy = 10;
    const ns = 'http://www.w3.org/2000/svg';
    const frag = document.createDocumentFragment();
    for (let row = 0; row < HEX_ROWS; row++) {
      for (let col = 0; col < HEX_COLS; col++) {
        const cx = ox + col * dx + (row % 2 === 1 ? dx * 0.5 : 0);
        const cy = oy + row * dy;
        const pts = [];
        for (let k = 0; k < 6; k++) {
          const ang = (Math.PI / 180) * (60 * k - 30);
          pts.push(`${(cx + r * Math.cos(ang)).toFixed(1)},${(cy + r * Math.sin(ang)).toFixed(1)}`);
        }
        const poly = document.createElementNS(ns, 'polygon');
        poly.setAttribute('points', pts.join(' '));
        poly.setAttribute('fill', '#1D242B');
        poly.setAttribute('stroke', '#0E1114');
        poly.setAttribute('stroke-width', '0.8');
        frag.appendChild(poly);
        hexNodes.push(poly);
      }
    }
    svg.appendChild(frag);
  }
  initHexGrid();

  // Smooth Catmull-Rom -> Cubic Bezier path clamped inside [minY, maxY]
  function buildSmoothPath(pts, minY, maxY) {
    if (pts.length < 2) return '';
    const clamp = (v) => Math.max(minY, Math.min(maxY, v));
    let d = `M${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
    for (let i = 0; i < pts.length - 1; i++) {
      const p0 = pts[Math.max(0, i - 1)];
      const p1 = pts[i];
      const p2 = pts[i + 1];
      const p3 = pts[Math.min(pts.length - 1, i + 2)];

      // Keep flat zero segments cleanly grounded without dipping
      if (p1[1] >= maxY - 0.1 && p2[1] >= maxY - 0.1) {
        d += ` L${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
        continue;
      }
      const c1x = p1[0] + (p2[0] - p0[0]) / 6;
      const c1y = clamp(p1[1] + (p2[1] - p0[1]) / 6);
      const c2x = p2[0] - (p3[0] - p1[0]) / 6;
      const c2y = clamp(p2[1] - (p3[1] - p1[1]) / 6);
      d += ` C${c1x.toFixed(1)},${c1y.toFixed(1)} ${c2x.toFixed(1)},${c2y.toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`;
    }
    return d;
  }

  function drawSparkline(svgId, maxId, gradId, series, yMaxDisplay, stroke, live) {
    const svg = $(svgId);
    const W = svg.viewBox.baseVal.width || 420;
    const H = svg.viewBox.baseVal.height || 120;
    const padB = 6;
    const padT = 10;
    const yMax = Math.max(yMaxDisplay, 1);
    $(maxId).textContent = fmtCompact(yMax);

    const n = series.length;
    if (n < 2) return;
    const baseY = H - padB;
    const plotH = baseY - padT;
    const midY = padT + plotH * 0.5;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * W;
      const v = Math.max(0, Number(series[i]) || 0);
      const y = baseY - (Math.min(v, yMax) / yMax) * plotH;
      pts.push([x, y]);
    }
    const lineD = buildSmoothPath(pts, padT, baseY);
    const areaD = `${lineD} L${W.toFixed(1)},${baseY} L0,${baseY} Z`;
    const lastPt = pts[pts.length - 1];
    const dotHtml = live
      ? `<circle cx="${lastPt[0].toFixed(1)}" cy="${lastPt[1].toFixed(1)}" r="7" fill="${stroke}" opacity="0.24"/>` +
        `<circle cx="${lastPt[0].toFixed(1)}" cy="${lastPt[1].toFixed(1)}" r="3.2" fill="${stroke}"/>`
      : '';

    svg.innerHTML =
      `<defs><linearGradient id="${gradId}" x1="0" y1="0" x2="0" y2="1">` +
      `<stop offset="0%" stop-color="${stroke}" stop-opacity="0.28"/>` +
      `<stop offset="100%" stop-color="${stroke}" stop-opacity="0.0"/>` +
      `</linearGradient></defs>` +
      `<line x1="0" y1="${midY.toFixed(1)}" x2="${W}" y2="${midY.toFixed(1)}" stroke="#262E36" stroke-dasharray="2,4" stroke-width="0.8" opacity="0.55"/>` +
      `<line x1="0" y1="${baseY}" x2="${W}" y2="${baseY}" stroke="#262E36" stroke-width="1"/>` +
      `<path d="${areaD}" fill="url(#${gradId})"/>` +
      `<path d="${lineD}" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>` +
      dotHtml;
  }

  function renderStackedBars(recent) {
    const items = recent.slice(0, 14).reverse();
    const sig = items.map((r) => `${r.id}:${r.prompt_tokens}:${r.output_tokens}`).join('|');
    if (sig === lastBarsSig) return;
    lastBarsSig = sig;

    const svg = $('bars-chart');
    $('bars-sub').textContent = `Last ${items.length}`;
    const W = 260, H = 195;
    const padL = 4, padR = 30, padT = 12, padB = 22;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const maxTot = Math.max(...items.map((r) => r.prompt_tokens + r.output_tokens), 100);
    const yMax = niceCeil(maxTot, 100);
    const midY = padT + plotH / 2;
    const baseY = padT + plotH;

    let html =
      `<line x1="${padL}" y1="${midY}" x2="${padL + plotW}" y2="${midY}" stroke="#262E36" stroke-dasharray="2,3" stroke-width="1"/>` +
      `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="#262E36" stroke-width="1"/>` +
      `<text x="${W - 2}" y="${padT + 4}" text-anchor="end" fill="#7E8993" font-family="Geist Mono,monospace" font-size="10">${fmtCompact(yMax)}</text>` +
      `<text x="${W - 2}" y="${midY + 3}" text-anchor="end" fill="#7E8993" font-family="Geist Mono,monospace" font-size="10">${fmtCompact(yMax / 2)}</text>` +
      `<text x="${W - 2}" y="${baseY + 3}" text-anchor="end" fill="#7E8993" font-family="Geist Mono,monospace" font-size="10">0</text>` +
      `<text x="${padL}" y="${H - 4}" text-anchor="start" fill="#7E8993" font-family="Geist Mono,monospace" font-size="10">Oldest</text>` +
      `<text x="${padL + plotW}" y="${H - 4}" text-anchor="end" fill="#7E8993" font-family="Geist Mono,monospace" font-size="10">Latest</text>`;

    if (items.length > 0) {
      const gap = items.length > 8 ? 4 : 8;
      const barW = Math.min(72, Math.max(8, (plotW - gap * (items.length + 1)) / items.length));
      const totalUsed = barW * items.length + gap * (items.length - 1);
      const startX = padL + (plotW - totalUsed) / 2;
      items.forEach((r, i) => {
        const x = startX + i * (barW + gap);
        const pH = (r.prompt_tokens / yMax) * plotH;
        const gH = (r.output_tokens / yMax) * plotH;
        if (pH > 0.5) {
          html += `<rect x="${x.toFixed(1)}" y="${(baseY - pH).toFixed(1)}" width="${barW.toFixed(1)}" height="${pH.toFixed(1)}" rx="1" fill="#5E6A75"/>`;
        }
        if (gH > 0.5) {
          html += `<rect x="${x.toFixed(1)}" y="${(baseY - pH - gH).toFixed(1)}" width="${barW.toFixed(1)}" height="${gH.toFixed(1)}" rx="1" fill="#FF7A3D"/>`;
        }
      });
    }
    svg.innerHTML = html;
  }

  function renderHexGrid(tiers, heat) {
    for (let i = 0; i < hexNodes.length && i < tiers.length; i++) {
      const t = tiers[i];
      const h = (heat[i] || 0) / 255;
      const node = hexNodes[i];
      const baseAlpha = 0.24 + ((i * 37) % 19) * 0.014;
      const alpha = Math.min(1.0, baseAlpha + h * 0.76);
      if (t === 0) {
        node.setAttribute('fill', h > 0.55 ? '#E9ECEE' : '#C2CAD0');
        node.setAttribute('fill-opacity', alpha.toFixed(2));
        node.setAttribute('stroke', h > 0.72 ? '#FF7A3D' : '#0E1114');
        node.setAttribute('stroke-width', h > 0.72 ? '1.1' : '0.8');
      } else if (t === 1) {
        node.setAttribute('fill', h > 0.55 ? '#8EC0F0' : '#6E9CC9');
        node.setAttribute('fill-opacity', alpha.toFixed(2));
        node.setAttribute('stroke', h > 0.72 ? '#FF7A3D' : '#0E1114');
        node.setAttribute('stroke-width', h > 0.72 ? '1.1' : '0.8');
      } else {
        node.setAttribute('fill', '#5E6A75');
        node.setAttribute('fill-opacity', '0.32');
        node.setAttribute('stroke', '#0E1114');
        node.setAttribute('stroke-width', '0.8');
      }
    }
  }

  function resolveGpus(d) {
    const gpus = (d.hardware && d.hardware.gpus) || [];
    const isTp2 = (d.mode || '').includes('TP=2');
    const hotGpu = isTp2 ? (gpus[0] || null) : (gpus.find((g) => g.is_hot) || gpus[0] || null);
    const coldGpu = isTp2 ? (gpus[1] || null) : (gpus.find((g) => !g.is_hot && g !== hotGpu) || null);
    const hotName = hotGpu ? (hotGpu.short_name || hotGpu.name) : 'Hot GPU';
    const coldName = coldGpu ? (coldGpu.short_name || coldGpu.name) : 'Cold GPU';
    return { gpus, hotGpu, coldGpu, hotName, coldName };
  }

  function renderHardware(d) {
    const hw = d.hardware || { gpus: [], cpu_model: 'Host System', cpu_pct: 0, ram_used_gib: 0, ram_total_gib: 0 };
    const gpus = hw.gpus || [];
    $('tab-hw-cnt').textContent = `${gpus.length} GPU${gpus.length === 1 ? '' : 's'}`;

    let html = '';
    gpus.forEach((g) => {
      const pct = g.vram_total_gib > 0 ? Math.min(100, (g.vram_used_gib / g.vram_total_gib) * 100) : 0;
      const roleCls = g.is_hot ? 'hot' : 'cold';
      const cardCls = g.is_hot ? 'hot-card' : 'cold-card';
      const pwrStr = g.power_limit_w > 0
        ? `${g.power_w.toFixed(1)} / ${g.power_limit_w.toFixed(0)} W · ${g.util_pct.toFixed(0)}%`
        : `${g.power_w.toFixed(1)} W · ${g.util_pct.toFixed(0)}%`;
      const memLabel = g.name.includes('8060S') ? 'Unified VRAM + GTT' : 'VRAM';
      html += `
        <div class="hw-block ${cardCls}">
          <div class="hw-title-row">
            <span class="hw-name">GPU ${g.index} · ${escHtml(g.name)}</span>
            <span class="hw-tag">${g.temp_c.toFixed(0)} °C · ${escHtml(g.link)}</span>
          </div>
          <div class="hw-role ${roleCls}">${escHtml(g.role)}</div>
          <div class="hw-bar"><div class="hw-bar-fill ${roleCls}" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="kv-list">
            <div class="kv-row"><span>${memLabel}</span><span>${g.vram_used_gib.toFixed(1)} / ${g.vram_total_gib.toFixed(1)} GiB (${pct.toFixed(0)}%)</span></div>
            <div class="kv-row"><span>Power · Util</span><span>${pwrStr}</span></div>
            <div class="kv-row"><span>Experts held</span><span>${fmtInt(g.experts_held)}</span></div>
            <div class="kv-row"><span>Stack</span><span>${escHtml(g.driver)}</span></div>
          </div>
        </div>`;
    });

    const ramPct = hw.ram_total_gib > 0 ? Math.min(100, (hw.ram_used_gib / hw.ram_total_gib) * 100) : 0;
    const resident = (d.hybrid.hot_experts_total || 0) + (d.hybrid.cold_experts_total || 0);
    html += `
      <div class="hw-block">
        <div class="hw-title-row">
          <span class="hw-name">${escHtml(hw.cpu_model || 'Host System')}</span>
          <span class="hw-tag">CPU ${hw.cpu_pct.toFixed(0)}%</span>
        </div>
        <div class="hw-role">PLE Engram mmap · Prefix Cache · Host Bridge</div>
        <div class="hw-bar"><div class="hw-bar-fill" style="width:${ramPct.toFixed(1)}%"></div></div>
        <div class="kv-list">
          <div class="kv-row"><span>System RAM</span><span>${hw.ram_used_gib.toFixed(1)} / ${hw.ram_total_gib.toFixed(1)} GiB</span></div>
          <div class="kv-row"><span>Experts resident</span><span>${fmtInt(resident)} of ${fmtInt(d.hybrid.total_experts)}</span></div>
          <div class="kv-row"><span>Regime · Runtime</span><span>${escHtml(d.regime || '-')} · ${escHtml(d.runtime || d.mode)}</span></div>
          <div class="kv-row"><span>Context · KV</span><span>${fmtCompact(d.max_ctx)} · ${escHtml(d.kv_quant)} · ${escHtml(d.version)}</span></div>
        </div>
      </div>`;

    if (html !== lastHwSig) {
      lastHwSig = html;
      $('hw-grid').innerHTML = html;
    }
  }

  function renderDFlash(d, hotName, coldName) {
    const df = d.dflash;
    const h = d.hybrid;
    $('tab-df-badge').textContent = df.enabled
      ? (df.total_rounds > 0 ? `${df.avg_accept.toFixed(2)}/8` : 'ON')
      : 'OFF';
    $('tab-df-badge').classList.toggle('hot', df.enabled && d.active !== null);
    $('df-status').textContent = df.enabled ? 'ON (Lossless Rejection Sampling)' : 'OFF';
    $('df-mode').textContent = df.verify_mode || '-';
    $('df-acc').textContent = df.total_rounds > 0 ? `${df.avg_accept.toFixed(2)} / 8` : '-';
    $('df-rounds').textContent = fmtInt(df.total_rounds);
    const copies = df.copy_draft_hits || 0;
    const neural = df.total_rounds - copies;
    $('df-copy').textContent = fmtInt(copies);
    $('df-copy-yield').textContent = copies && df.copy_commits != null
      ? (df.copy_commits / copies).toFixed(2) : '-';
    $('df-neural-yield').textContent = neural && df.copy_commits != null
      ? ((df.total_commits - df.copy_commits) / neural).toFixed(2) : '-';
    $('df-draft-ms').textContent = df.last_draft_ms > 0 ? `${df.last_draft_ms.toFixed(2)} ms` : '-';
    $('df-verify-ms').textContent = df.last_verify_ms > 0 ? `${df.last_verify_ms.toFixed(2)} ms` : '-';

    const mh = df.m_hist || [];
    const maxM = Math.max(...mh.slice(2, 9), 1);
    const mBox = $('m-hist-bars');
    if (mBox.children.length !== 7) {
      let mHtml = '';
      for (let m = 2; m <= 8; m++) {
        mHtml += `
          <div class="m-row">
            <span class="m-label">M${m}</span>
            <div class="m-track"><div class="m-fill" id="m-fill-${m}" style="width:0%"></div></div>
            <span class="m-cnt" id="m-cnt-${m}">0</span>
          </div>`;
      }
      mBox.innerHTML = mHtml;
    }
    for (let m = 2; m <= 8; m++) {
      const c = mh[m] || 0;
      const pct = (c / maxM) * 100;
      const fillEl = $(`m-fill-${m}`);
      const cntEl = $(`m-cnt-${m}`);
      if (fillEl) fillEl.style.width = `${pct.toFixed(1)}%`;
      if (cntEl) cntEl.textContent = fmtInt(c);
    }

    const epl = h.experts_per_layer || (h.hot_per_layer + h.cold_per_layer) || 0;
    const isHybridBuild = h.is_hybrid || (d.mode || '').includes('HYBRID');
    const isAllHot = isHybridBuild && h.cold_per_layer === 0 && h.hot_per_layer > 0;

    $('hyb-head').textContent = isHybridBuild
      ? `${hotName.toUpperCase()} + ${coldName.toUpperCase()} SPLIT`
      : `${hotName.toUpperCase()} EXECUTION`;
    $('hyb-regime').textContent = d.regime || (h.is_hybrid ? (isAllHot ? 'All-Hot Single-GPU' : 'Hybrid Overflow') : 'Single-GPU');
    $('lbl-hyb-hot').textContent = `${hotName} hot experts / layer`;
    $('lbl-hyb-cold').textContent = `${coldName} cold experts / layer`;
    $('lbl-hyb-evtx').textContent = `${hotName} spine + TX (ev_tx)`;
    $('lbl-hyb-hip').textContent = `${coldName} cold worker (hip_cold)`;
    $('lbl-hyb-enq').textContent = `${hotName} enqueue (enq)`;

    $('hyb-hot-l').textContent = epl > 0
      ? `${h.hot_per_layer} / ${epl} (${(100 * h.hot_per_layer / epl).toFixed(1)}%)`
      : '-';
    $('hyb-cold-l').textContent = epl > 0
      ? (isAllHot ? `0 / ${epl} (All-Hot)` : `${h.cold_per_layer} / ${epl} (${(100 * h.cold_per_layer / epl).toFixed(1)}%)`)
      : '-';
    $('hyb-hit').textContent = epl > 0 ? `${h.hot_hit_pct.toFixed(1)}%` : '-';
    $('hyb-zc').textContent = isAllHot ? '100.0% (0 cold)' : (h.is_hybrid && epl > 0 ? `${h.zero_cold_pct.toFixed(1)}%` : '-');
    $('hyb-evtx').textContent = h.is_hybrid && h.ev_tx_ms > 0 ? `${h.ev_tx_ms.toFixed(2)} ms` : '-';
    $('hyb-hip').textContent = isAllHot ? '0.00 ms (bypassed)' : (h.is_hybrid && h.hip_cold_ms > 0 ? `${h.hip_cold_ms.toFixed(2)} ms` : '-');
    $('hyb-enq').textContent = h.is_hybrid && h.cuda_enq_ms > 0 ? `${h.cuda_enq_ms.toFixed(2)} ms` : '-';
  }

  // Toast notifications
  let lastEventSeq = null;
  function showToast(kind, title, detail, ts) {
    const stack = $('toast-stack');
    if (!stack) return;
    while (stack.children.length >= 3) {
      stack.firstElementChild.remove();
    }
    const el = document.createElement('div');
    el.className = `toast ${kind || 'loading'}`;
    el.innerHTML =
      `<div class="toast-head">` +
      `<span class="toast-title">${escHtml(title)}</span>` +
      `<span class="toast-ts">${escHtml(ts || new Date().toTimeString().slice(0, 8))}</span>` +
      `</div>` +
      `<div class="toast-body">${escHtml(detail)}</div>`;
    el.addEventListener('click', () => el.remove());
    stack.appendChild(el);
    const ttl = kind === 'error' ? 10000 : 6500;
    setTimeout(() => {
      el.classList.add('fade-out');
      setTimeout(() => el.remove(), 260);
    }, ttl);
  }

  function processLifecycleEvent(d) {
    const ev = d.last_event;
    if (!ev) return;
    if (lastEventSeq === null) {
      lastEventSeq = ev.seq;
      return;
    }
    if (ev.seq > lastEventSeq) {
      lastEventSeq = ev.seq;
      if (ev.kind !== 'rebalance') {
        showToast(ev.kind, ev.title, ev.detail, ev.ts);
      }
    }
  }

  // Model selector + optimistic immediate feedback
  let lastModelsSig = '';
  let modelBusy = false;
  let optimisticBanner = null; // { badge, text, startedMs }

  const modelSel = $('model-select');
  const unloadBtn = $('btn-unload');

  if (modelSel) {
    modelSel.addEventListener('change', async () => {
      const target = modelSel.value;
      if (!target) return;
      const optLabel = modelSel.options[modelSel.selectedIndex]?.textContent?.replace(/ ●$/, '') || target;
      modelBusy = true;
      modelSel.disabled = true;
      if (unloadBtn) unloadBtn.disabled = true;
      optimisticBanner = {
        badge: 'SWITCHING',
        text: `Requesting model switch -> ${optLabel}...`,
        startedMs: performance.now(),
      };
      isCurrentlyLoading = true;
      loadingClockBaseS = 0;
      loadingClockSyncMs = performance.now();
      renderActivityBanner(lastSnapshot);
      try {
        await fetch('/api/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: target }),
        });
      } catch (err) {
        showToast('error', 'Model switch request failed', String(err));
      }
      modelBusy = false;
      schedulePoll(60);
    });
  }

  if (unloadBtn) {
    unloadBtn.addEventListener('click', async () => {
      modelBusy = true;
      unloadBtn.disabled = true;
      if (modelSel) modelSel.disabled = true;
      optimisticBanner = {
        badge: 'UNLOADING',
        text: 'Unloading current model and releasing GPU VRAM...',
        startedMs: performance.now(),
      };
      renderActivityBanner(lastSnapshot);
      try {
        await fetch('/api/models/unload', { method: 'POST' });
      } catch (err) {
        showToast('error', 'Unload request failed', String(err));
      }
      modelBusy = false;
      schedulePoll(60);
    });
  }

  function renderModelPicker(d) {
    if (!modelSel) return;
    const models = d.models || [];
    const activeId = d.active_model_id || '';
    const loadingId = d.loading_model_id || '';
    const isBusy = modelBusy || !!loadingId || d.active !== null;

    const sig = JSON.stringify({
      models: models.map((m) => [m.id, m.name, m.status]),
      activeId,
      loadingId,
      fallback: d.model_name,
    });
    if (sig !== lastModelsSig) {
      lastModelsSig = sig;
      modelSel.innerHTML = '';
      if (!activeId && !loadingId) {
        const ph = document.createElement('option');
        ph.value = '';
        ph.textContent = 'No model loaded — select...';
        ph.selected = true;
        modelSel.appendChild(ph);
      }
      if (models.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = d.model_name || 'No model';
        modelSel.appendChild(opt);
      } else {
        for (const m of models) {
          const opt = document.createElement('option');
          opt.value = m.id;
          const tag = m.status === 'loading' ? ' (loading...)' : m.status === 'loaded' ? ' ●' : '';
          opt.textContent = `${m.name || m.id}${tag}`;
          if ((loadingId && m.id === loadingId) || (!loadingId && m.id === activeId)) {
            opt.selected = true;
          }
          modelSel.appendChild(opt);
        }
      }
    }
    modelSel.disabled = isBusy || models.length <= 1;
    if (unloadBtn) {
      unloadBtn.hidden = models.length <= 1 || (!activeId && !loadingId);
      unloadBtn.disabled = isBusy || !activeId || models.length <= 1;
    }
  }

  function renderActivityBanner(d) {
    const banner = $('activity-banner');
    if (!banner) return;

    if (d && d.state === 'Loading') {
      optimisticBanner = null;
      banner.hidden = false;
      banner.className = 'activity-banner';
      const detail = d.status_detail || d.model_name || 'Loading model...';
      $('act-badge').textContent = /switching/i.test(detail) ? 'SWITCHING' : 'LOADING';
      $('act-text').textContent = detail;
      return;
    }

    if (optimisticBanner) {
      banner.hidden = false;
      banner.className = 'activity-banner';
      $('act-badge').textContent = optimisticBanner.badge;
      $('act-text').textContent = optimisticBanner.text;
      return;
    }

    if (d && d.last_error) {
      banner.hidden = false;
      banner.className = 'activity-banner err';
      $('act-badge').textContent = 'ERROR';
      $('act-text').textContent = d.last_error;
      $('act-timer').textContent = '';
      return;
    }

    if (d && d.state === 'Unloaded') {
      banner.hidden = false;
      banner.className = 'activity-banner unloaded';
      $('act-badge').textContent = 'UNLOADED';
      $('act-text').textContent = d.status_detail || 'No model loaded · pick a model above or send a request to auto-load';
      $('act-timer').textContent = '';
      return;
    }

    banner.hidden = true;
  }

  function renderActiveBox(d) {
    const ab = $('active-slot-box');
    if (!d.active) {
      hasActiveRequest = false;
      ab.style.display = 'none';
      return;
    }
    const a = d.active;
    const ctxPct = d.max_ctx > 0 ? Math.min(100, (100 * a.ctx_pos) / d.max_ctx) : 0;
    const outPct = a.max_tokens > 0 ? Math.min(100, (100 * a.output_tokens) / a.max_tokens) : 0;
    const tag = shortModelTag(a.model || d.active_model_id);

    if (!hasActiveRequest || ab.dataset.reqId !== a.id) {
      hasActiveRequest = true;
      ab.dataset.reqId = a.id;
      ab.style.display = 'flex';
      ab.innerHTML = `
        <div class="active-top">
          <span id="act-meta"></span>
          <span id="act-rate" class="active-accent"></span>
        </div>
        <div class="active-top" style="color:#7E8993;font-size:11.5px">
          <span id="act-tokens"></span>
          <span id="act-ctx"></span>
        </div>
        <div class="progress-track"><div id="act-fill" class="progress-fill" style="width:0%"></div></div>`;
      animActRate.set(a.decode_tps, true);
      animActOut.set(a.output_tokens, true);
    } else {
      animActRate.set(a.decode_tps);
      animActOut.set(a.output_tokens);
    }

    actClockBaseS = a.elapsed_s || 0;
    actClockSyncMs = performance.now();

    const metaEl = $('act-meta');
    if (metaEl) {
      metaEl.innerHTML = `${escHtml(a.id)} · <span class="model-chip ${tag.cls}">${escHtml(tag.label)}</span> · ${escHtml(a.endpoint)} · T=${a.temp.toFixed(2)}`;
    }
    const fillEl = $('act-fill');
    if (fillEl) fillEl.style.width = `${outPct.toFixed(1)}%`;

    ab.dataset.maxTok = String(a.max_tokens);
    ab.dataset.promptTok = String(a.prompt_tokens);
    ab.dataset.cachedTok = String(a.cached_tokens);
    ab.dataset.ctxPos = String(a.ctx_pos);
    ab.dataset.maxCtx = String(d.max_ctx);
    ab.dataset.ctxPct = ctxPct.toFixed(0);
    ab.dataset.state = d.state;
  }

  function renderLogs(d, force = false) {
    const allLogs = d.logs || [];
    const modelCnt = allLogs.filter((l) => l.source === 'model').length;
    const hint = $('log-count-hint');
    if (hint) {
      const pauseTxt = logLive ? '' : 'paused · ';
      hint.textContent = `${pauseTxt}${allLogs.length} entries · ${modelCnt} model event${modelCnt === 1 ? '' : 's'}`;
    }
    if (!logLive && !force) return;

    const filtered = allLogs.filter((l) => {
      if (logFilter === 'all') return true;
      if (logFilter === 'warn') return l.level === 'warn';
      if (logFilter === 'models') {
        return l.source === 'model' || /Switching|Loaded |Unloaded|Loading /i.test(l.msg);
      }
      return true;
    }).slice().reverse();

    const sig = `${logFilter}:${filtered.length}:${filtered[0]?.ts || ''}:${filtered[0]?.msg || ''}`;
    if (sig === lastLogsSig && !force) return;
    lastLogsSig = sig;

    const container = $('log-list');
    if (filtered.length === 0) {
      container.innerHTML = `<div class="muted-line" style="padding:8px 4px">No ${logFilter === 'models' ? 'model switch' : logFilter === 'warn' ? 'warning' : ''} log entries yet.</div>`;
      return;
    }

    container.innerHTML = filtered.map((l) => {
      const isModel = l.source === 'model';
      const isWarn = l.level === 'warn';
      const lineCls = isWarn ? 'log-line lvl-warn' : isModel ? 'log-line src-model' : 'log-line';
      const srcCls = isWarn ? 'log-src warn' : isModel ? 'log-src model' : l.source === 'hybrid' ? 'log-src hybrid' : 'log-src';
      return `<div class="${lineCls}"><span class="log-ts">${escHtml(l.ts)}</span><span class="${srcCls}">${escHtml(l.source)}</span><span class="log-msg">${escHtml(l.msg)}</span></div>`;
    }).join('');
  }

  function render(d) {
    lastSnapshot = d;
    const { hotName, coldName } = resolveGpus(d);
    const h = d.hybrid;
    const isHybridBuild = h.is_hybrid || (d.mode || '').includes('HYBRID');
    const isAllHot = isHybridBuild && h.cold_per_layer === 0 && h.hot_per_layer > 0;

    // Lifecycle toasts & banner
    processLifecycleEvent(d);
    if (d.state === 'Loading') {
      isCurrentlyLoading = true;
      loadingClockBaseS = d.loading_elapsed_s || 0;
      loadingClockSyncMs = performance.now();
    } else if (!modelBusy) {
      isCurrentlyLoading = false;
      optimisticBanner = null;
    }
    renderActivityBanner(d);

    // Header
    renderModelPicker(d);
    $('hdr-mode').textContent = d.mode;
    $('hdr-host').textContent = d.host;

    const regEl = $('hdr-regime');
    if (regEl) {
      if (d.state === 'Loading' || d.state === 'Unloaded' || h.total_experts === 0) {
        regEl.hidden = true;
      } else if (isAllHot) {
        regEl.hidden = false;
        regEl.textContent = 'ALL-HOT · 0 COLD';
        regEl.className = 'regime-pill all-hot';
        regEl.title = d.regime || 'All-Hot Single-GPU';
      } else if (h.is_hybrid && h.cold_per_layer > 0) {
        regEl.hidden = false;
        regEl.textContent = `OVERFLOW ${h.hot_per_layer}/${h.cold_per_layer}`;
        regEl.className = 'regime-pill';
        regEl.title = d.regime || 'Hybrid Overflow';
      } else if (d.regime) {
        regEl.hidden = false;
        regEl.textContent = d.regime.toUpperCase();
        regEl.className = 'regime-pill all-hot';
      } else {
        regEl.hidden = true;
      }
    }

    const rtEl = $('hdr-runtime');
    if (rtEl) {
      if (d.runtime) {
        rtEl.hidden = false;
        rtEl.textContent = d.runtime;
      } else {
        rtEl.hidden = true;
      }
    }

    const stEl = $('hdr-state');
    const stDot = $('hdr-state-dot');
    const emblemWrap = $('brand-emblem-wrap');
    stEl.textContent = d.state;
    const stCls =
      d.state === 'Idle' ? 'idle'
      : d.state === 'Loading' ? 'loading'
      : d.state === 'Unloaded' ? 'unloaded'
      : d.state === 'Prefilling' ? 'prefill'
      : 'active';
    stEl.className = 'state-label ' + stCls;
    if (stDot) stDot.className = 'state-dot ' + stCls;
    if (emblemWrap) {
      emblemWrap.classList.toggle('live', stCls === 'active' || stCls === 'prefill');
      emblemWrap.classList.toggle('loading', stCls === 'loading');
    }

    // Hero DECODE
    const stStr = d.state || '';
    const isTp2 = (d.mode || '').includes('TP=2');
    const isGen = d.active !== null && (stStr.startsWith('Generating') || stStr === 'Thinking');
    const isC2 = stStr.includes('C2');
    const c8Match = stStr.match(/C8:\s*(\d+)/);
    const isC8 = !!c8Match;
    const decVal = isGen ? d.live_decode_tps : (d.last_request ? d.last_request.decode_tps : 0);
    const decKpi = $('dec-kpi');
    if (decVal > 0) {
      animDec.set(decVal, document.hidden);
      if (document.hidden) decKpi.textContent = decVal.toFixed(1);
    } else {
      animDec.clear();
      decKpi.textContent = '-';
    }
    decKpi.classList.toggle('live', isGen);
    const lastScope = (d.last_request && d.last_request.model)
      ? `last · ${shortModelTag(d.last_request.model)}`
      : 'last request';
    $('dec-scope').textContent = isGen
      ? (isC8 ? `live · C8 (${c8Match[1]} slots)` : isC2 ? 'live · C2' : 'live')
      : stStr === 'Loading' ? 'switching'
      : lastScope;

    if (stStr === 'Loading') {
      $('dec-sub').textContent = d.status_detail || 'loading model weights...';
    } else if (d.active) {
      const dfTxt = (!isC8 && d.dflash.enabled) ? ` · DFlash2 ${d.active.dflash_accept.toFixed(2)}/8` : '';
      const busyTxt = isC8 ? `${c8Match[1]} busy (C8)` : isC2 ? '2 busy (C2)' : '1 busy';
      $('dec-sub').textContent = `${busyTxt} · ${fmtInt(d.active.output_tokens)}/${fmtCompact(d.active.max_tokens)} tok${dfTxt}`;
    } else if (stStr === 'Unloaded') {
      $('dec-sub').textContent = 'unloaded · VRAM free';
    } else if (d.dflash.enabled) {
      $('dec-sub').textContent = isTp2
        ? `8 slots (C8) · idle · DFlash2 ${d.dflash.verify_mode}`
        : `1 slot · idle · DFlash2 ${d.dflash.verify_mode}`;
    } else {
      $('dec-sub').textContent = isTp2 ? '8 slots (C8) · idle' : '1 slot · idle';
    }

    const decSeries = d.decode_series || [];
    const decCeil = niceCeil(Math.max(...decSeries, 0), 200);
    animDecMax.set(decCeil, !animDecMax.hasValue);
    sparkDecState = { series: decSeries, live: isGen };
    sparkDecDirty = true;

    // Hero PREFILL (live while prefilling, muted last_request prefill rate when idle!)
    const isPre = d.state === 'Prefilling';
    const preKpi = $('pre-kpi');
    const lastPre = d.last_request ? d.last_request.prefill_tps : 0;
    if (isPre && d.live_prefill_tps > 0) {
      animPre.set(d.live_prefill_tps);
      preKpi.classList.add('live');
      preKpi.classList.remove('muted');
      $('pre-unit').style.display = 'inline';
      $('pre-scope').textContent = 'live';
    } else if (lastPre > 0) {
      animPre.set(lastPre);
      preKpi.classList.remove('live');
      preKpi.classList.add('muted');
      $('pre-unit').style.display = 'inline';
      $('pre-scope').textContent = 'last prefill';
    } else {
      animPre.clear();
      preKpi.textContent = '-';
      preKpi.classList.remove('live', 'muted');
      $('pre-unit').style.display = 'none';
      $('pre-scope').textContent = 'last prompt';
    }

    if (d.last_request) {
      const r = d.last_request;
      const cp = r.prompt_tokens > 0 ? Math.round((100 * r.cached_tokens) / r.prompt_tokens) : 0;
      $('pre-sub').textContent = `last prompt ${fmtInt(r.prompt_tokens)} tok in ${r.prefill_s.toFixed(2)} s · ${cp}% cached`;
    } else {
      $('pre-sub').textContent = 'no prompts yet';
    }

    const preSeries = d.prefill_series || [];
    const preCeil = niceCeil(Math.max(...preSeries, 0), 1000);
    animPreMax.set(preCeil, !animPreMax.hasValue);
    sparkPreState = { series: preSeries, live: isPre };
    sparkPreDirty = true;

    // Hero EXPERTS (dynamic GPU names + All-Hot awareness)
    const eplHero = h.experts_per_layer || (h.hot_per_layer + h.cold_per_layer) || 0;
    if (isHybridBuild) {
      $('lbl-tier0').textContent = `${hotName} Hot`;
      $('lbl-tier1').textContent = `${coldName} Cold`;
      if (eplHero > 0) {
        animTier0.set(isAllHot ? 100.0 : h.hot_hit_pct);
        animTier1.set(isAllHot ? 0.0 : h.cold_hit_pct);
        $('pct-tier2').textContent = 'mmap';
      } else {
        animTier0.clear();
        animTier1.clear();
        $('pct-tier0').textContent = '-';
        $('pct-tier1').textContent = '-';
        $('pct-tier2').textContent = '-';
      }
      if (d.state === 'Loading') {
        $('exp-profile-tag').textContent = 'loading weights...';
      } else if (d.state === 'Unloaded' || eplHero === 0) {
        $('exp-profile-tag').textContent = 'unloaded';
      } else if (isAllHot) {
        $('exp-profile-tag').textContent = 'all-hot · GPU graphs';
      } else {
        $('exp-profile-tag').textContent = h.profiled ? 'profiled hotness' : 'contiguous split';
      }
      $('hex-count').textContent = eplHero > 0
        ? `640 of ${fmtInt(h.total_experts)} shown · ${h.hot_per_layer}/${eplHero} hot`
        : d.state === 'Loading'
          ? `Uploading experts to ${hotName}...`
          : 'No model loaded';
      $('hex-legend').innerHTML = isAllHot
        ? `<span class="hl-accent">All-Hot on ${escHtml(hotName)}</span> · 0 cold · GPU Graphs`
        : `Bright: recent · <span class="hl-blue">Blue: ${escHtml(coldName)} cold</span>`;
    } else if (isTp2) {
      $('lbl-tier0').textContent = `${hotName} (Rank 0)`;
      $('lbl-tier1').textContent = `${coldName} (Rank 1)`;
      animTier0.set(eplHero > 0 ? 50.0 : 0);
      animTier1.set(eplHero > 0 ? 50.0 : 0);
      $('pct-tier2').textContent = eplHero > 0 ? 'mmap' : '-';
      $('exp-profile-tag').textContent = 'TP=2 NVFP4 · 50/50 shard';
      $('hex-count').textContent = eplHero > 0 ? `640 of ${fmtInt(h.total_experts)} shown · TP=2 sharded` : 'No model loaded';
      $('hex-legend').innerHTML = `<span class="hl-accent">Rank 0: ${escHtml(hotName)}</span> · <span class="hl-blue">Rank 1: ${escHtml(coldName)}</span> · 100% VRAM`;
    } else {
      $('lbl-tier0').textContent = `${hotName} VRAM`;
      $('lbl-tier1').textContent = 'Peer GPU';
      animTier0.set(eplHero > 0 ? 100.0 : 0);
      animTier1.set(0);
      $('pct-tier2').textContent = eplHero > 0 ? 'mmap' : '-';
      $('exp-profile-tag').textContent = 'single-gpu mode';
      $('hex-count').textContent = eplHero > 0 ? `640 of ${fmtInt(h.total_experts)} shown` : 'No model loaded';
      $('hex-legend').textContent = `Bright: recent · ${hotName} VRAM`;
    }
    renderHexGrid(d.hex_tiers || [], d.hex_heat || []);

    // Tab badges
    $('tab-req-cnt').textContent = fmtInt(d.requests_served);
    const lb = $('tab-log-badge');
    if (d.warn_count > 0) {
      lb.textContent = `${d.warn_count} warn`;
      lb.className = 'tab-badge warn';
    } else if (d.state === 'Loading') {
      lb.textContent = 'loading';
      lb.className = 'tab-badge warn';
    } else {
      lb.textContent = '';
      lb.className = 'tab-badge';
    }

    // Queue + Active request
    const qLine = $('queue-line');
    if (d.state === 'Loading') {
      qLine.textContent = d.status_detail || `Switching model -> ${d.loading_model_id || ''}...`;
      qLine.style.color = '#E9C341';
    } else if (d.queue_depth > 0) {
      qLine.textContent = `${d.queue_depth} request${d.queue_depth > 1 ? 's' : ''} waiting in queue`;
      qLine.style.color = '#FF7A3D';
    } else if (d.state === 'Unloaded') {
      qLine.textContent = 'Model unloaded · ready to load on demand';
      qLine.style.color = '';
    } else {
      qLine.textContent = 'Queue empty · no request is waiting';
      qLine.style.color = '';
    }
    renderActiveBox(d);

    // Recent Requests Table (with Model chip + Copy-drafter tag)
    const recent = d.recent_requests || [];
    const reqSig = recent.slice(0, 8).map((r) => `${r.id}:${r.output_tokens}:${r.decode_tps.toFixed(1)}:${r.model}:${r.copy_hits}`).join('|');
    if (reqSig !== lastReqSig) {
      lastReqSig = reqSig;
      const tbody = $('req-tbody');
      if (recent.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No completed requests yet</td></tr>';
      } else {
        tbody.innerHTML = recent.slice(0, 8).map((r) => {
          const fCls = r.finish_reason === 'length' ? 'fin-length' : r.finish_reason === 'tool_calls' ? 'fin-tool' : 'fin-stop';
          const tag = shortModelTag(r.model);
          const copyBadge = r.copy_hits > 0 ? `<span class="copy-tag" title="Suffix copy-drafter hits">cp ${r.copy_hits}</span>` : '';
          return `<tr>
            <td style="color:#7E8993">${escHtml(r.time_hms)}</td>
            <td>${escHtml(r.id)} <span class="${fCls}">· ${escHtml(r.finish_reason)}</span>${copyBadge}</td>
            <td><span class="model-chip ${tag.cls}" title="${escHtml(r.model || r.endpoint)}">${escHtml(tag.label)}</span></td>
            <td class="num">${fmtInt(r.output_tokens)}</td>
            <td class="num">${r.decode_tps.toFixed(1)}</td>
            <td class="num" style="color:#A7B0B8">${r.duration_s.toFixed(1)} s</td>
          </tr>`;
        }).join('');
      }
    }
    renderStackedBars(recent);

    // Last Request / Best / Prefix Cache / Totals
    if (d.last_request) {
      const r = d.last_request;
      const cp = r.prompt_tokens > 0 ? Math.round((100 * r.cached_tokens) / r.prompt_tokens) : 0;
      const tag = shortModelTag(r.model);
      const lm = $('last-model');
      if (lm) {
        lm.innerHTML = `<span class="model-chip ${tag.cls}" title="${escHtml(r.model)}">${escHtml(tag.label)}</span>`;
      }
      $('last-prompt').textContent = `${fmtInt(r.prompt_tokens)} tok in ${r.prefill_s.toFixed(2)} s`;
      $('last-cache').textContent = `${cp}%`;
      $('last-decode').textContent = `${r.decode_tps.toFixed(1)} tok/s`;
    }
    $('best-decode').textContent = d.best_decode_tps > 0 ? `${d.best_decode_tps.toFixed(1)} tok/s` : '-';
    $('best-prefill').textContent = d.best_prefill_tps > 0 ? `${fmtInt(d.best_prefill_tps)} tok/s` : '-';

    const pc = d.prefix_cache;
    $('pc-cached').textContent = `${pc.entries} chat${pc.entries === 1 ? '' : 's'} · ${(pc.used_mb / 1024).toFixed(2)} GiB`;
    $('pc-hits').textContent = `${pc.hits_live} / ${pc.hits_ckpt_fast + pc.hits_ckpt_full} / ${pc.misses}`;
    $('pc-evict').textContent = fmtInt(pc.evictions);

    $('tot-reqs').textContent = fmtInt(d.requests_served);
    $('tot-out').textContent = fmtInt(d.tokens_written);
    $('tot-in').textContent = fmtInt(d.prompt_tokens_total);
    $('tot-cached').textContent = fmtInt(d.reused_from_cache_total);
    $('tot-read-t').textContent = fmtDur(d.time_reading_s);
    $('tot-gen-t').textContent = fmtDur(d.time_generating_s);
    $('tot-avg-dec').textContent = d.avg_decode_tps > 0 ? `${d.avg_decode_tps.toFixed(1)} tok/s` : '-';
    $('tot-avg-pre').textContent = d.avg_prefill_tps > 0 ? `${fmtInt(d.avg_prefill_tps)} tok/s` : '-';
    $('tot-uptime').textContent = fmtDur(d.uptime_s);

    renderDFlash(d, hotName, coldName);
    renderHardware(d);
    renderLogs(d, false);

    // Footer
    $('ticker-text').textContent = d.ticker_line || 'ready';
    $('foot-summary').textContent = `${fmtInt(d.requests_served)} requests · ${fmtCompact(d.prompt_tokens_total)} prompt · ${fmtCompact(d.tokens_written)} output`;
    const rtFoot = d.runtime ? ` · ${d.runtime}` : '';
    $('foot-cfg').textContent = `${fmtCompact(d.max_ctx)} ${d.kv_quant.toUpperCase()} · ${d.dflash.enabled ? 'DFlash2' : 'Standard'}${rtFoot}`;
  }

  // 60fps animation frame loop for silky-smooth numbers, timers, and Y-scale easing
  function tick(now) {
    const dt = Math.min(0.1, Math.max(0.001, (now - lastFrameTs) / 1000));
    lastFrameTs = now;

    if (animDec.step(dt) && animDec.hasValue) {
      $('dec-kpi').textContent = animDec.cur.toFixed(1);
    }
    if (animPre.step(dt) && animPre.hasValue) {
      $('pre-kpi').textContent = fmtInt(animPre.cur);
    }
    if (animTier0.step(dt) && animTier0.hasValue) {
      $('pct-tier0').textContent = `${animTier0.cur.toFixed(1)}%`;
    }
    if (animTier1.step(dt) && animTier1.hasValue) {
      $('pct-tier1').textContent = `${animTier1.cur.toFixed(1)}%`;
    }

    if (isCurrentlyLoading) {
      const elapsed = loadingClockBaseS + (now - loadingClockSyncMs) / 1000;
      const timerEl = $('act-timer');
      if (timerEl) timerEl.textContent = `${elapsed.toFixed(1)} s`;
    }

    if (hasActiveRequest) {
      const ab = $('active-slot-box');
      animActRate.step(dt);
      animActOut.step(dt);
      const elapsed = actClockBaseS + (now - actClockSyncMs) / 1000;
      const rateEl = $('act-rate');
      if (rateEl) {
        rateEl.textContent = animActRate.target > 0
          ? `${animActRate.cur.toFixed(1)} tok/s`
          : (ab.dataset.state || 'Running');
      }
      const tokEl = $('act-tokens');
      if (tokEl) {
        tokEl.textContent = `Output ${fmtInt(animActOut.cur)} / ${fmtCompact(Number(ab.dataset.maxTok))} · Prompt ${fmtInt(Number(ab.dataset.promptTok))} (${fmtInt(Number(ab.dataset.cachedTok))} cached)`;
      }
      const ctxEl = $('act-ctx');
      if (ctxEl) {
        ctxEl.textContent = `Ctx ${fmtCompact(Number(ab.dataset.ctxPos))} / ${fmtCompact(Number(ab.dataset.maxCtx))} (${ab.dataset.ctxPct}%) · ${elapsed.toFixed(1)} s`;
      }
    }

    const decScaleMoved = animDecMax.step(dt);
    if ((sparkDecDirty || decScaleMoved) && sparkDecState.series.length >= 2) {
      sparkDecDirty = false;
      drawSparkline('dec-chart', 'dec-max', 'grad-dec', sparkDecState.series, animDecMax.cur, '#FF7A3D', sparkDecState.live);
    }

    const preScaleMoved = animPreMax.step(dt);
    if ((sparkPreDirty || preScaleMoved) && sparkPreState.series.length >= 2) {
      sparkPreDirty = false;
      drawSparkline('pre-chart', 'pre-max', 'grad-pre', sparkPreState.series, animPreMax.cur, '#6E9CC9', sparkPreState.live);
    }

    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);

  // Adaptive non-overlapping polling (250ms active / 600ms idle)
  let pollTimer = null;
  let pollInFlight = false;

  function schedulePoll(delayMs) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, delayMs);
  }

  async function poll() {
    if (pollInFlight) return;
    pollInFlight = true;
    let nextMs = 600;
    try {
      const res = await fetch('/api/metrics', { cache: 'no-store' });
      if (res.ok) {
        const data = await res.json();
        render(data);
        const stPoll = data.state || '';
        const fast = modelBusy || stPoll.startsWith('Generating') || stPoll === 'Thinking' ||
          stPoll === 'Prefilling' || stPoll === 'Loading' || data.queue_depth > 0;
        nextMs = fast ? 250 : 600;
      }
    } catch (_) {
      nextMs = 1000;
    } finally {
      pollInFlight = false;
      schedulePoll(nextMs);
    }
  }

  poll();
})();
