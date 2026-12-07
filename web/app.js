(() => {
  const $ = (id) => document.getElementById(id);

  // Tab switching
  let activeTab = 'requests';
  let logFilter = 'all';
  let logLive = true;
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      activeTab = btn.dataset.tab;
      document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.toggle('active', p.id === 'pane-' + activeTab));
    });
  });
  $('ticker-btn').addEventListener('click', () => {
    document.querySelector('.tab[data-tab="logs"]').click();
  });
  $('log-all').addEventListener('click', () => {
    logFilter = 'all';
    $('log-all').classList.add('active');
    $('log-warn').classList.remove('active');
  });
  $('log-warn').addEventListener('click', () => {
    logFilter = 'warn';
    $('log-warn').classList.add('active');
    $('log-all').classList.remove('active');
  });
  $('log-live').addEventListener('click', () => {
    logLive = !logLive;
    $('log-live').classList.toggle('active', logLive);
  });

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

  function fmtInt(n) {
    return Math.round(n).toLocaleString('en-US');
  }
  function fmtCompact(n) {
    if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + 'k';
    return String(Math.round(n));
  }
  function fmtDur(s) {
    if (s < 1) return s.toFixed(2) + ' s';
    if (s < 60) return s.toFixed(1) + ' s';
    if (s < 3600) return (s / 60).toFixed(1) + ' min';
    return (s / 3600).toFixed(1) + ' h';
  }
  function niceCeil(val, floor) {
    const v = Math.max(val, floor);
    const mag = Math.pow(10, Math.floor(Math.log10(v)));
    for (const m of [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) {
      if (m * mag >= v * 1.1) return m * mag;
    }
    return 10 * mag;
  }

  function renderSparkline(svgId, maxId, series, stroke, fill, minCeil) {
    const svg = $(svgId);
    const W = svg.viewBox.baseVal.width || 420;
    const H = svg.viewBox.baseVal.height || 120;
    const padB = 6, padT = 8;
    const maxV = Math.max(...series, 0);
    const yMax = niceCeil(maxV, minCeil);
    $(maxId).textContent = fmtCompact(yMax);

    const n = series.length;
    if (n < 2) return;
    const pts = [];
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * W;
      const y = (H - padB) - (Math.min(series[i], yMax) / yMax) * (H - padT - padB);
      pts.push([x, y]);
    }
    const lineD = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
    const areaD = `${lineD} L${W},${H - padB} L0,${H - padB} Z`;
    svg.innerHTML =
      `<line x1="0" y1="${H - padB}" x2="${W}" y2="${H - padB}" stroke="#262E36" stroke-width="1"/>` +
      `<path d="${areaD}" fill="${fill}"/>` +
      `<path d="${lineD}" fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linejoin="round"/>`;
  }

  function renderStackedBars(recent) {
    const svg = $('bars-chart');
    const items = recent.slice(0, 14).reverse(); // oldest -> latest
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
          html += `<rect x="${x.toFixed(1)}" y="${(baseY - pH).toFixed(1)}" width="${barW.toFixed(1)}" height="${pH.toFixed(1)}" fill="#5E6A75"/>`;
        }
        if (gH > 0.5) {
          html += `<rect x="${x.toFixed(1)}" y="${(baseY - pH - gH).toFixed(1)}" width="${barW.toFixed(1)}" height="${gH.toFixed(1)}" fill="#FF7A3D"/>`;
        }
      });
    }
    svg.innerHTML = html;
  }

  function renderHexGrid(tiers, heat) {
    for (let i = 0; i < hexNodes.length && i < tiers.length; i++) {
      const t = tiers[i];
      const h = (heat[i] || 0) / 255; // 0..1
      const node = hexNodes[i];
      // Deterministic subtle variation so idle honeycomb has organic depth like Basalt
      const baseAlpha = 0.24 + ((i * 37) % 19) * 0.014;
      const alpha = Math.min(1.0, baseAlpha + h * 0.76);
      if (t === 0) {
        // RTX 4080 Hot VRAM (cool light gray -> bright white/warm highlight when hot)
        node.setAttribute('fill', h > 0.55 ? '#E9ECEE' : '#C2CAD0');
        node.setAttribute('fill-opacity', alpha.toFixed(2));
        node.setAttribute('stroke', h > 0.72 ? '#FF7A3D' : '#0E1114');
        node.setAttribute('stroke-width', h > 0.72 ? '1.1' : '0.8');
      } else if (t === 1) {
        // Radeon 8060S Cold APU (steel blue -> luminous cyan-blue when active)
        node.setAttribute('fill', h > 0.55 ? '#8EC0F0' : '#6E9CC9');
        node.setAttribute('fill-opacity', alpha.toFixed(2));
        node.setAttribute('stroke', h > 0.72 ? '#FF7A3D' : '#0E1114');
        node.setAttribute('stroke-width', h > 0.72 ? '1.1' : '0.8');
      } else {
        node.setAttribute('fill', '#5E6A75');
        node.setAttribute('fill-opacity', '0.35');
        node.setAttribute('stroke', '#0E1114');
        node.setAttribute('stroke-width', '0.8');
      }
    }
  }

  function renderHardware(d) {
    const hw = d.hardware;
    const gpus = hw.gpus || [];
    $('tab-hw-cnt').textContent = `${gpus.length} GPU${gpus.length === 1 ? '' : 's'}`;
    let html = '';
    gpus.forEach((g) => {
      const pct = g.vram_total_gib > 0 ? Math.min(100, (g.vram_used_gib / g.vram_total_gib) * 100) : 0;
      const isNv = g.vendor === 'NVIDIA';
      const barCls = isNv ? 'hot' : 'cold';
      html += `
        <div class="hw-block">
          <div class="hw-title-row">
            <span class="hw-name">GPU ${g.index} · ${g.name}</span>
            <span class="hw-tag">${g.temp_c.toFixed(0)} °C · ${g.link}</span>
          </div>
          <div class="hw-role ${isNv ? 'nvidia' : ''}">${g.role}</div>
          <div class="hw-bar"><div class="hw-bar-fill ${barCls}" style="width:${pct.toFixed(1)}%"></div></div>
          <div class="kv-list">
            <div class="kv-row"><span>Memory</span><span>${g.vram_used_gib.toFixed(1)} / ${g.vram_total_gib.toFixed(1)} GiB (${pct.toFixed(0)}%)</span></div>
            <div class="kv-row"><span>Power · Util</span><span>${g.power_w.toFixed(1)} W · ${g.util_pct.toFixed(0)}%</span></div>
            <div class="kv-row"><span>Experts held</span><span>${fmtInt(g.experts_held)}</span></div>
            <div class="kv-row"><span>Stack</span><span>${g.driver}</span></div>
          </div>
        </div>`;
    });
    const ramPct = hw.ram_total_gib > 0 ? Math.min(100, (hw.ram_used_gib / hw.ram_total_gib) * 100) : 0;
    html += `
      <div class="hw-block">
        <div class="hw-title-row">
          <span class="hw-name">${hw.cpu_model || 'Host System'}</span>
          <span class="hw-tag">CPU ${hw.cpu_pct.toFixed(0)}%</span>
        </div>
        <div class="hw-role">PLE Engram mmap · Prefix Cache · Host Bridge</div>
        <div class="hw-bar"><div class="hw-bar-fill" style="width:${ramPct.toFixed(1)}%"></div></div>
        <div class="kv-list">
          <div class="kv-row"><span>System RAM</span><span>${hw.ram_used_gib.toFixed(1)} / ${hw.ram_total_gib.toFixed(1)} GiB</span></div>
          <div class="kv-row"><span>Experts resident</span><span>${fmtInt(d.hybrid.hot_experts_total + d.hybrid.cold_experts_total)} of ${fmtInt(d.hybrid.total_experts)}</span></div>
          <div class="kv-row"><span>Context · KV</span><span>${fmtCompact(d.max_ctx)} · ${d.kv_quant}</span></div>
          <div class="kv-row"><span>Engine</span><span>${d.version} · ${d.mode}</span></div>
        </div>
      </div>`;
    $('hw-grid').innerHTML = html;
  }

  function renderDFlash(d) {
    const df = d.dflash;
    const h = d.hybrid;
    $('tab-df-badge').textContent = df.enabled ? `${df.avg_accept.toFixed(2)}/8` : 'OFF';
    $('tab-df-badge').classList.toggle('hot', df.enabled && d.active !== null);
    $('df-status').textContent = df.enabled ? 'ON (Lossless Rejection Sampling)' : 'OFF';
    $('df-mode').textContent = df.verify_mode;
    $('df-acc').textContent = df.total_rounds > 0 ? `${df.avg_accept.toFixed(2)} / 8` : '-';
    $('df-rounds').textContent = fmtInt(df.total_rounds);
    $('df-draft-ms').textContent = df.last_draft_ms > 0 ? `${df.last_draft_ms.toFixed(2)} ms` : '-';
    $('df-verify-ms').textContent = df.last_verify_ms > 0 ? `${df.last_verify_ms.toFixed(2)} ms` : '-';

    const mh = df.m_hist || [];
    const maxM = Math.max(...mh.slice(2, 9), 1);
    let mHtml = '';
    for (let m = 2; m <= 8; m++) {
      const c = mh[m] || 0;
      const pct = (c / maxM) * 100;
      mHtml += `
        <div class="m-row">
          <span class="m-label">M${m}</span>
          <div class="m-track"><div class="m-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="m-cnt">${fmtInt(c)}</span>
        </div>`;
    }
    $('m-hist-bars').innerHTML = mHtml;

    const epl = h.experts_per_layer || (h.hot_per_layer + h.cold_per_layer) || 0;
    $('hyb-hot-l').textContent = h.is_hybrid
      ? (epl > 0 ? `${h.hot_per_layer} / ${epl} (${(100 * h.hot_per_layer / epl).toFixed(1)}%)` : '-')
      : 'N/A (Single GPU)';
    $('hyb-cold-l').textContent = h.is_hybrid
      ? (epl > 0 ? `${h.cold_per_layer} / ${epl} (${(100 * h.cold_per_layer / epl).toFixed(1)}%)` : '-')
      : (epl > 0 ? `${epl} / ${epl}` : '-');
    $('hyb-hit').textContent = h.is_hybrid ? `${h.hot_hit_pct.toFixed(1)}%` : '100.0%';
    $('hyb-zc').textContent = h.is_hybrid ? `${h.zero_cold_pct.toFixed(1)}%` : '-';
    $('hyb-evtx').textContent = h.is_hybrid && h.ev_tx_ms > 0 ? `${h.ev_tx_ms.toFixed(2)} ms` : '-';
    $('hyb-hip').textContent = h.is_hybrid && h.hip_cold_ms > 0 ? `${h.hip_cold_ms.toFixed(2)} ms` : '-';
    $('hyb-enq').textContent = h.is_hybrid && h.cuda_enq_ms > 0 ? `${h.cuda_enq_ms.toFixed(2)} ms` : '-';
  }

  let lastModelsSig = '';
  let modelBusy = false;

  const modelSel = $('model-select');
  const unloadBtn = $('btn-unload');

  if (modelSel) {
    modelSel.addEventListener('change', async () => {
      const target = modelSel.value;
      if (!target) return;
      modelBusy = true;
      modelSel.disabled = true;
      if (unloadBtn) unloadBtn.disabled = true;
      try {
        await fetch('/api/models/load', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ model: target }),
        });
      } catch (_) {}
      modelBusy = false;
      poll();
    });
  }

  if (unloadBtn) {
    unloadBtn.addEventListener('click', async () => {
      modelBusy = true;
      unloadBtn.disabled = true;
      if (modelSel) modelSel.disabled = true;
      try {
        await fetch('/api/models/unload', { method: 'POST' });
      } catch (_) {}
      modelBusy = false;
      poll();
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
    modelSel.disabled = isBusy || models.length === 0;
    if (unloadBtn) {
      unloadBtn.hidden = !activeId && !loadingId;
      unloadBtn.disabled = isBusy || !activeId;
    }
  }

  function render(d) {
    // Header
    renderModelPicker(d);
    $('hdr-mode').textContent = d.mode;
    $('hdr-host').textContent = d.host;
    const stEl = $('hdr-state');
    stEl.textContent = d.state;
    const stCls =
      d.state === 'Idle' ? 'idle'
      : d.state === 'Loading' ? 'loading'
      : d.state === 'Unloaded' ? 'unloaded'
      : d.state === 'Prefilling' ? 'prefill'
      : 'active';
    stEl.className = 'state-label ' + stCls;

    // Hero DECODE
    const isGen = d.active !== null && (d.state === 'Generating' || d.state === 'Thinking');
    const decVal = isGen ? d.live_decode_tps : (d.last_request ? d.last_request.decode_tps : 0);
    const decKpi = $('dec-kpi');
    decKpi.textContent = decVal > 0 ? decVal.toFixed(1) : '-';
    decKpi.classList.toggle('live', isGen);
    $('dec-scope').textContent = isGen ? 'live' : 'last request';
    if (d.active) {
      const dfTxt = d.dflash.enabled ? ` · DFlash2 ${d.active.dflash_accept.toFixed(2)}/8` : '';
      $('dec-sub').textContent = `1 busy · ${d.active.output_tokens}/${d.active.max_tokens} tok${dfTxt}`;
    } else if (d.dflash.enabled) {
      $('dec-sub').textContent = `1 slot · idle · DFlash2 ${d.dflash.verify_mode}`;
    } else {
      $('dec-sub').textContent = '1 slot · idle';
    }
    renderSparkline('dec-chart', 'dec-max', d.decode_series || [], '#FF7A3D', 'rgba(255,122,61,0.14)', 200);

    // Hero PREFILL
    const isPre = d.state === 'Prefilling';
    const preKpi = $('pre-kpi');
    if (isPre && d.live_prefill_tps > 0) {
      preKpi.textContent = fmtInt(d.live_prefill_tps);
      preKpi.classList.add('live');
      $('pre-unit').style.display = 'inline';
    } else {
      preKpi.textContent = '-';
      preKpi.classList.remove('live');
      $('pre-unit').style.display = 'none';
    }
    if (d.last_request) {
      const r = d.last_request;
      const cp = r.prompt_tokens > 0 ? Math.round((100 * r.cached_tokens) / r.prompt_tokens) : 0;
      $('pre-sub').textContent = `last prompt ${fmtInt(r.prompt_tokens)} tok in ${r.prefill_s.toFixed(2)} s · ${cp}% cached`;
    }
    renderSparkline('pre-chart', 'pre-max', d.prefill_series || [], '#A7B0B8', 'rgba(167,176,184,0.09)', 1000);

    // Hero EXPERTS
    const h = d.hybrid;
    if (h.is_hybrid) {
      $('lbl-tier0').textContent = 'RTX 4080 Hot';
      $('lbl-tier1').textContent = '8060S Cold';
      $('pct-tier0').textContent = `${h.hot_hit_pct.toFixed(1)}%`;
      $('pct-tier1').textContent = `${h.cold_hit_pct.toFixed(1)}%`;
      $('exp-profile-tag').textContent = h.profiled ? 'profiled hotness' : 'contiguous split';
      const eplHero = h.experts_per_layer || (h.hot_per_layer + h.cold_per_layer) || 0;
      $('hex-count').textContent = eplHero > 0
        ? `640 of ${fmtInt(h.total_experts)} shown · ${h.hot_per_layer}/${eplHero} hot`
        : 'No model loaded';
    } else {
      $('lbl-tier0').textContent = 'VRAM';
      $('lbl-tier1').textContent = 'Peer card';
      $('pct-tier0').textContent = '100.0%';
      $('pct-tier1').textContent = '0.0%';
      $('exp-profile-tag').textContent = 'single-gpu mode';
      $('hex-count').textContent = `640 of ${fmtInt(h.total_experts)} shown`;
    }
    renderHexGrid(d.hex_tiers || [], d.hex_heat || []);

    // Tab badges
    $('tab-req-cnt').textContent = fmtInt(d.requests_served);
    const lb = $('tab-log-badge');
    if (d.warn_count > 0) {
      lb.textContent = `${d.warn_count} warn`;
      lb.className = 'tab-badge warn';
    } else {
      lb.textContent = '';
      lb.className = 'tab-badge';
    }

    // Queue + Active request
    if (d.queue_depth > 0) {
      $('queue-line').textContent = `${d.queue_depth} request${d.queue_depth > 1 ? 's' : ''} waiting in queue`;
    } else {
      $('queue-line').textContent = 'Queue empty · no request is waiting';
    }
    const ab = $('active-slot-box');
    if (d.active) {
      const a = d.active;
      const ctxPct = d.max_ctx > 0 ? Math.min(100, (100 * a.ctx_pos) / d.max_ctx) : 0;
      const outPct = a.max_tokens > 0 ? Math.min(100, (100 * a.output_tokens) / a.max_tokens) : 0;
      ab.style.display = 'flex';
      ab.innerHTML = `
        <div class="active-top">
          <span>${a.id} · ${a.endpoint} · T=${a.temp.toFixed(2)}</span>
          <span class="active-accent">${a.decode_tps > 0 ? a.decode_tps.toFixed(1) + ' tok/s' : d.state}</span>
        </div>
        <div class="active-top" style="color:#7E8993;font-size:11.5px">
          <span>Output ${fmtInt(a.output_tokens)} / ${fmtCompact(a.max_tokens)} · Prompt ${fmtInt(a.prompt_tokens)} (${fmtInt(a.cached_tokens)} cached)</span>
          <span>Ctx ${fmtCompact(a.ctx_pos)} / ${fmtCompact(d.max_ctx)} (${ctxPct.toFixed(0)}%) · ${a.elapsed_s.toFixed(1)} s</span>
        </div>
        <div class="progress-track"><div class="progress-fill" style="width:${outPct.toFixed(1)}%"></div></div>`;
    } else {
      ab.style.display = 'none';
    }

    // Recent Requests Table
    const recent = d.recent_requests || [];
    const tbody = $('req-tbody');
    if (recent.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="empty-cell">No completed requests yet</td></tr>';
    } else {
      tbody.innerHTML = recent.slice(0, 8).map((r) => {
        const fCls = r.finish_reason === 'length' ? 'fin-length' : r.finish_reason === 'tool_calls' ? 'fin-tool' : 'fin-stop';
        return `<tr>
          <td style="color:#7E8993">${r.time_hms}</td>
          <td>${r.id} <span class="${fCls}">· ${r.finish_reason}</span></td>
          <td style="color:#A7B0B8">${r.endpoint}</td>
          <td class="num">${fmtInt(r.output_tokens)}</td>
          <td class="num">${r.decode_tps.toFixed(1)}</td>
          <td class="num" style="color:#A7B0B8">${r.duration_s.toFixed(1)} s</td>
        </tr>`;
      }).join('');
    }
    renderStackedBars(recent);

    // Last Request / Best / Prefix Cache / Totals
    if (d.last_request) {
      const r = d.last_request;
      const cp = r.prompt_tokens > 0 ? Math.round((100 * r.cached_tokens) / r.prompt_tokens) : 0;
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

    renderDFlash(d);
    renderHardware(d);

    // Logs
    if (logLive) {
      const logs = (d.logs || []).filter((l) => logFilter === 'all' || l.level === 'warn').slice().reverse();
      $('log-list').innerHTML = logs.map((l) =>
        `<div class="log-line"><span class="log-ts">${l.ts}</span><span class="log-src ${l.level}">${l.source}</span><span class="log-msg">${l.msg.replace(/</g, '&lt;')}</span></div>`
      ).join('');
    }

    // Footer
    $('ticker-text').textContent = d.ticker_line || 'ready';
    $('foot-summary').textContent = `${fmtInt(d.requests_served)} requests · ${fmtCompact(d.prompt_tokens_total)} prompt · ${fmtCompact(d.tokens_written)} output`;
    $('foot-cfg').textContent = `${fmtCompact(d.max_ctx)} ${d.kv_quant.toUpperCase()} · ${d.dflash.enabled ? 'DFlash2' : 'Standard'}`;
  }

  async function poll() {
    try {
      const res = await fetch('/api/metrics', { cache: 'no-store' });
      if (res.ok) {
        const data = await res.json();
        render(data);
      }
    } catch (_) {}
  }
  poll();
  setInterval(poll, 500);
})();
