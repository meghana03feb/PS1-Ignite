/* CityPulse AI — Live Command Center Frontend (Zero Hardcoded Mock Data) */
(() => {
  'use strict';

  const state = {
    meta: null,
    clusters: [],
    selectedClusterId: null,
    activeOfficer: 'Officer A',
    intakeMap: null,
    intakeMarker: null,
    commandMap: null,
    commandLayers: null,
    charts: {},
    ws: null,
    wsConnected: false,
    pollTimer: null,
    dynamicCutoffs: { p80_high: 3, p50_med: 2 },
  };

  // ---------- Utilities ----------
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  function toast(msg, type = 'info') {
    const box = $('toastContainer');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = msg;
    box.appendChild(el);
    setTimeout(() => { el.remove(); }, 4200);
  }

  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      ...options,
    });
    const text = await res.text();
    let data = {};
    try { data = text ? JSON.parse(text) : {}; } catch { data = { detail: text }; }
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    return data;
  }

  function tierClass(tier = '') {
    if (tier.startsWith('P0')) return 'p0';
    if (tier.startsWith('P1')) return 'p1';
    return 'p2';
  }

  function tierColor(tier = '') {
    if (tier.startsWith('P0')) return '#dc2626';
    if (tier.startsWith('P1')) return '#d97706';
    return '#2563eb';
  }

  function fmtTime(iso = '') {
    if (!iso) return '—';
    try {
      const d = new Date(iso);
      return d.toLocaleString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
    } catch { return iso; }
  }

  // ---------- Navigation Tabs ----------
  function initTabs() {
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        const target = btn.dataset.tab;
        document.querySelectorAll('.nav-tab').forEach((b) => b.classList.toggle('active', b === btn));
        document.querySelectorAll('.tab-panel').forEach((p) => p.classList.toggle('active', p.id === `tab-${target}`));

        if (target === 'intake' && state.intakeMap) setTimeout(() => state.intakeMap.invalidateSize(), 120);
        if (target === 'map') {
          initCommandMap();
          setTimeout(() => { if (state.commandMap) state.commandMap.invalidateSize(); renderCommandMap(); }, 120);
          renderCategoryChart();
        }
        if (target === 'mllab') loadMlLab();
        if (target === 'scorecard') loadScorecard();
      });
    });
  }

  // ---------- WebSocket Live Sync + 2s Polling Fallback ----------
  function connectWebSocket() {
    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
    const url = `${proto}://${window.location.host}/ws/live`;
    try {
      const ws = new WebSocket(url);
      state.ws = ws;
      ws.onopen = () => {
        state.wsConnected = true;
        $('syncDot').className = 'sync-dot online';
        $('syncText').textContent = 'Live WS Sync';
        if (state.pollTimer) { clearInterval(state.pollTimer); state.pollTimer = null; }
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.event && msg.event !== 'connected') {
            refreshCoreState(false);
          }
        } catch {}
      };
      ws.onclose = () => {
        state.wsConnected = false;
        $('syncDot').className = 'sync-dot polling';
        $('syncText').textContent = '2s Poll Fallback';
        startPollingFallback();
        setTimeout(connectWebSocket, 5000);
      };
      ws.onerror = () => { try { ws.close(); } catch {} };
    } catch {
      startPollingFallback();
    }
  }

  function startPollingFallback() {
    if (state.pollTimer) return;
    state.pollTimer = setInterval(() => {
      if (!state.wsConnected) refreshCoreState(false);
    }, 2000);
  }

  // ---------- Data Loading ----------
  async function refreshCoreState(showToast = false) {
    try {
      const [meta, clResp] = await Promise.all([
        api('/api/meta'),
        api('/api/clusters?include_records=true'),
      ]);
      state.meta = meta;
      state.clusters = clResp.clusters || [];
      state.dynamicCutoffs = clResp.dynamic_cutoffs || { p80_high: 3, p50_med: 2 };

      if (!state.selectedClusterId && state.clusters.length) {
        state.selectedClusterId = state.clusters[0].cluster_id;
      } else if (state.selectedClusterId && !state.clusters.some((c) => c.cluster_id === state.selectedClusterId)) {
        state.selectedClusterId = state.clusters[0]?.cluster_id || null;
      }

      renderHeaderAndKpis();
      populateLandmarks();
      renderOfficerQueue();
      renderIncidentFrame();
      renderCausalExplorer();
      if (document.getElementById('tab-map').classList.contains('active')) {
        renderCommandMap();
        renderCategoryChart();
      }
      if (showToast) toast('Synced live state from CityPulse API');
    } catch (err) {
      toast(`Sync error: ${err.message}`, 'error');
    }
  }

  function renderHeaderAndKpis() {
    const m = state.meta;
    if (!m) return;
    $('modelBadge').textContent = `Model ${m.active_model_version} (F1 ${Number(m.active_model_f1).toFixed(2)})`;
    $('dataModeBadge').textContent = `${m.counts.sample_complaints} Sample • ${m.counts.live_complaints} Live`;

    const p0 = state.clusters.filter((c) => c.tier.startsWith('P0')).length;
    const p1 = state.clusters.filter((c) => c.tier.startsWith('P1')).length;
    const p2 = state.clusters.filter((c) => c.tier.startsWith('P2')).length;
    const causalLinks = state.clusters.filter((c) => c.parent_cluster_id).length;

    $('kpiClusters').textContent = state.clusters.length;
    $('kpiCutoffs').textContent = `P80=${state.dynamicCutoffs.p80_high} • P50=${state.dynamicCutoffs.p50_med} calls`;
    $('kpiP0').textContent = p0;
    $('kpiP1').textContent = p1;
    $('kpiP2').textContent = p2;
    $('kpiCausal').textContent = causalLinks;
    $('kpiBackend').textContent = m.embed_backend_active;
    $('kpiThreshold').textContent = `Thr ${Number(m.threshold).toFixed(2)} • Rad ${Math.round(m.radius_m)}m`;

    // Sync sliders to current server config
    $('thrSlider').value = m.threshold;
    $('thrVal').textContent = Number(m.threshold).toFixed(2);
    $('radSlider').value = m.radius_m;
    $('radVal').textContent = `${Math.round(m.radius_m)} m`;
    $('winSlider').value = m.acute_window_hours;
    $('winVal').textContent = `${Number(m.acute_window_hours).toFixed(1)} hrs`;
  }

  function populateLandmarks() {
    const sel = $('intakeLandmark');
    if (sel.options.length > 1 || !state.meta) return;
    state.meta.landmarks.forEach((lm) => {
      const opt = document.createElement('option');
      opt.value = lm.key;
      opt.textContent = `${lm.name} (${lm.lat.toFixed(4)}, ${lm.lon.toFixed(4)})`;
      opt.dataset.lat = lm.lat;
      opt.dataset.lon = lm.lon;
      sel.appendChild(opt);
    });
  }

  // ---------- TAB 1: Citizen Intake ----------
  function initIntake() {
    // Mini map
    if (window.L) {
      const map = L.map('intakeMap').setView([17.7342, 83.3186], 13);
      L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OSM',
        maxZoom: 18,
      }).addTo(map);
      state.intakeMap = map;
      map.on('click', (e) => {
        const { lat, lng } = e.latlng;
        $('intakeLat').value = lat.toFixed(6);
        $('intakeLon').value = lng.toFixed(6);
        $('intakeLandmark').value = '';
        setIntakeMarker(lat, lng);
      });
    } else {
      $('intakeMap').innerHTML = `<div class="empty-state" style="padding:18px;border:none;">Select a landmark above or enter Latitude/Longitude (offline mode).</div>`;
    }

    $('intakeLandmark').addEventListener('change', (e) => {
      const opt = e.target.selectedOptions[0];
      if (opt && opt.dataset.lat) {
        const la = Number(opt.dataset.lat), lo = Number(opt.dataset.lon);
        $('intakeLat').value = la.toFixed(6);
        $('intakeLon').value = lo.toFixed(6);
        setIntakeMarker(la, lo);
      }
    });

    // Presets
    const presets = {
      pipe: {
        text: 'Flooded curb and bursting water pipe nr Main Bakery corner',
        lm: 'main bakery',
      },
      wire: {
        text: 'Sparking live electric cable dangling outside St Marys School gate',
        lm: 'st marys school',
      },
      negation: {
        text: 'No fire or gas leak here, just a loose plastic cover near Siripuram Circle',
        lm: 'siripuram circle',
      },
      multi: {
        text: 'Garbage overflow at Central Bus Station and sparking wire dangling near gate',
        lm: 'central bus station',
      },
      pii: {
        text: 'Trash overflowing behind MVP Market Circle, call me at +91 98480 99887 or email test@example.com',
        lm: 'mvp market circle',
      },
    };
    document.querySelectorAll('[data-preset]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const p = presets[btn.dataset.preset];
        if (!p) return;
        $('intakeText').value = p.text;
        $('intakeLandmark').value = p.lm;
        $('intakeLandmark').dispatchEvent(new Event('change'));
      });
    });

    // Web Speech API voice input with clean fallback
    const voiceBtn = $('voiceBtn');
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      voiceBtn.addEventListener('click', () => toast('Web Speech API unavailable in this browser — please type directly.', 'warn'));
    } else {
      const rec = new SpeechRec();
      rec.lang = 'en-IN';
      rec.interimResults = false;
      voiceBtn.addEventListener('click', () => {
        try {
          $('voiceHint').textContent = 'Listening... speak your civic complaint now.';
          rec.start();
        } catch { toast('Voice recognition already active.', 'warn'); }
      });
      rec.onresult = (evt) => {
        const t = evt.results[0][0].transcript;
        $('intakeText').value = t;
        $('voiceHint').textContent = `Transcribed: "${t}"`;
      };
      rec.onerror = () => { $('voiceHint').textContent = 'Voice unavailable — use text input.'; };
    }

    $('clearIntakeBtn').addEventListener('click', () => {
      $('intakeText').value = '';
      $('intakeLat').value = '';
      $('intakeLon').value = '';
      $('intakeLandmark').value = '';
    });

    $('intakeForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const btn = $('submitIntakeBtn');
      btn.disabled = true;
      btn.textContent = 'Analyzing...';
      try {
        const payload = {
          text: $('intakeText').value.trim(),
          caller_id: $('intakeCaller').value.trim() || 'CALL-LIVE',
          officer_id: 'Citizen Portal',
        };
        if ($('intakeLandmark').value) payload.landmark = $('intakeLandmark').value;
        if ($('intakeLat').value) payload.lat = Number($('intakeLat').value);
        if ($('intakeLon').value) payload.lon = Number($('intakeLon').value);

        const res = await api('/api/complaints', { method: 'POST', body: JSON.stringify(payload) });
        renderIntakeResult(res);
        state.selectedClusterId = res.cluster_id;
        await refreshCoreState(false);
        toast(res.is_new_cluster ? `Created new incident ${res.cluster_id}` : `Merged into live frame ${res.cluster_id}`);
      } catch (err) {
        toast(`Submit failed: ${err.message}`, 'error');
      } finally {
        btn.disabled = false;
        btn.textContent = 'Submit & Run Reverse Triage';
      }
    });

    // Ticket Lookup
    $('ticketLookupForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const id = $('ticketLookupId').value.trim();
      if (!id) return;
      try {
        const t = await api(`/api/tickets/${encodeURIComponent(id)}`);
        $('ticketLookupResult').innerHTML = `
          <div class="proof-box ${tierClass(t.tier)}">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <strong>${esc(t.record_id)} → ${esc(t.cluster_id)}</strong>
              <span class="badge badge-${tierClass(t.tier)}">${esc(t.tier)}</span>
            </div>
            <div style="margin:6px 0;font-size:13px;">${esc(t.display_text)}</div>
            <div style="font-size:12px;color:#475569;">
              Status: <strong>${esc(t.status)}</strong> • Cluster Calls: <strong>${t.call_count}</strong> • SLA: ${esc(t.sla_label)}
            </div>
            <div style="font-size:11.5px;color:#0f766e;margin-top:5px;">Proof: ${esc(t.flip_reason)}</div>
          </div>`;
      } catch (err) {
        $('ticketLookupResult').innerHTML = `<div class="empty-state" style="padding:12px;">${esc(err.message)}</div>`;
      }
    });
  }

  function setIntakeMarker(lat, lon) {
    if (!state.intakeMap || !window.L) return;
    if (state.intakeMarker) state.intakeMap.removeLayer(state.intakeMarker);
    state.intakeMarker = L.circleMarker([lat, lon], { radius: 8, color: '#0d9488', fillOpacity: 0.9 }).addTo(state.intakeMap);
    state.intakeMap.setView([lat, lon], 14);
  }

  function renderIntakeResult(res) {
    const tc = tierClass(res.tier);
    $('intakeResultBadge').className = `badge badge-${tc}`;
    $('intakeResultBadge').textContent = res.is_new_cluster ? 'New Incident Created' : 'Merged Into Live Frame';

    const flags = [];
    if (res.rate_limited) flags.push(`<span class="badge badge-p1">Rate-Limit Flag (10-min duplicate)</span>`);
    if (res.needs_clarification) flags.push(`<span class="badge badge-p1">Needs Clarification (Vague)</span>`);
    if (res.location_unverified) flags.push(`<span class="badge badge-p1">Location Unverified</span>`);
    if (res.resolved_landmark) flags.push(`<span class="badge badge-teal">Landmark Resolved: ${esc(res.resolved_landmark)}</span>`);
    if (res.sub_issues && res.sub_issues.length) flags.push(`<span class="badge badge-neutral">Split into ${res.sub_issues.length} sub-issues</span>`);

    $('intakeResultBody').className = '';
    $('intakeResultBody').innerHTML = `
      <div class="proof-box ${tc}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div>
            <div style="font-size:12px;color:#64748b;font-weight:700;">${esc(res.record_id)} → CLUSTER ${esc(res.cluster_id)}</div>
            <div style="font-size:16px;font-weight:800;color:#0f172a;">${esc(res.cluster_title)}</div>
          </div>
          <span class="badge badge-${tc}">${esc(res.tier)}</span>
        </div>
        <div style="margin:6px 0;font-size:12.5px;color:#334155;">
          <strong>${esc(res.track)}</strong> • ${esc(res.sla_label)}
        </div>
        <div style="font-size:12px;color:#475569;background:#fff;padding:7px 9px;border-radius:6px;border:1px solid #e2e8f0;">
          <strong>PII-Protected View:</strong> ${esc(res.display_text)}
        </div>
        <div class="proof-grid">
          <div class="metric-mini"><div class="lbl">Cluster Calls</div><div class="val">${res.call_count}</div></div>
          <div class="metric-mini"><div class="lbl">Similarity / BM25</div><div class="val">${res.sim_score} / ${res.bm25_score}</div></div>
          <div class="metric-mini"><div class="lbl">Distance</div><div class="val">${res.dist_m} m</div></div>
        </div>
        <div style="font-size:12px;color:#0f766e;font-weight:600;">
          Counterfactual Boundary Proof: ${esc(res.flip_reason)}
        </div>
        ${flags.length ? `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">${flags.join('')}</div>` : ''}
      </div>`;
  }

  // ---------- TAB 2: Officer Desk & Shared Live Incident Frame ----------
  function initOfficerDesk() {
    document.querySelectorAll('[data-officer]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.activeOfficer = btn.dataset.officer;
        document.querySelectorAll('[data-officer]').forEach((b) => b.classList.toggle('active', b === btn));
        toast(`Switched to ${state.activeOfficer}`);
      });
    });

    ['officerTrackFilter', 'officerStatusFilter', 'officerSearch'].forEach((id) => {
      $(id).addEventListener('input', renderOfficerQueue);
      $(id).addEventListener('change', renderOfficerQueue);
    });

    $('simulateDualCallBtn').addEventListener('click', async () => {
      const btn = $('simulateDualCallBtn');
      btn.disabled = true;
      try {
        const ts = new Date().toISOString().replace(/\.\d{3}Z$/, 'Z');
        const p1 = api('/api/complaints', {
          method: 'POST',
          body: JSON.stringify({
            text: 'Water main pipe burst flooding road outside Main Bakery',
            landmark: 'main bakery',
            officer_id: 'Officer A',
            caller_id: 'CALL-SIM-A',
            timestamp: ts,
          }),
        });
        const p2 = api('/api/complaints', {
          method: 'POST',
          body: JSON.stringify({
            text: 'Sinking road curb with heavy water leak near Main Bakery',
            landmark: 'main bakery',
            officer_id: 'Officer B',
            caller_id: 'CALL-SIM-B',
            timestamp: ts,
          }),
        });
        const [r1, r2] = await Promise.all([p1, p2]);
        state.selectedClusterId = r1.cluster_id;
        await refreshCoreState(false);
        const same = r1.cluster_id === r2.cluster_id;
        toast(
          same
            ? `Synced! Both Officer A & Officer B merged into 1 frame: ${r1.cluster_id}`
            : `Created ${r1.cluster_id} & ${r2.cluster_id} (check threshold)`,
          same ? 'info' : 'warn'
        );
      } catch (err) {
        toast(`Simulation error: ${err.message}`, 'error');
      } finally {
        btn.disabled = false;
      }
    });
  }

  function filteredClusters() {
    const trk = $('officerTrackFilter').value.toLowerCase();
    const st = $('officerStatusFilter').value.toLowerCase();
    const q = $('officerSearch').value.trim().toLowerCase();
    return state.clusters.filter((c) => {
      if (trk && !c.tier.toLowerCase().includes(trk)) return false;
      if (st && c.status.toLowerCase() !== st) return false;
      if (q && !(c.cluster_id.toLowerCase().includes(q) || c.title.toLowerCase().includes(q) || c.category.toLowerCase().includes(q))) return false;
      return true;
    });
  }

  function renderOfficerQueue() {
    const list = filteredClusters();
    $('queueCount').textContent = list.length;
    const container = $('clusterQueueList');
    if (!list.length) {
      container.innerHTML = `<div class="empty-state">No clusters match the current filters.</div>`;
      return;
    }

    container.innerHTML = list.map((c) => {
      const tc = tierClass(c.tier);
      const sel = c.cluster_id === state.selectedClusterId ? 'selected' : '';
      const officersBadge = c.officers_involved.length > 1
        ? `<span class="badge badge-teal">${c.officers_involved.length} Officers Synced</span>`
        : '';
      const liveBadge = !c.is_sample ? `<span class="badge badge-green">LIVE</span>` : '';
      return `
        <div class="queue-item ${tc} ${sel}" data-cid="${esc(c.cluster_id)}">
          <div class="qi-top">
            <span class="qi-id">${esc(c.cluster_id)} • ${esc(c.category)}</span>
            <span class="badge badge-${tc}">${esc(c.tier.split(' - ')[0])}</span>
          </div>
          <div class="qi-title">${esc(c.title)}</div>
          <div class="qi-meta">
            <strong>${c.call_count} calls</strong>
            <span>Sev ${c.severity_score.toFixed(2)}</span>
            <span>${esc(c.status)}</span>
            ${officersBadge}
            ${liveBadge}
          </div>
        </div>`;
    }).join('');

    container.querySelectorAll('.queue-item').forEach((el) => {
      el.addEventListener('click', () => {
        state.selectedClusterId = el.dataset.cid;
        renderOfficerQueue();
        renderIncidentFrame();
      });
    });
  }

  function renderIncidentFrame() {
    const container = $('incidentFrameBody');
    const c = state.clusters.find((x) => x.cluster_id === state.selectedClusterId);
    if (!c) {
      container.className = 'empty-state';
      container.innerHTML = 'Select an incident cluster from the queue.';
      return;
    }
    const tc = tierClass(c.tier);
    const pb = c.priority_breakdown || {};
    const otherClusters = state.clusters.filter((x) => x.cluster_id !== c.cluster_id).slice(0, 60);

    const causalHtml = [];
    if (c.parent_cluster_id) {
      causalHtml.push(`<button class="chip" data-jump="${esc(c.parent_cluster_id)}">↑ Root Cause: ${esc(c.parent_cluster_id)}</button>`);
    }
    if (c.linked_symptom_ids && c.linked_symptom_ids.length) {
      c.linked_symptom_ids.forEach((sid) => {
        causalHtml.push(`<button class="chip" data-jump="${esc(sid)}">↓ Symptom: ${esc(sid)}</button>`);
      });
    }

    container.className = '';
    container.innerHTML = `
      <div class="frame-header">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
            <span class="badge badge-${tc}">${esc(c.tier)}</span>
            <span class="badge badge-neutral">${esc(c.track)}</span>
            <span class="badge badge-teal">${esc(c.status)}</span>
            <span class="badge badge-neutral">${c.is_sample ? 'Sample' : 'Live'}</span>
          </div>
          <div class="frame-title">${esc(c.cluster_id)}: ${esc(c.title)}</div>
          <div class="card-sub">
            Officers: <strong>${esc(c.officers_involved.join(', '))}</strong> •
            Spread: <strong>${c.spatial_spread_m}m</strong> •
            Burst: <strong>${c.burst_rate_per_hour}/hr</strong> •
            Confidence Margin: <strong>${c.confidence_margin}</strong>
          </div>
          ${causalHtml.length ? `<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;">${causalHtml.join('')}</div>` : ''}
        </div>
        <div style="text-align:right;">
          <div style="font-size:11px;color:#64748b;font-weight:700;text-transform:uppercase;">Priority Score</div>
          <div style="font-size:28px;font-weight:800;color:${tierColor(c.tier)};">${c.priority_score.toFixed(2)}</div>
          <div style="font-size:11px;color:#64748b;">${c.call_count} preserved logs</div>
        </div>
      </div>

      <!-- DUAL-TRACK PRIORITY BREAKDOWN -->
      <div class="proof-box ${tc}">
        <div style="font-size:12px;font-weight:750;color:#0f172a;margin-bottom:4px;">Dual-Track Triage Breakdown</div>
        <div style="font-size:12px;color:#334155;">${esc(pb.reason || '')}</div>
        <div class="breakdown-bars">
          <div class="bar-row"><span>Eff. Severity</span><div class="bar-track"><div class="bar-fill sev" style="width:${Math.round((pb.eff_severity || 0) * 100)}%"></div></div><strong>${(pb.eff_severity || 0).toFixed(2)}</strong></div>
          <div class="bar-row"><span>Volume (freq)</span><div class="bar-track"><div class="bar-fill" style="width:${Math.round((pb.freq_norm || 0) * 100)}%"></div></div><strong>${(pb.freq_norm || 0).toFixed(2)}</strong></div>
          <div class="bar-row"><span>Geo Density</span><div class="bar-track"><div class="bar-fill geo" style="width:${Math.round((pb.geo_density || 0) * 100)}%"></div></div><strong>${(pb.geo_density || 0).toFixed(2)}</strong></div>
          <div class="bar-row"><span>Zone Risk</span><div class="bar-track"><div class="bar-fill risk" style="width:${Math.min(100, Math.round(((pb.location_risk || 0) / 0.15) * 100))}%"></div></div><strong>+${(pb.location_risk || 0).toFixed(2)}</strong></div>
          <div class="bar-row"><span>Age Boost</span><div class="bar-track"><div class="bar-fill risk" style="width:${Math.min(100, Math.round(((pb.age_boost || 0) / 0.30) * 100))}%"></div></div><strong>+${(pb.age_boost || 0).toFixed(2)}</strong></div>
        </div>
      </div>

      <!-- DISPATCHER & OFFICER CONTROLS -->
      <div class="frame-controls">
        <div class="ctrl-block">
          <label>Lifecycle Status</label>
          <div class="ctrl-row">
            <select id="frameStatusSel">
              ${['Open', 'Crew Assigned', 'Resolved', 'Reopened'].map((s) => `<option value="${s}" ${s === c.status ? 'selected' : ''}>${s}</option>`).join('')}
            </select>
            <button type="button" class="btn btn-secondary btn-sm" id="frameStatusBtn">Update</button>
          </div>
        </div>

        <div class="ctrl-block">
          <label>Merge This Cluster Into</label>
          <div class="ctrl-row">
            <select id="frameMergeTarget">
              ${otherClusters.map((o) => `<option value="${esc(o.cluster_id)}">${esc(o.cluster_id)} — ${esc(o.title.slice(0, 32))}</option>`).join('')}
            </select>
            <button type="button" class="btn btn-teal btn-sm" id="frameMergeBtn">Merge</button>
          </div>
        </div>

        <div class="ctrl-block" style="grid-column: 1 / -1;">
          <label>Supervisor Manual Priority Override (written reason required)</label>
          <div class="ctrl-row">
            <select id="overrideTierSel" style="max-width:210px;">
              <option value="P0 - Emergency Override">P0 - Emergency Override</option>
              <option value="P0 - Major Crisis">P0 - Major Crisis</option>
              <option value="P1 - Chronic Hotspot">P1 - Chronic Hotspot</option>
              <option value="P2 - Standard SLA">P2 - Standard SLA</option>
            </select>
            <input type="text" id="overrideReasonInput" placeholder="Written audit justification (min 5 chars)..." />
            <button type="button" class="btn btn-danger btn-sm" id="overrideBtn">Override</button>
          </div>
        </div>
      </div>

      <!-- PRESERVED SUPPORTING CALL LOGS & COUNTERFACTUAL PROOF -->
      <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">
        <h3 style="font-size:14px;font-weight:750;">Preserved Raw &amp; Masked Call Logs (${c.supporting_records.length})</h3>
        <span style="font-size:11.5px;color:#64748b;">Unmerge splits distinct incidents &amp; logs negative training pair</span>
      </div>
      <div class="records-list">
        ${c.supporting_records.map((r) => `
          <div class="rec-card">
            <div class="rec-head">
              <div>
                <strong>${esc(r.record_id)}</strong>
                <span class="badge badge-neutral">${esc(r.officer_id)}</span>
                <span style="font-size:11px;color:#64748b;">${fmtTime(r.created_at)}</span>
                ${r.needs_clarification ? `<span class="badge badge-p1">Vague</span>` : ''}
                ${r.location_unverified ? `<span class="badge badge-p1">No GPS</span>` : ''}
              </div>
              ${c.supporting_records.length > 1 ? `<button type="button" class="btn btn-outline btn-sm" data-unmerge="${esc(r.record_id)}">Unmerge</button>` : ''}
            </div>
            <div class="rec-text">${esc(r.display_text)}</div>
            ${r.raw_text !== r.display_text ? `<div class="rec-raw">PII masked from original raw log</div>` : ''}
            <div class="rec-proof">
              <span>sim=<strong>${r.sim_score}</strong> • bm25=<strong>${r.bm25_score}</strong> • dist=<strong>${r.dist_m}m</strong> • thr_margin=<strong>${r.threshold_margin >= 0 ? '+' : ''}${r.threshold_margin}</strong></span>
              <span style="color:#0f766e;">${esc(r.flip_reason)}</span>
            </div>
          </div>
        `).join('')}
      </div>
    `;

    // Jump links for causal chain
    container.querySelectorAll('[data-jump]').forEach((b) => {
      b.addEventListener('click', () => {
        state.selectedClusterId = b.dataset.jump;
        renderOfficerQueue();
        renderIncidentFrame();
      });
    });

    // Status update
    $('frameStatusBtn').addEventListener('click', async () => {
      try {
        await api(`/api/clusters/${c.cluster_id}/status`, {
          method: 'PATCH',
          body: JSON.stringify({ status: $('frameStatusSel').value, actor_id: state.activeOfficer }),
        });
        toast(`Updated ${c.cluster_id} status → ${$('frameStatusSel').value}`);
        await refreshCoreState(false);
      } catch (err) { toast(err.message, 'error'); }
    });

    // Merge clusters
    $('frameMergeBtn').addEventListener('click', async () => {
      const target = $('frameMergeTarget').value;
      if (!target) return;
      try {
        await api('/api/clusters/merge', {
          method: 'POST',
          body: JSON.stringify({
            source_cluster_id: c.cluster_id,
            target_cluster_id: target,
            actor_id: state.activeOfficer,
            reason: 'Officer confirmed duplicate physical incident',
          }),
        });
        state.selectedClusterId = target;
        toast(`Merged ${c.cluster_id} into ${target} (+1 positive training pair)`);
        await refreshCoreState(false);
      } catch (err) { toast(err.message, 'error'); }
    });

    // Override priority
    $('overrideBtn').addEventListener('click', async () => {
      const reason = $('overrideReasonInput').value.trim();
      if (reason.length < 5) { toast('Written justification (min 5 characters) required.', 'warn'); return; }
      try {
        await api(`/api/clusters/${c.cluster_id}/override`, {
          method: 'PATCH',
          body: JSON.stringify({ tier: $('overrideTierSel').value, actor_id: state.activeOfficer, reason }),
        });
        toast(`Priority overridden for ${c.cluster_id}`);
        await refreshCoreState(false);
      } catch (err) { toast(err.message, 'error'); }
    });

    // Unmerge record
    container.querySelectorAll('[data-unmerge]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const rid = btn.dataset.unmerge;
        try {
          const res = await api('/api/records/unmerge', {
            method: 'POST',
            body: JSON.stringify({ record_id: rid, actor_id: state.activeOfficer, reason: 'Split via Officer Desk review' }),
          });
          toast(`Unmerged ${rid} → new cluster ${res.new_cluster_id} (+1 negative pair)`);
          await refreshCoreState(false);
        } catch (err) { toast(err.message, 'error'); }
      });
    });
  }

  // ---------- TAB 3: Command Map & Root Cause ----------
  function initMapControls() {
    $('thrSlider').addEventListener('input', (e) => { $('thrVal').textContent = Number(e.target.value).toFixed(2); });
    $('radSlider').addEventListener('input', (e) => { $('radVal').textContent = `${e.target.value} m`; });
    $('winSlider').addEventListener('input', (e) => { $('winVal').textContent = `${Number(e.target.value).toFixed(1)} hrs`; });
    $('showSensitiveZones').addEventListener('change', renderCommandMap);

    $('applyReclusterBtn').addEventListener('click', async () => {
      const btn = $('applyReclusterBtn');
      btn.disabled = true;
      btn.textContent = 'Reclustering...';
      try {
        const res = await api('/api/recluster', {
          method: 'POST',
          body: JSON.stringify({
            similarity_threshold: Number($('thrSlider').value),
            radius_m: Number($('radSlider').value),
            acute_window_hours: Number($('winSlider').value),
          }),
        });
        toast(`Recomputed ${res.cluster_count} clusters under thr=${res.threshold}, rad=${res.radius_m}m`);
        await refreshCoreState(false);
      } catch (err) { toast(err.message, 'error'); }
      finally { btn.disabled = false; btn.textContent = 'Recompute 3-Gate Clusters'; }
    });
  }

  function initCommandMap() {
    if (state.commandMap || !window.L) return;
    const map = L.map('commandMap').setView([17.730, 83.314], 12);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 18,
    }).addTo(map);
    state.commandMap = map;
    state.commandLayers = L.layerGroup().addTo(map);
  }

  function renderCommandMap() {
    if (!window.L || !state.commandMap || !state.commandLayers) {
      renderOfflineSvgMap();
      return;
    }
    state.commandLayers.clearLayers();
    const byId = Object.fromEntries(state.clusters.map((c) => [c.cluster_id, c]));

    // Sensitive zone overlays
    if ($('showSensitiveZones').checked && state.meta && state.meta.sensitive_zones) {
      state.meta.sensitive_zones.forEach((z) => {
        L.circle([z.lat, z.lon], {
          radius: z.radius_m,
          color: '#7c3aed',
          fillColor: '#7c3aed',
          fillOpacity: 0.08,
          weight: 1.5,
          dashArray: '4 4',
        }).bindTooltip(`${z.name} (+${z.boost} sev)`).addTo(state.commandLayers);
      });
    }

    // Causal links (dashed teal lines from Root Cause -> Symptom)
    state.clusters.forEach((c) => {
      if (c.parent_cluster_id && byId[c.parent_cluster_id]) {
        const root = byId[c.parent_cluster_id];
        L.polyline(
          [[root.center_lat, root.center_lon], [c.center_lat, c.center_lon]],
          { color: '#0d9488', weight: 3, dashArray: '6 5', opacity: 0.9 }
        ).bindTooltip(`Causal: ${root.cluster_id} (${root.category}) → ${c.cluster_id} (${c.category})`).addTo(state.commandLayers);
      }
    });

    // Cluster CircleMarkers
    state.clusters.forEach((c) => {
      const col = tierColor(c.tier);
      const rad = Math.min(20, 6 + Math.sqrt(c.call_count) * 2.2);
      L.circleMarker([c.center_lat, c.center_lon], {
        radius: rad,
        color: '#ffffff',
        weight: 2,
        fillColor: col,
        fillOpacity: 0.88,
      })
      .bindPopup(`
        <div style="min-width:200px;">
          <strong>${esc(c.cluster_id)} — ${esc(c.tier)}</strong><br/>
          ${esc(c.title)}<br/>
          <small>${c.call_count} calls • Sev ${c.severity_score.toFixed(2)} • ${esc(c.status)}</small>
        </div>
      `)
      .addTo(state.commandLayers);
    });
  }

  function renderOfflineSvgMap() {
    const el = $('commandMap');
    if (!state.clusters.length) return;
    const lats = state.clusters.map((c) => c.center_lat);
    const lons = state.clusters.map((c) => c.center_lon);
    const minLat = Math.min(...lats), maxLat = Math.max(...lats);
    const minLon = Math.min(...lons), maxLon = Math.max(...lons);
    const px = (lo) => 40 + ((lo - minLon) / Math.max(0.001, maxLon - minLon)) * 720;
    const py = (la) => 460 - ((la - minLat) / Math.max(0.001, maxLat - minLat)) * 410;
    const byId = Object.fromEntries(state.clusters.map((c) => [c.cluster_id, c]));

    const lines = state.clusters.filter((c) => c.parent_cluster_id && byId[c.parent_cluster_id]).map((c) => {
      const r = byId[c.parent_cluster_id];
      return `<line x1="${px(r.center_lon)}" y1="${py(r.center_lat)}" x2="${px(c.center_lon)}" y2="${py(c.center_lat)}" stroke="#0d9488" stroke-width="2.5" stroke-dasharray="6 4"/>`;
    }).join('');
    const dots = state.clusters.map((c) => {
      const r = Math.min(18, 5 + Math.sqrt(c.call_count) * 1.8);
      return `<circle cx="${px(c.center_lon)}" cy="${py(c.center_lat)}" r="${r}" fill="${tierColor(c.tier)}" stroke="#fff" stroke-width="1.5"><title>${esc(c.cluster_id)}: ${esc(c.title)} (${c.call_count} calls)</title></circle>`;
    }).join('');
    el.innerHTML = `<svg viewBox="0 0 800 500" style="width:100%;height:100%;background:#eef2f7;">${lines}${dots}</svg>`;
  }

  function renderCausalExplorer() {
    const byId = Object.fromEntries(state.clusters.map((c) => [c.cluster_id, c]));
    const links = state.clusters.filter((c) => c.parent_cluster_id && byId[c.parent_cluster_id]);
    $('causalCountBadge').textContent = `${links.length} Links`;
    const box = $('causalChainList');
    if (!links.length) {
      box.innerHTML = `<div class="empty-state" style="padding:14px;">No active causal chains within 400 m &amp; 3 hrs.</div>`;
      return;
    }
    box.innerHTML = links.map((sym) => {
      const root = byId[sym.parent_cluster_id];
      return `
        <div class="causal-item" data-jump-officer="${esc(root.cluster_id)}">
          <div><strong>${esc(root.cluster_id)}</strong> (${esc(root.category)}) → <strong>${esc(sym.cluster_id)}</strong> (${esc(sym.category)})</div>
          <div style="font-size:11.5px;color:#0f766e;margin-top:2px;">Dispatch root-cause crew first: ${esc(root.title)}</div>
        </div>`;
    }).join('');

    box.querySelectorAll('[data-jump-officer]').forEach((el) => {
      el.addEventListener('click', () => {
        state.selectedClusterId = el.dataset.jumpOfficer;
        document.querySelector('[data-tab="officer"]').click();
        renderOfficerQueue();
        renderIncidentFrame();
      });
    });
  }

  function renderCategoryChart() {
    const counts = {};
    state.clusters.forEach((c) => { counts[c.category] = (counts[c.category] || 0) + c.call_count; });
    const entries = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 8);
    if (!window.Chart) {
      $('categoryChartWrap').innerHTML = renderSvgBars(entries.map(([k, v]) => ({ label: k, val: v })));
      return;
    }
    if (state.charts.cat) state.charts.cat.destroy();
    const ctx = $('categoryChart').getContext('2d');
    state.charts.cat = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: entries.map(([k]) => k),
        datasets: [{ label: 'Calls', data: entries.map(([, v]) => v), backgroundColor: '#0d9488', borderRadius: 6 }],
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
    });
  }

  function renderSvgBars(items) {
    const maxV = Math.max(1, ...items.map((i) => i.val));
    return `<div style="display:flex;flex-direction:column;gap:8px;padding-top:8px;">` +
      items.map((i) => `
        <div class="bar-row">
          <span style="overflow:hidden;text-overflow:ellipsis;">${esc(i.label)}</span>
          <div class="bar-track"><div class="bar-fill geo" style="width:${(i.val / maxV) * 100}%"></div></div>
          <strong>${i.val}</strong>
        </div>`).join('') + `</div>`;
  }

  // ---------- TAB 4: ML Lab & Self-Learning ----------
  async function loadMlLab() {
    try {
      const [qResp, vResp, dResp] = await Promise.all([
        api('/api/active-learning/queue?limit=5'),
        api('/api/model/versions'),
        api('/api/model/drift'),
      ]);
      renderActiveLearningQueue(qResp.queue || []);
      renderModelVersions(vResp.versions || []);
      renderDrift(dResp);
    } catch (err) { toast(`ML Lab load error: ${err.message}`, 'error'); }
  }

  function renderActiveLearningQueue(queue) {
    const box = $('activeLearningList');
    if (!queue.length) {
      box.innerHTML = `<div class="empty-state">All nearby uncertain pairs have been labeled!</div>`;
      return;
    }
    box.innerHTML = queue.map((p) => `
      <div class="al-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span class="badge badge-teal">Dense ${p.dense_sim} • BM25 ${p.bm25_score} • ${p.dist_m}m</span>
          <span class="badge badge-neutral">Model prob: ${p.predicted_prob}</span>
        </div>
        <div class="al-texts">
          <div class="al-msg"><strong>${esc(p.rec_a)}</strong> (${esc(p.category_a)})<br/>${esc(p.text_a)}</div>
          <div class="al-msg"><strong>${esc(p.rec_b)}</strong> (${esc(p.category_b)})<br/>${esc(p.text_b)}</div>
        </div>
        <div class="al-actions">
          <span style="font-size:12px;color:#475569;">${esc(p.why_uncertain)}</span>
          <div style="display:flex;gap:6px;">
            <button class="btn btn-teal btn-sm" data-fb-a="${esc(p.rec_a)}" data-fb-b="${esc(p.rec_b)}" data-fb-lbl="1">Same (Merge)</button>
            <button class="btn btn-outline btn-sm" data-fb-a="${esc(p.rec_a)}" data-fb-b="${esc(p.rec_b)}" data-fb-lbl="0">Different (Split)</button>
          </div>
        </div>
      </div>`).join('');

    box.querySelectorAll('[data-fb-a]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          await api('/api/feedback/pair', {
            method: 'POST',
            body: JSON.stringify({
              rec_a: btn.dataset.fbA,
              rec_b: btn.dataset.fbB,
              label: Number(btn.dataset.fbLbl),
              source: 'active_learning',
              actor_id: state.activeOfficer,
            }),
          });
          toast(`Recorded Active Learning label (${btn.dataset.fbLbl === '1' ? 'Merge' : 'Separate'})`);
          loadMlLab();
          refreshCoreState(false);
        } catch (err) { toast(err.message, 'error'); }
      });
    });
  }

  function renderModelVersions(versions) {
    $('modelVersionsBody').innerHTML = versions.map((v) => {
      const bClass = v.status === 'active' ? 'badge-green' : v.status === 'rejected_regression' ? 'badge-p0' : 'badge-neutral';
      return `
        <tr>
          <td><strong>${esc(v.version)}</strong></td>
          <td><span class="badge ${bClass}">${esc(v.status)}</span></td>
          <td>${v.training_count}</td>
          <td><strong>${Number(v.heldout_f1).toFixed(4)}</strong></td>
          <td>${Number(v.bcubed_f1).toFixed(4)}</td>
          <td>${Number(v.purity).toFixed(4)}</td>
          <td>${Number(v.ari).toFixed(4)}</td>
          <td>${Number(v.p0_recall).toFixed(4)}</td>
          <td>${fmtTime(v.created_at)}</td>
        </tr>`;
    }).join('');
  }

  function renderDrift(d) {
    const badge = $('driftStatusBadge');
    badge.className = `badge ${d.drift_detected ? 'badge-p1' : 'badge-green'}`;
    badge.textContent = d.status;
    if (!d.surging_tokens || !d.surging_tokens.length) {
      $('driftPanel').innerHTML = `<div style="font-size:13px;color:#475569;">Seed vocab baseline: <strong>${d.seed_vocab_size}</strong> tokens • Live records scanned: <strong>${d.live_complaint_count}</strong>. No surging out-of-distribution terms detected.</div>`;
      return;
    }
    $('driftPanel').innerHTML = d.surging_tokens.map((t) => `
      <div class="drift-token-row">
        <span><strong>${esc(t.token)}</strong></span>
        <span>Live: ${t.live_count} vs Seed: ${t.seed_count}</span>
        <span class="badge badge-p1">${t.drift_ratio}x surge</span>
      </div>`).join('');
  }

  function initMlLab() {
    $('refreshQueueBtn').addEventListener('click', loadMlLab);
    $('retrainBtn').addEventListener('click', async () => {
      const btn = $('retrainBtn');
      btn.disabled = true;
      btn.textContent = 'Training on CPU...';
      try {
        const res = await api('/api/model/retrain', { method: 'POST' });
        const box = $('retrainStatus');
        box.innerHTML = `
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
            <strong>${esc(res.version)} — ${res.promoted ? 'PROMOTED TO ACTIVE' : 'ROLLED BACK (REGRESSION GUARD)'}</strong>
            <span class="badge ${res.promoted ? 'badge-green' : 'badge-p0'}">${esc(res.status)}</span>
          </div>
          <div style="margin-top:6px;font-size:12.5px;">
            Trained on <strong>${res.training_count}</strong> clean pairs (excluded <strong>${res.excluded_heldout_count}</strong> held-out pairs) in <strong>${res.elapsed_ms} ms</strong>.<br/>
            Held-out Pairwise F1: ${Number(res.previous_active_f1).toFixed(4)} → <strong>${Number(res.new_heldout_f1).toFixed(4)}</strong> •
            B-Cubed F1: <strong>${Number(res.bcubed_f1).toFixed(4)}</strong> •
            P0 Recall: <strong>${Number(res.p0_recall).toFixed(4)}</strong>
          </div>`;
        toast(res.promoted ? `Promoted ${res.version} live!` : `Blocked ${res.version}: regression detected`, res.promoted ? 'info' : 'warn');
        await loadMlLab();
        await refreshCoreState(false);
      } catch (err) {
        $('retrainStatus').innerHTML = `<span style="color:#dc2626;font-weight:600;">${esc(err.message)}</span>`;
        toast(err.message, 'warn');
      } finally {
        btn.disabled = false;
        btn.textContent = '1-Click Retrain Model';
      }
    });
  }

  // ---------- TAB 5: Shadow Scorecard ----------
  async function loadScorecard() {
    try {
      const [abl, swp, logs] = await Promise.all([
        api('/api/model/ablation'),
        api('/api/evaluation/sweep'),
        api('/api/audit-logs?limit=80'),
      ]);
      $('ablationHeldoutBadge').textContent = `${abl.heldout_count} Held-Out Records`;
      renderAblationTable(abl.engines || []);
      renderAblationChart(abl.engines || []);
      renderSweepChart(swp.points || []);
      renderAuditLogs(logs.logs || []);
    } catch (err) { toast(`Scorecard error: ${err.message}`, 'error'); }
  }

  function renderAblationTable(engines) {
    $('ablationTableBody').innerHTML = engines.map((e, i) => `
      <tr style="${i === engines.length - 1 ? 'background:#f0fdfa;font-weight:600;' : ''}">
        <td><strong>${esc(e.label)}</strong></td>
        <td>${e.predicted_clusters} / ${e.true_clusters}</td>
        <td>${e.pairwise_precision.toFixed(4)}</td>
        <td>${e.pairwise_recall.toFixed(4)}</td>
        <td><strong>${e.pairwise_f1.toFixed(4)}</strong></td>
        <td>${e.bcubed_f1.toFixed(4)}</td>
        <td>${e.purity.toFixed(4)}</td>
        <td>${e.ari.toFixed(4)}</td>
        <td><strong>${e.p0_recall.toFixed(4)}</strong></td>
      </tr>`).join('');
  }

  function renderAblationChart(engines) {
    if (!window.Chart) {
      $('ablationChartWrap').innerHTML = renderSvgBars(engines.map((e) => ({ label: e.label.split(' (')[0], val: Math.round(e.bcubed_f1 * 100) })));
      return;
    }
    if (state.charts.abl) state.charts.abl.destroy();
    const ctx = $('ablationChart').getContext('2d');
    state.charts.abl = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: engines.map((e) => e.label.replace('CityPulse Full Stack', 'CityPulse')),
        datasets: [
          { label: 'B-Cubed F1', data: engines.map((e) => e.bcubed_f1), backgroundColor: '#0d9488', borderRadius: 4 },
          { label: 'Pairwise F1', data: engines.map((e) => e.pairwise_f1), backgroundColor: '#2563eb', borderRadius: 4 },
          { label: 'P0 Recall', data: engines.map((e) => e.p0_recall), backgroundColor: '#dc2626', borderRadius: 4 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.0 } },
      },
    });
  }

  function renderSweepChart(points) {
    if (!window.Chart) {
      $('sweepChartWrap').innerHTML = `<div class="empty-state">Chart.js unavailable offline — view exact numbers in table below.</div>`;
      return;
    }
    if (state.charts.swp) state.charts.swp.destroy();
    const ctx = $('sweepChart').getContext('2d');
    state.charts.swp = new Chart(ctx, {
      type: 'line',
      data: {
        labels: points.map((p) => p.threshold.toFixed(2)),
        datasets: [
          { label: 'B-Cubed F1', data: points.map((p) => p.bcubed_f1), borderColor: '#0d9488', tension: 0.25 },
          { label: 'Pairwise F1', data: points.map((p) => p.pairwise_f1), borderColor: '#2563eb', tension: 0.25 },
          { label: 'Recall', data: points.map((p) => p.pairwise_recall), borderColor: '#d97706', tension: 0.25 },
          { label: 'Purity', data: points.map((p) => p.purity), borderColor: '#dc2626', borderDash: [4, 3], tension: 0.25 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        scales: { y: { min: 0, max: 1.0 } },
      },
    });
  }

  function renderAuditLogs(logs) {
    $('auditCountBadge').textContent = `${logs.length} entries`;
    $('auditLogsBody').innerHTML = logs.map((l) => `
      <tr>
        <td style="white-space:nowrap;">${fmtTime(l.timestamp)}</td>
        <td><strong>${esc(l.actor_id)}</strong><br/><small style="color:#64748b;">${esc(l.actor_role)}</small></td>
        <td><span class="badge badge-neutral">${esc(l.action)}</span></td>
        <td>${esc(l.cluster_id || '—')}</td>
        <td style="max-width:220px;word-break:break-word;">${esc(l.old_value ? `${l.old_value} → ` : '')}${esc(l.new_value || '—')}</td>
        <td style="max-width:260px;">${esc(l.reason || '')}</td>
      </tr>`).join('');
  }

  function initScorecard() {
    $('refreshScorecardBtn').addEventListener('click', loadScorecard);
    $('demoResetBtn').addEventListener('click', async () => {
      try {
        const res = await api('/api/demo/reset', { method: 'POST' });
        toast(`Reset complete: deleted ${res.deleted_live_rows} live rows, preserved ${res.remaining_sample_rows} sample records.`);
        await refreshCoreState(false);
        loadScorecard();
      } catch (err) { toast(err.message, 'error'); }
    });
  }

  // ---------- Boot ----------
  document.addEventListener('DOMContentLoaded', async () => {
    initTabs();
    initIntake();
    initOfficerDesk();
    initMapControls();
    initMlLab();
    initScorecard();
    await refreshCoreState(false);
    connectWebSocket();
  });
})();
