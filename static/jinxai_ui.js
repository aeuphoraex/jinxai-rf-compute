/* =====================================================================
   JINXAI STUDIO UI LAYER — shared behaviour + Pro Tier Upsell Engine
   1. Injects the Settings switch (persisted) & Pro Tier button into every page.
   2. Hides all config/setup/param controls (.cfg) until Settings is enabled.
   3. Backs every Pro Tier upsell with live /api/pro/status & /api/pro/activate.
   ===================================================================== */
(function () {
  'use strict';
  var KEY = 'jinxai_cfg_on';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var byId = function (id) { return document.getElementById(id); };

  var PRO_STATE = { is_pro: false, tier: 'free', plan_name: 'Starter (Free Local)', catalog: [], price_monthly_usd: 19 };
  window.jinxaiPro = {
    isPro: function () { return !!PRO_STATE.is_pro; },
    state: function () { return PRO_STATE; },
    openModal: function (highlightId) { openProModal(highlightId); },
    refresh: refreshProState
  };

  function cfgOn() { try { return localStorage.getItem(KEY) === '1'; } catch (_) { return false; } }
  function setCfgPersist(v) { try { localStorage.setItem(KEY, v ? '1' : '0'); } catch (_) {} }

  function tag(el) { if (el && el.classList) el.classList.add('cfg'); }
  function tagAll(sel, root) { $$(sel, root).forEach(tag); }
  function tagId(id) { tag(byId(id)); }
  function tagField(id) { var e = byId(id); if (e) tag(e.closest('.field') || e.closest('label') || e.parentElement); }
  function tagRowOf(id) { var e = byId(id); if (e) tag(e.closest('.row') || e.parentElement); }
  function relabel(el, text) { if (el) el.textContent = text; }
  function relabelByText(sel, rx, text) {
    $$(sel).forEach(function (el) { if (rx.test((el.textContent || '').trim())) el.textContent = text; });
  }

  var PAGE = byId('terminalLogs') ? 'webui' : ($('.addon-shell') ? 'studio' : (byId('heatmapCanvas') ? 'rflab' : 'other'));

  function rulesWebui() {
    tagAll('.synaptic-mode-pills');
    tagAll('.rf-lab-link');
    tagAll('.sub-telemetry');
    tagAll('.synapse-stat-strip');
    tagAll('footer.hud-footer');
    tagAll('.quick-macro-strip');
    tagAll('.adv-boot-packet');
  }

  function rulesStudio() {
    tagId('pillDoctor'); tagId('pillSurg'); tagId('trainBaseBadge');
    $$('.nav-tab').forEach(function (b) {
      if (/tab-surgical|tab-cvec/.test(b.getAttribute('onclick') || '')) tag(b);
    });
    tagId('tab-surgical'); tagId('tab-cvec');
    tagField('importDirInput');
    $$('button').forEach(function (b) {
      if (/importFolder\(|batchPrependTrigger\(|downloadCloudPack\(|launchTraining\('local_sd15_peft'\)/.test(b.getAttribute('onclick') || '')) tag(b);
    });
    var dzSpan = $('#dropzone span'); if (dzSpan) tag(dzSpan);
    ['trainBaseCkptSel', 'trArchSel', 'trRankIn', 'trStepsIn', 'trLrIn', 'trResSel'].forEach(tagField);
    tagRowOf('optMinSnr');
    tagId('trainConsole');
    ['benchProfileSel', 'benchWeightIn', 'benchStepsIn'].forEach(tagField);
    $$('.note').forEach(function (n) { if (n.id !== 'libActionMsg') tag(n); });
    var res = byId('trResSel'); if (res && !res.dataset.jxInit) { res.value = '512'; res.dataset.jxInit = '1'; }
    relabel($('.brand-title'), 'JINXAI RF-AI COMPUTE SYSTEM · Studio');
    relabel($('.brand-row a.btn'), '\u2190 Home');
    var tabs = $$('.nav-tab:not(.cfg)');
    if (tabs[0]) tabs[0].textContent = '\uD83D\uDDBC  Images';
    if (tabs[1]) tabs[1].textContent = '\u2728  Train';
    if (tabs[2]) tabs[2].textContent = '\uD83D\uDD0D  Try it';
    relabelByText('button', /^\+ NEW IMAGE LIBRARY$/, '+ New collection');
    relabelByText('h2', /^UPLOAD OR IMPORT CUSTOM TRAINING IMAGES$/, 'Add your images');
    relabelByText('h2', /^EMBEDDED IMAGE GALLERY/, 'Your images');
    relabelByText('h2', /^TRAINING CONFIGURATION/, 'Train your style');
    relabelByText('h2', /^LIVE TRAINING TELEMETRY/, 'Progress');
    relabelByText('h2', /^INSTANT A\/B COMPARISON/, 'Try your style');
    relabel($('#dropzone strong'), 'Drop images here \u2014 or click to browse');
    relabel(byId('btnAutoCap'), '\u2728 Describe my images automatically');
    relabel(byId('btnStartModalTrain'), '\u2728 Train my style');
    relabel(byId('btnRunAB'), 'Compare with and without my style');
    ensureVisibleTab();
  }

  function ensureVisibleTab() {
    if (cfgOn() || PAGE !== 'studio') return;
    var active = $('.pane.active');
    if (active && active.classList.contains('cfg') && typeof window.openTab === 'function') {
      var first = $('.nav-tab:not(.cfg)');
      try { window.openTab('tab-library', first); } catch (_) {}
    }
  }

  function rulesRfLab() {
    tagAll('.banner'); tagAll('.badges'); tagAll('.kpis'); tagAll('.card > .muted'); tagId('svdCanvas');
    $$('section.card').forEach(function (c) {
      if (c.querySelector('#multEmitterSelect') || c.querySelector('#matrixGrid') || c.querySelector('table')) tag(c);
    });
    tagId('resCountInput');
    relabelByText('h1', /RT5370 RF Physics Compute Lab/i, 'Room Sensing');
    relabelByText('h2', /^1\./, 'Room activity');
    relabelByText('h2', /^3\./, 'Teach the room');
    relabelByText('button', /^Calibrate Baseline$/, 'Reset to empty room');
    relabelByText('button', /^Record State$/, 'Record');
    relabelByText('button', /^Train Readout W$/, 'Learn these states');
    relabelByText('button', /^Clear$/, 'Start over');
    $$('section.card:not(.cfg)').forEach(function (c) {
      c.classList.remove('span-7', 'span-5', 'span-6'); c.classList.add('span-6');
    });
  }

  async function refreshSwapPill() {
    var sb = byId('jxSwapBtn');
    if (!sb) return;
    try {
      var r = await fetch('/api/swap/status');
      if (!r.ok) return;
      var d = await r.json();
      var ram = (d.system_ram && d.system_ram.ram_used_pct) ? (d.system_ram.ram_used_pct + '% RAM') : 'RAM';
      var slot = d.llm_resident ? 'LLM' : (d.visual_resident ? 'IMG' : 'PARKED');
      sb.textContent = '\uD83D\uDCBE ' + slot + ' \u00B7 ' + ram + (slot === 'PARKED' ? '' : ' (Park)');
      sb.style.color = slot === 'PARKED' ? '#34d399' : '#e2e8f0';
    } catch (_) {}
  }

  async function refreshProState() {
    try {
      var r = await fetch('/api/pro/status');
      if (r.ok) {
        PRO_STATE = await r.json();
        updateProButton();
        document.dispatchEvent(new CustomEvent('jx-pro-change', { detail: PRO_STATE }));
      }
    } catch (_) {}
  }

  function updateProButton() {
    var btn = byId('jxProBtn');
    if (!btn) return;
    btn.classList.toggle('active', !!PRO_STATE.is_pro);
    btn.innerHTML = PRO_STATE.is_pro ? '\u2726 PRO ACTIVE' : '\u2726 Upgrade to Pro';
  }

  function openProModal(highlightId) {
    var existing = byId('jxProModal'); if (existing) existing.remove();
    var bd = document.createElement('div');
    bd.className = 'jx-modal-backdrop';
    bd.id = 'jxProModal';
    bd.onclick = function (e) { if (e.target === bd) bd.remove(); };

    var itemsHtml = (PRO_STATE.catalog || []).map(function (it) {
      var hi = (highlightId && it.id === highlightId) ? ' style="border-color:rgba(245,158,11,.7);background:rgba(245,158,11,.08)"' : '';
      return '<div class="jx-pro-item"' + hi + '><strong>' + it.name +
        ' <span class="jx-pro-tag">' + (PRO_STATE.is_pro ? 'UNLOCKED' : 'PRO') + '</span></strong>' +
        '<p>' + it.summary + '</p></div>';
    }).join('');

    bd.innerHTML =
      '<div class="jx-modal">' +
        '<div class="jx-modal-head">' +
          '<div class="jx-modal-title">\u2726 JINXAI RF-AI COMPUTE SYSTEM · Pro Studio' + (PRO_STATE.is_pro ? ' \u2014 Active' : ' \u2014 $' + (PRO_STATE.price_monthly_usd || 19) + '/mo') + '</div>' +
          '<button class="jx-modal-close" id="jxProClose" aria-label="Close">\u2715</button>' +
        '</div>' +
        '<div style="font-size:12.5px;color:var(--jx-mute);line-height:1.5">' +
          (PRO_STATE.is_pro
            ? 'Plan: <b style="color:#a7f3d0">' + PRO_STATE.plan_name + '</b>. All Pro Video, 48kHz Audio, AST Code Security, and HyperAgent Council capabilities are unlocked.'
            : 'Every Pro upgrade below is locally integrated and unlocks immediately with a 14-day local trial or Pro license key.') +
        '</div>' +
        '<div class="jx-pro-grid">' + itemsHtml + '</div>' +
        '<div class="jx-modal-actions">' +
          (PRO_STATE.is_pro
            ? '<button class="jx-btn-ghost" id="jxProDowngrade">Switch back to Free Tier</button>'
            : '<button class="jx-btn-pro" id="jxProTrial">\u2726 Activate 14-Day Pro Trial (Instant)</button>' +
              '<input type="text" id="jxProKeyIn" placeholder="Or enter license key..." style="flex:1;min-width:160px;padding:8px 12px;background:rgba(255,255,255,.05);border:1px solid var(--jx-line);color:#fff;font-size:12px">' +
              '<button class="jx-btn-ghost" id="jxProApplyKey">Activate Key</button>') +
        '</div>' +
      '</div>';

    document.body.appendChild(bd);
    byId('jxProClose').onclick = function () { bd.remove(); };
    var tr = byId('jxProTrial');
    if (tr) tr.onclick = async function () {
      await fetch('/api/pro/activate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'trial' }) });
      await refreshProState(); bd.remove();
    };
    var ak = byId('jxProApplyKey');
    if (ak) ak.onclick = async function () {
      var k = (byId('jxProKeyIn').value || '').trim();
      if (!k) return;
      await fetch('/api/pro/activate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'activate', license_key: k }) });
      await refreshProState(); bd.remove();
    };
    var dg = byId('jxProDowngrade');
    if (dg) dg.onclick = async function () {
      await fetch('/api/pro/activate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action: 'free' }) });
      await refreshProState(); bd.remove();
    };
  }

  var activeWsId = 'main';
  var wsEventSource = null;
  try { activeWsId = localStorage.getItem('jinxai_active_ws') || 'main'; } catch (_) {}

  async function openCollabModal() {
    var existing = byId('jxWsModal'); if (existing) existing.remove();
    if (wsEventSource) { try { wsEventSource.close(); } catch (_) {} wsEventSource = null; }

    var bd = document.createElement('div');
    bd.className = 'jx-modal-backdrop';
    bd.id = 'jxWsModal';
    bd.onclick = function (e) { if (e.target === bd) { if (wsEventSource) wsEventSource.close(); bd.remove(); } };
    bd.innerHTML =
      '<div class="jx-modal" style="width:min(680px,96vw)">' +
        '<div class="jx-modal-head">' +
          '<div class="jx-modal-title">\uD83D\uDC65 Collaborative Workspaces</div>' +
          '<button class="jx-modal-close" id="jxWsClose">\u2715</button>' +
        '</div>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-bottom:12px">' +
          '<select id="jxWsSelect" style="flex:1;min-width:190px;padding:8px 12px;background:rgba(255,255,255,.06);border:1px solid var(--jx-line);color:#fff;font-size:12.5px"></select>' +
          '<input type="text" id="jxWsNameIn" placeholder="Your name" value="Operator" style="width:120px;padding:8px 10px;background:rgba(255,255,255,.06);border:1px solid var(--jx-line);color:#fff;font-size:12px">' +
          '<button class="jx-btn-ghost" id="jxWsNewBtn">+ New Room</button>' +
          '<button class="jx-btn-ghost" id="jxWsJoinBtn">Join Code</button>' +
        '</div>' +
        '<div id="jxWsMeta" style="font-size:12px;color:var(--jx-mute);margin-bottom:10px;text-align:center">Loading workspace\u2026</div>' +
        '<div id="jxWsFeed" style="max-height:240px;overflow-y:auto;display:grid;gap:7px;padding:10px;border-radius:14px;background:rgba(5,10,20,.65);border:1px solid var(--jx-line);margin-bottom:12px"></div>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap;justify-content:center">' +
          '<input type="text" id="jxWsMsgIn" placeholder="Post to shared room or ask JINXAI together\u2026" style="flex:1;min-width:220px;padding:9px 12px;background:rgba(255,255,255,.06);border:1px solid var(--jx-line);color:#fff;font-size:12.5px">' +
          '<button class="jx-btn-ghost" id="jxWsPostBtn">Send Note</button>' +
          '<button class="jx-btn-pro" id="jxWsAskAiBtn">\u26A1 Ask AI in Room</button>' +
        '</div>' +
      '</div>';
    document.body.appendChild(bd);
    byId('jxWsClose').onclick = function () { if (wsEventSource) wsEventSource.close(); bd.remove(); };

    async function loadListAndRoom(targetId) {
      var lr = await fetch('/api/workspaces');
      var ld = await lr.json();
      var sel = byId('jxWsSelect');
      sel.innerHTML = (ld.workspaces || []).map(function (w) {
        return '<option value="' + w.ws_id + '">' + w.name + ' (' + w.invite_code + ' \u00B7 ' + w.member_count + ' online)</option>';
      }).join('');
      activeWsId = targetId || activeWsId || 'main';
      if (!sel.querySelector('option[value="' + activeWsId + '"]')) activeWsId = 'main';
      sel.value = activeWsId;
      try { localStorage.setItem('jinxai_active_ws', activeWsId); } catch (_) {}
      if (typeof activeSessionId !== 'undefined') window.activeSessionId = activeWsId;
      await loadRoomDetail(activeWsId);
    }

    async function loadRoomDetail(wsId) {
      if (wsEventSource) { try { wsEventSource.close(); } catch (_) {} }
      var dr = await fetch('/api/workspaces/' + encodeURIComponent(wsId));
      var dd = await dr.json();
      if (!dd.ok) return;
      var w = dd.workspace;
      byId('jxWsMeta').innerHTML =
        'Invite Code: <b style="color:#38e0ff">' + w.invite_code + '</b> \u00B7 Members: <b>' +
        (w.members || []).map(function (m) { return m.member_name; }).join(', ') + '</b>' +
        (w.shared_goal ? '<br>Goal: ' + w.shared_goal : '');
      var feed = byId('jxWsFeed');
      feed.innerHTML = '';
      (w.messages || []).forEach(appendFeedMsg);
      feed.scrollTop = feed.scrollHeight;
      var btn = byId('jxWsBtn');
      if (btn) btn.textContent = '\uD83D\uDC65 ' + w.name.slice(0, 16);

      try {
        wsEventSource = new EventSource('/api/workspaces/' + encodeURIComponent(wsId) + '/stream');
        wsEventSource.onmessage = function (ev) {
          try {
            var d = JSON.parse(ev.data);
            if (d.type === 'message') { appendFeedMsg(d); feed.scrollTop = feed.scrollHeight; }
          } catch (_) {}
        };
      } catch (_) {}
    }

    function appendFeedMsg(m) {
      var feed = byId('jxWsFeed');
      if (!feed) return;
      var div = document.createElement('div');
      div.className = 'jx-trace-step';
      div.innerHTML = '<b>' + String(m.author || 'User').replace(/</g, '&lt;') + '</b> <span style="opacity:.6;font-size:10px">[' + (m.kind || 'chat') + ']</span><br>' +
        String(m.content || '').replace(/</g, '&lt;');
      feed.appendChild(div);
    }

    byId('jxWsSelect').onchange = function (e) { activeWsId = e.target.value; loadRoomDetail(activeWsId); };
    byId('jxWsNewBtn').onclick = async function () {
      var nm = window.prompt('New collaborative workspace name:');
      if (!nm || !nm.trim()) return;
      var r = await fetch('/api/workspaces', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: nm.trim(), owner: byId('jxWsNameIn').value.trim() || 'Operator' })
      });
      var d = await r.json();
      if (r.status === 402 && d.requires_pro) { bd.remove(); openProModal(d.pro_feature_id); return; }
      if (d.ok && d.workspace) loadListAndRoom(d.workspace.ws_id);
    };
    byId('jxWsJoinBtn').onclick = async function () {
      var code = window.prompt('Enter workspace invite code (e.g. JINX-MAIN):');
      if (!code || !code.trim()) return;
      var r = await fetch('/api/workspaces/join', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ invite_code: code.trim(), member_name: byId('jxWsNameIn').value.trim() || 'Guest' })
      });
      var d = await r.json();
      if (d.ok && d.workspace) loadListAndRoom(d.workspace.ws_id);
      else window.alert(d.error || 'Invite code not found');
    };
    byId('jxWsPostBtn').onclick = async function () {
      var inp = byId('jxWsMsgIn');
      var txt = inp.value.trim(); if (!txt) return;
      inp.value = '';
      await fetch('/api/workspaces/' + encodeURIComponent(activeWsId) + '/post', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ author: byId('jxWsNameIn').value.trim() || 'Operator', content: txt })
      });
    };
    byId('jxWsAskAiBtn').onclick = async function () {
      var inp = byId('jxWsMsgIn');
      var txt = inp.value.trim(); if (!txt) return;
      inp.value = '';
      var b = byId('jxWsAskAiBtn');
      b.disabled = true; b.textContent = 'AI Thinking\u2026';
      try {
        await fetch('/api/workspaces/' + encodeURIComponent(activeWsId) + '/ask-ai', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ author: byId('jxWsNameIn').value.trim() || 'Operator', prompt: txt })
        });
      } finally {
        b.disabled = false; b.textContent = '\u26A1 Ask AI in Room';
      }
    };

    loadListAndRoom(activeWsId);
  }

  function buildControls() {
    var host = $('.header-actions') || $('.topbar > .row:last-child') || $('.topbar') || $('header .badges') || $('header');
    if (PAGE === 'webui' && !byId('jxWebOsBtn') && host) {
      var osb = document.createElement('a');
      osb.id = 'jxWebOsBtn'; osb.href = '/webos'; osb.className = 'jx-pro-btn';
      osb.style.cssText = 'text-decoration:none;background:rgba(167,139,250,.15);border-color:rgba(167,139,250,.48);color:#ede9fe';
      osb.title = 'Open JINXAI RF-AI COMPUTE SYSTEM WebOS (draggable desktop windows for Chat, Files, Bio-Brain, Workspaces & Monitor)';
      osb.textContent = '\uD83D\uDDA5 WebOS';
      host.appendChild(osb);
    }
    if (PAGE === 'webui' && !byId('jxWsBtn') && host) {
      var wb = document.createElement('button');
      wb.id = 'jxWsBtn'; wb.type = 'button'; wb.className = 'jx-pro-btn';
      wb.style.cssText = 'background:rgba(56,224,255,.12);border-color:rgba(56,224,255,.42);color:#e0f2fe';
      wb.title = 'Open real-time Collaborative Workspaces (shared rooms, invite codes, in-room AI)';
      wb.textContent = '\uD83D\uDC65 Workspaces';
      wb.onclick = function () { openCollabModal(); };
      host.appendChild(wb);
    }
    window.openCollabModal = openCollabModal;
    if (PAGE === 'webui' && !byId('jxSwapBtn') && host) {
      var sb = document.createElement('button');
      sb.id = 'jxSwapBtn'; sb.type = 'button'; sb.className = 'jx-pro-btn';
      sb.style.cssText = 'background:rgba(15,26,48,.82);border-color:var(--jx-line);color:var(--jx-mute)';
      sb.title = 'Click to park resident GGUFs and free RAM/VRAM immediately';
      sb.textContent = '\uD83D\uDCBE Swap: Auto';
      sb.onclick = async function () {
        sb.disabled = true; sb.textContent = 'Parking\u2026';
        try {
          await fetch('/api/swap/park', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
        } catch (_) {}
        sb.disabled = false;
        refreshSwapPill();
      };
      host.appendChild(sb);
      refreshSwapPill();
      setInterval(refreshSwapPill, 15000);
    }
    if (!byId('jxProBtn') && host) {
      var pb = document.createElement('button');
      pb.id = 'jxProBtn'; pb.type = 'button'; pb.className = 'jx-pro-btn';
      pb.innerHTML = '\u2726 Upgrade to Pro';
      pb.onclick = function () { openProModal(); };
      host.appendChild(pb);
    }
    if (!byId('jxSettings')) {
      var lab = document.createElement('label');
      lab.className = 'jx-switch'; lab.id = 'jxSettings';
      lab.title = 'Show advanced settings, setup and parameters';
      lab.innerHTML =
        '<span class="jx-gear">\u2699</span><span class="jx-switch-label">Settings</span>' +
        '<input type="checkbox" id="jxCfgToggle" aria-label="Show advanced settings">' +
        '<span class="jx-track"><span class="jx-thumb"></span></span>';
      if (host) host.appendChild(lab);
      else { lab.classList.add('jx-floating'); document.body.appendChild(lab); }
      var cb = byId('jxCfgToggle');
      cb.checked = cfgOn();
      cb.addEventListener('change', function () { applyCfg(cb.checked, true); });
    }
  }

  function applyCfg(on, persist) {
    document.body.classList.toggle('cfg-on', !!on);
    if (persist) setCfgPersist(on);
    var cb = byId('jxCfgToggle'); if (cb) cb.checked = !!on;
    if (PAGE === 'webui' && typeof window.setUIMode === 'function') {
      try {
        if (!on) window.setUIMode('basic');
        else {
          var pref = null; try { pref = localStorage.getItem('jinxai_pref_mode'); } catch (_) {}
          if (pref && pref !== 'basic') window.setUIMode(pref);
        }
      } catch (_) {}
    }
    if (!on) ensureVisibleTab();
    try { document.dispatchEvent(new CustomEvent('jx-cfg-change', { detail: { on: !!on } })); } catch (_) {}
  }

  function wrapSetUIMode() {
    if (PAGE !== 'webui' || typeof window.setUIMode !== 'function' || window.setUIMode.__jx) return;
    var orig = window.setUIMode;
    var wrapped = function (mode) {
      if (!cfgOn() && mode !== 'basic') mode = 'basic';
      orig(mode);
      if (cfgOn()) { try { localStorage.setItem('jinxai_pref_mode', mode); } catch (_) {} }
    };
    wrapped.__jx = true;
    window.setUIMode = wrapped;
  }

  function init() {
    if (PAGE === 'webui') rulesWebui();
    else if (PAGE === 'studio') rulesStudio();
    else if (PAGE === 'rflab') rulesRfLab();
    buildControls();
    wrapSetUIMode();
    applyCfg(cfgOn(), false);
    refreshProState();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
