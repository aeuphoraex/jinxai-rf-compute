/* =====================================================================
   JINXAI FLUID UI LAYER — shared behaviour
   1. Injects the Settings switch (persisted) into every page.
   2. Tags every config / setup / parameter element as `.cfg` so it is
      invisible until Settings is switched on ("simple by default").
   3. Rewrites technical labels into plain language.
   ===================================================================== */
(function () {
  'use strict';
  var KEY = 'jinxai_cfg_on';
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var byId = function (id) { return document.getElementById(id); };

  function cfgOn() { try { return localStorage.getItem(KEY) === '1'; } catch (_) { return false; } }
  function setCfgPersist(v) { try { localStorage.setItem(KEY, v ? '1' : '0'); } catch (_) {} }

  function tag(el) { if (el && el.classList) el.classList.add('cfg'); }
  function tagAll(sel, root) { $$(sel, root).forEach(tag); }
  function tagId(id) { tag(byId(id)); }
  function tagField(id) {
    var e = byId(id); if (!e) return;
    tag(e.closest('.field') || e.closest('label') || e.parentElement);
  }
  function tagRowOf(id) { var e = byId(id); if (e) tag(e.closest('.row') || e.parentElement); }
  function tagByText(sel, rx, root) {
    $$(sel, root).forEach(function (el) { if (rx.test((el.textContent || '').trim())) tag(el); });
  }
  function relabel(el, text) { if (el) el.textContent = text; }
  function relabelByText(sel, rx, text) {
    $$(sel).forEach(function (el) { if (rx.test((el.textContent || '').trim())) el.textContent = text; });
  }

  /* ---------- PAGE DETECTION ---------- */
  var PAGE = byId('terminalLogs') ? 'webui' : ($('.addon-shell') ? 'studio' : (byId('heatmapCanvas') ? 'rflab' : 'other'));

  /* ---------- WEBUI RULES ---------- */
  function rulesWebui() {
    tagAll('.synaptic-mode-pills');            // BASIC / ADVANCED / EXPERT pills live behind Settings
    tagAll('.rf-lab-link');
    tagAll('.sub-telemetry');
    tagAll('.synapse-stat-strip');
    tagAll('footer.hud-footer');
    tagAll('.quick-macro-strip');
    tagAll('.adv-boot-packet');
  }

  /* ---------- LORA STUDIO RULES ---------- */
  function rulesStudio() {
    // Header status chips + advanced tabs
    tagId('pillDoctor'); tagId('pillSurg'); tagId('trainBaseBadge');
    $$('.nav-tab').forEach(function (b) {
      var oc = b.getAttribute('onclick') || '';
      if (/tab-surgical|tab-cvec/.test(oc)) tag(b);
    });
    tagId('tab-surgical'); tagId('tab-cvec');

    // Library tab: keep drop zone + gallery + auto-describe
    tagField('importDirInput');
    $$('button').forEach(function (b) {
      var oc = b.getAttribute('onclick') || '';
      if (/importFolder\(|batchPrependTrigger\(|downloadCloudPack\(|launchTraining\('local_sd15_peft'\)/.test(oc)) tag(b);
    });
    var dzSpan = $('#dropzone span'); if (dzSpan) tag(dzSpan);

    // Train tab: only style name + one big button remain
    ['trainBaseCkptSel', 'trArchSel', 'trRankIn', 'trStepsIn', 'trLrIn', 'trResSel'].forEach(tagField);
    tagRowOf('optMinSnr');
    tagId('trainConsole');

    // Test tab: keep prompt + LoRA; hide profile / weight / steps
    ['benchProfileSel', 'benchWeightIn', 'benchStepsIn'].forEach(tagField);

    // Explanatory notes are config-level reading (status line stays)
    $$('.note').forEach(function (n) { if (n.id !== 'libActionMsg') tag(n); });

    // Sensible hidden defaults so the simple path produces quality output
    var res = byId('trResSel'); if (res && !res.dataset.jxInit) { res.value = '512'; res.dataset.jxInit = '1'; }

    // Plain-language labels
    var brand = $('.brand-title'); relabel(brand, 'JINXAI Studio');
    var back = $('.brand-row a.btn'); relabel(back, '\u2190 Home');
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
    var dzStrong = $('#dropzone strong'); relabel(dzStrong, 'Drop images here \u2014 or click to browse');
    relabel(byId('btnAutoCap'), '\u2728 Describe my images automatically');
    relabel(byId('btnStartModalTrain'), '\u2728 Train my style');
    relabel(byId('btnRunAB'), 'Compare with and without my style');
    var trig = byId('trTrigIn'); if (trig) {
      var lab = trig.parentElement && trig.parentElement.querySelector('label');
      if (lab) lab.textContent = 'Style name (a short unique word)';
    }
    var bp = byId('benchPromptIn'); if (bp) {
      var l2 = bp.parentElement && bp.parentElement.querySelector('label');
      if (l2) l2.textContent = 'What should it draw? (include your style name)';
    }
    var bl = byId('benchLoraSel'); if (bl) {
      var l3 = bl.parentElement && bl.parentElement.querySelector('label');
      if (l3) l3.textContent = 'Your trained style';
    }
    // Keep a hidden-tab from being the active one when Settings is off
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

  /* ---------- RF LAB RULES ---------- */
  function rulesRfLab() {
    tagAll('.banner');
    tagAll('.badges');
    tagAll('.kpis');
    tagAll('.card > .muted');
    tagId('svdCanvas');
    // Hide physics-bench cards; keep Room State + Teach the Room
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
    // Widen the remaining cards to a clean two-up layout
    $$('section.card:not(.cfg)').forEach(function (c) {
      c.classList.remove('span-7', 'span-5', 'span-6');
      c.classList.add('span-6');
    });
  }

  /* ---------- SETTINGS SWITCH ---------- */
  function buildSwitch() {
    if (byId('jxSettings')) return;
    var lab = document.createElement('label');
    lab.className = 'jx-switch';
    lab.id = 'jxSettings';
    lab.title = 'Show advanced settings, setup and parameters';
    lab.innerHTML =
      '<span class="jx-gear">\u2699</span><span class="jx-switch-label">Settings</span>' +
      '<input type="checkbox" id="jxCfgToggle" aria-label="Show advanced settings">' +
      '<span class="jx-track"><span class="jx-thumb"></span></span>';
    var host = $('.header-actions') || $('.topbar > .row:last-child') || $('.topbar') || $('header .badges') || $('header');
    if (host) { host.appendChild(lab); }
    else { lab.classList.add('jx-floating'); document.body.appendChild(lab); }
    var cb = byId('jxCfgToggle');
    cb.checked = cfgOn();
    cb.addEventListener('change', function () { applyCfg(cb.checked, true); });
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

  /* Remember the user's preferred power-mode only while Settings is on */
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
    buildSwitch();
    wrapSetUIMode();
    document.body.classList.toggle('cfg-on', cfgOn());
    if (PAGE === 'webui' && !cfgOn() && typeof window.setUIMode === 'function') {
      try { window.setUIMode('basic'); } catch (_) {}
    }
    // Dynamically-built content (galleries, selects) may add config bits later — re-tag cheaply
    var mo = new MutationObserver(function () {
      if (PAGE === 'studio') { $$('.note').forEach(function (n) { if (n.id !== 'libActionMsg' && !n.classList.contains('cfg')) tag(n); }); }
    });
    mo.observe(document.body, { childList: true, subtree: true });
    window.JinxUI = { cfgOn: cfgOn, setCfg: function (v) { applyCfg(!!v, true); }, tag: tag };
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
