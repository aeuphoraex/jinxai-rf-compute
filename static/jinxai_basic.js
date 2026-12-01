/* =====================================================================
   JINXAI WebUI — BASIC intents (Chat / Agentic / Code / Image / Video)
   Loaded after index.html's main script so it can reuse its globals.
   ===================================================================== */
(function () {
  'use strict';
  var intent = 'chat';
  var PLACEHOLDERS = {
    chat:     'Ask anything, paste a photo, or say "draw ..."',
    agentic:  'Describe a goal \u2014 a team of AI agents will plan, build and verify it',
    code:     'Describe what to build, or paste Python to run it',
    engineer: 'Enter a software title & goal \u2014 runs continuous predictive Complete \u2192 Over-Complete \u2192 Innovate cycles',
    image:    'Describe the image you want',
    video:    'Describe the short motion clip you want'
  };
  var DEFAULT_IMAGE = 'bioluminescent obsidian glass studio with glowing cyan and magenta light trails, ultra sharp, cinematic lighting';
  var DEFAULT_VIDEO = 'slow cinematic drift through a bioluminescent obsidian glass studio, glowing cyan and magenta light trails';

  function el(id) { return document.getElementById(id); }

  window.setBasicIntent = function (name, focus) {
    if (!PLACEHOLDERS[name]) name = 'chat';
    intent = name;
    ['chat', 'agentic', 'code', 'engineer', 'image', 'video'].forEach(function (k) {
      var p = el('intPill-' + k);
      if (p) p.classList.toggle('active', k === name);
    });
    var inp = el('userInput');
    if (inp) {
      inp.placeholder = PLACEHOLDERS[name];
      if (focus) inp.focus();
    }
    var hero = el('basicHero');
    if (hero && focus && name !== 'chat') { /* hero stays until first message */ }
    if (typeof window.toggleBasicDeepSolve === 'function') {
      try { window.toggleBasicDeepSolve(false); } catch (_) {}
    }
  };
  window.getBasicIntent = function () { return intent; };

  window.basicHyperVideo = function () {
    var inp = el('userInput');
    var txt = inp ? inp.value.trim() : '';
    if (inp) inp.value = '';
    window.runVideo(txt || DEFAULT_VIDEO);
  };

  function setBusyUI(on, label) {
    ['sendBtn', 'imagineBtn'].forEach(function (id) { var b = el(id); if (b) b.disabled = !!on; });
    var st = el('streamState'); if (st) st.textContent = label || 'ONLINE';
  }

  window.runVideo = async function (promptText) {
    if (typeof busy !== 'undefined' && busy) return;
    if (!promptText) return;
    busy = true;
    setBusyUI(true, 'RENDERING MOTION...');
    appendPacket('HUMAN OPERATOR', '/video ' + promptText, 'user-origin');
    var base = 'Rendering keyframes and blending smooth motion';
    var bot = appendPacket('JINXAI MOTION', base + '\u2026 (0.0s)', 'xeno-origin');
    bot.content.classList.add('cursor');
    var t0 = performance.now();
    var tick = setInterval(function () {
      bot.content.textContent = base + '\u2026 (' + ((performance.now() - t0) / 1000).toFixed(1) + 's)';
    }, 500);
    try {
      var sid = (typeof activeSessionId !== 'undefined') ? activeSessionId : 'main';
      var res = await fetch('/api/video', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: promptText, session_id: sid })
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Video generation failed');
      clearInterval(tick);
      bot.content.classList.remove('cursor');
      bot.content.textContent = data.frames + ' frames \u00B7 ' + data.fps + ' fps \u00B7 ' +
        ((data.elapsed_ms || 0) / 1000).toFixed(1) + 's';
      var box = document.createElement('div');
      box.className = 'packet-images';
      box.style.cssText = 'display:flex;flex-direction:column;gap:8px;width:100%';
      var v = document.createElement('img');
      v.src = data.video_data_url;
      v.alt = 'Generated motion clip';
      v.style.cssText = 'width:100%;max-height:420px;object-fit:contain;border-radius:12px';
      var dl = document.createElement('a');
      dl.href = data.video_data_url;
      dl.download = 'jinxai_motion.' + (data.format || 'webp');
      dl.textContent = '\u2B07 Save clip';
      dl.className = 'intent-pill';
      dl.style.cssText = 'align-self:flex-start;text-decoration:none';
      box.appendChild(v);
      box.appendChild(dl);
      bot.packet.appendChild(box);
      var logs = el('terminalLogs'); if (logs) logs.scrollTop = logs.scrollHeight;
    } catch (err) {
      clearInterval(tick);
      bot.content.classList.remove('cursor');
      bot.content.textContent = '[Video error: ' + err.message + ']';
    } finally {
      busy = false;
      setBusyUI(false, 'ONLINE');
    }
  };

  /* Route the composer through the chosen intent without touching the original sender */
  function install() {
    if (typeof window.sendTransmission !== 'function' || window.sendTransmission.__jxIntent) return;
    var original = window.sendTransmission;
    var wrapped = async function () {
      if (typeof busy !== 'undefined' && busy) return;
      var inp = el('userInput');
      var txt = inp ? inp.value.trim() : '';
      var hasImgs = (typeof pendingImages !== 'undefined') && pendingImages.length > 0;
      if (txt && !hasImgs && !/^\//.test(txt)) {
        if (intent === 'agentic' && typeof window.runAgentPipelineUI === 'function') {
          inp.value = ''; return window.runAgentPipelineUI('swarm', txt);
        }
        if (intent === 'engineer') {
          inp.value = '';
          appendPacket('HUMAN OPERATOR', '/engineer ' + txt, 'user-origin');
          var bot = appendPacket('PREDICTIVE ENGINEER', 'Starting continuous AST-aware Complete -> Over-Complete -> Innovate loop...', 'xeno-origin');
          try {
            var r = await fetch('/api/engineer/start', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ title: txt.slice(0, 64), goal: txt, max_cycles: 0, cycle_delay_s: 6 })
            });
            var d = await r.json();
            if (!r.ok) throw new Error(d.error || 'Failed to start engineer');
            bot.content.textContent = 'Running continuous Predictive Engineer (' + (d.active_run && d.active_run.run_id) + ') on "' + txt.slice(0, 64) + '". Cycles stream live with Brier calibration.';
            var stopBtn = document.createElement('button');
            stopBtn.className = 'intent-pill pink';
            stopBtn.textContent = 'Stop Engineer';
            stopBtn.style.marginTop = '8px';
            stopBtn.onclick = async function () {
              await fetch('/api/engineer/stop', { method: 'POST' });
              stopBtn.textContent = 'Stopped';
              stopBtn.disabled = true;
            };
            bot.packet.appendChild(stopBtn);
          } catch (e) {
            bot.content.textContent = '[Engineer error: ' + e.message + ']';
          }
          return;
        }
        if (intent === 'image') { inp.value = ''; return window.runImagine(txt); }
        if (intent === 'video') { inp.value = ''; return window.runVideo(txt); }
        if (intent === 'code') {
          var looksLikePython = /(^|\n)\s*(import |from \w+ import |def |class |print\(|for .+:|while .+:)/.test(txt);
          if (looksLikePython && typeof window.runCodeActUI === 'function') {
            inp.value = ''; return window.runCodeActUI(txt);
          }
          inp.value = '[Code] ' + txt + '\n(Reply with one runnable code block and a one-line explanation.)';
        }
      }
      return original();
    };
    wrapped.__jxIntent = true;
    window.sendTransmission = wrapped;
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install);
  else install();
})();
