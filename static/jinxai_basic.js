/* =====================================================================
   JINXAI WebUI — Expanded BASIC Intents + Contextual Options + Pro Upsells
   Intents: Chat · Agentic LLM · Code · SuperAgents · Engineer · Image · Video · Audio
   Every option is 100% backed by a live API or Pro Tier upgrade flow.
   ===================================================================== */
(function () {
  'use strict';
  var intent = 'chat';
  var subOption = {
    chat: 'auto',
    image: 'standard',
    video: 'zoom_pan',
    audio: 'speech',
    code: 'generate',
    superagent: 'verified-answer',
    engineer: 'standard',
    biobrain: 'think'
  };
  try {
    var savedSubs = JSON.parse(localStorage.getItem('jinxai_sub_opts') || '{}');
    if (savedSubs && typeof savedSubs === 'object') {
      Object.keys(savedSubs).forEach(function (k) { if (subOption[k] !== undefined) subOption[k] = savedSubs[k]; });
    }
  } catch (_) {}
  function persistSubs() { try { localStorage.setItem('jinxai_sub_opts', JSON.stringify(subOption)); } catch (_) {} }

  var activeBrainId = 'jinxai-omnirf-2b';
  try { activeBrainId = localStorage.getItem('jinxai_active_brain') || activeBrainId; } catch (_) {}
  window.getChatWebMode = function () { return subOption.chat || 'auto'; };

  var PLACEHOLDERS = {
    chat:       'Ask anything, paste a photo, or say "draw ..."',
    agentic:    'Describe a goal \u2014 a team of AI agents will plan, build and verify it',
    code:       'Describe what to build, review, refactor, or paste Python to run it',
    superagent: 'Give a complex task to a promoted JINXAI SuperAgent (4-Persona Split or G3 Ladder)',
    engineer:   'Enter a software title & goal \u2014 continuous predictive Complete \u2192 Over-Complete \u2192 Innovate',
    image:      'Describe the image you want',
    video:      'Describe the motion clip you want',
    audio:      'Enter speech text for TTS, or describe an ambient pad, beat, or sci-fi SFX',
    biobrain:   'Send a sensory stimulus to the Biologically-Wired Latent GGUF v3 Brain (or run Wake/Sleep)'
  };

  var SUB_CHIPS = {
    chat: [
      { id: 'auto',      grp: 'Web',   label: '\uD83C\uDF10 Auto-Web',          tip: 'Automatically searches web on factual/current questions or pasted URLs', pro: false },
      { id: 'on',        grp: 'Web',   label: 'Always Web',                     tip: 'Always attach live cited web sources before answering', pro: false },
      { id: 'off',       grp: 'Web',   label: 'Offline',                        tip: 'Answer strictly from local GGUF weights with zero web calls', pro: false },
      { id: 'deep',      grp: 'Web',   label: 'Deep Research',                  tip: 'Pro: 6-source deep web crawl + full-page excerpts', pro: true, feature: 'pro_deep_web' },
      { id: 'model_2b',  grp: 'Brain', label: '\u26A1 2B Fast',                 tip: 'Switch to OmniRF-2B (52 tok/s + Vision)', pro: false, modelId: 'jinxai-omnirf-2b' },
      { id: 'model_8b',  grp: 'Brain', label: '\uD83E\uDDE0 8B Smart',          tip: 'Switch to English-pruned OmniRF-8B flagship', pro: false, modelId: 'jinxai-omnirf-8b' },
      { id: 'model_cd',  grp: 'Brain', label: '\uD83D\uDCBB Coder 1.5B',        tip: 'Switch to AST & G3 Red-Proof Coder 1.5B', pro: false, modelId: 'jinxai-coder-1.5b' },
      { id: 'model_rt',  grp: 'Brain', label: '\uD83E\uDDED Router 0.5B',       tip: 'Switch to ultra-fast L0 Router 0.5B', pro: false, modelId: 'jinxai-router-0.5b' },
      { id: 'model_fp32', grp: 'Brain', label: '\uD83D\uDC8E 0.5B Pure FP32',   tip: 'Switch to unquantized IEEE-754 FP32 OmniRF 0.5B (~1.9 GB, 0 quantization loss)', pro: false, modelId: 'jinxai-omnirf-fp32' },
      { id: 'rag_files', grp: 'Tools', label: '\uD83D\uDCC1 Files / RAG',       tip: 'Browse local workspace files immediately (/rag list)', pro: false, action: 'rag_list' },
      { id: 'set_goal',  grp: 'Tools', label: '\uD83C\uDFAF Set Goal',          tip: 'Persist your active goal into 12D Omni-Awareness', pro: false, action: 'set_goal' }
    ],
    image: [
      { id: 'standard',   grp: 'Pipeline', label: '1-Step Turbo',                  tip: 'Fast local Vulkan image render via JINXAI-Art-v1', pro: false },
      { id: 'micro_16k',  grp: 'Pipeline', label: '\uD83D\uDD2C 16K VLM 2x + Render', tip: 'Run 3-pass VLM object-anchored 2x micro-detailing (16K TE) then render', pro: false },
      { id: 'micro_only', grp: 'Pipeline', label: '16K Micro-Detail Only',         tip: 'Inspect 3-pass 16K object micro-detailing & embedding delta without rendering', pro: false },
      { id: 'micro_4p',   grp: 'Pipeline', label: '16K 4-Pass (16x)',              tip: 'Pro: 4-pass 16x VLM hyper-micro-detailing up to 16,384 tokens + render', pro: true, feature: 'pro_16k_vlm_4pass' }
    ],
    video: [
      { id: 'zoom_pan',   grp: 'Camera', label: 'Zoom & Pan (10fps)', tip: 'Smooth cinematic zoom & pan motion clip', pro: false },
      { id: 'orbit',      grp: 'Camera', label: 'Orbit Drift',        tip: 'Orbital drift camera motion across keyframes', pro: false },
      { id: 'storyboard', grp: 'Camera', label: 'Storyboard',         tip: 'Multi-beat storyboard transition clip', pro: false },
      { id: 'cinema_pro', grp: 'Camera', label: 'Cinema HD 24fps',    tip: 'Pro: 512p 24fps 6-keyframe cinema motion', pro: true, feature: 'pro_video_cinema' }
    ],
    audio: [
      { id: 'speech',     grp: 'Synth', label: 'Voice TTS',          tip: 'Speak your prompt into a playable WAV using Windows SAPI', pro: false },
      { id: 'ambient',    grp: 'Synth', label: 'Ambient Pad',        tip: 'Synthesize a lush harmonic ambient soundscape (WAV)', pro: false },
      { id: 'beat',       grp: 'Synth', label: 'Synth Beat',         tip: 'Synthesize a 120 BPM arpeggiated beat loop (WAV)', pro: false },
      { id: 'sfx',        grp: 'Synth', label: 'Sci-Fi SFX',         tip: 'Generate procedural sci-fi sweep & shimmer SFX (WAV)', pro: false },
      { id: 'master_pro', grp: 'Synth', label: '48kHz Stereo Master', tip: 'Pro: 48kHz stereo mastering & extended duration', pro: true, feature: 'pro_audio_studio' }
    ],
    code: [
      { id: 'generate',  grp: 'Mode',  label: 'Generate & Run',            tip: 'Write runnable code or execute pasted Python in sandbox', pro: false },
      { id: 'review',    grp: 'Mode',  label: 'Code Review',               tip: 'Find bugs, edge cases, and concrete fixes', pro: false },
      { id: 'refactor',  grp: 'Mode',  label: 'Refactor',                  tip: 'Cleanly refactor for readability and speed', pro: false },
      { id: 'tests',     grp: 'Mode',  label: 'Unit Tests',                tip: 'Generate focused pytest/unittest edge-case suite', pro: false },
      { id: 'audit_pro', grp: 'Mode',  label: 'AST Security Audit',        tip: 'Pro: Deep AST security & threat-model audit', pro: true, feature: 'pro_code_suite' },
      { id: 'self_prog', grp: 'Tools', label: '\uD83E\uDDEC Self-Program', tip: 'Forge & py_compile a verified Python skill into jinxai_data/self_skills/', pro: false },
      { id: 'evolve_pro', grp: 'Tools', label: 'Auto-Evolve Tool',         tip: 'Pro: Chain G3 Code Genius Ladder + verified Self-Program Forge', pro: true, feature: 'pro_self_evolving_agent' },
      { id: 'rag_idx',   grp: 'Tools', label: '\uD83D\uDD04 Index Files',  tip: 'Refresh the SQLite FTS5 cAST index across the workspace', pro: false, action: 'rag_index' }
    ],
    superagent: [
      { id: 'verified-answer',    grp: 'Agent', label: 'Verified-Answer (4P)', tip: '4-Persona Split: Planner -> Extractor -> Verifier -> Synthesizer', pro: false },
      { id: 'code-genius-ladder', grp: 'Agent', label: 'Code Ladder (G3)',     tip: '5-Gate Engineering: Brainstorm -> Blueprint -> G3 Red-Proof -> Develop -> Deploy', pro: false },
      { id: 'code-auditor',       grp: 'Agent', label: 'AST Auditor',          tip: 'Static Scan -> Threat Model -> Refactor -> Regression Tests', pro: false },
      { id: 'hyper-council',      grp: 'Agent', label: 'HyperAgent Council',   tip: 'Pro: Multi-SuperAgent depth-2 parallel composition + consensus', pro: true, feature: 'pro_superagent_council' }
    ],
    engineer: [
      { id: 'standard',     grp: 'Loop', label: 'Continuous Cycles',  tip: 'AST-aware Complete -> Over-Complete -> Innovate background loop', pro: false },
      { id: 'infinite_pro', grp: 'Loop', label: 'Uncapped Pro Swarm', tip: 'Pro: Unlimited autonomous engineering cycles', pro: true, feature: 'pro_code_suite' }
    ],
    biobrain: [
      { id: 'think',    grp: 'Cycle', label: 'RF-Sensory Think',       tip: 'Encode prompt + live RF into Bio-Latent Brain sensory manifold', pro: false },
      { id: 'wake',     grp: 'Cycle', label: 'Wake (15 ticks)',        tip: 'Run 15 online predictive-coding + 3-factor local plasticity ticks', pro: false },
      { id: 'sleep',    grp: 'Cycle', label: 'Sleep GGUF Skill',       tip: 'Replay hippocampus & distill a permanent ttl=0 GGUF v3 Q4_0 skill', pro: false },
      { id: 'bitwise',   grp: 'Cycle',   label: '\u26A1 Bitwise (0-Mul)', tip: 'Run multiplication-free XNOR-popcount + PoT shift + LSH-SDM step', pro: false },
      { id: 'plug_pot',  grp: 'Plugins', label: 'PoT Transcoder',         tip: 'Plugin: Re-quantize GGUF into Ternary + Power-of-Two .jinxpot binary', pro: false },
      { id: 'plug_lut',  grp: 'Plugins', label: 'T-MAC LUT / WGSL',       tip: 'Plugin: Compile 4-bit T-MAC Lookup Tables + Vulkan/WGSL megakernels', pro: false },
      { id: 'plug_ssm',  grp: 'Plugins', label: 'SSM Fast-Weight',        tip: 'Plugin: Stream tokens through fixed-size Q12 state (0 KV cache growth)', pro: false },
      { id: 'plug_sdm',  grp: 'Plugins', label: 'LSH-SDM Bench',          tip: 'Plugin: Benchmark O(K*d) LSH XNOR-Popcount recall vs O(P^2)', pro: false },
      { id: 'wake_pro',  grp: 'Cycle',   label: 'Deep Plasticity (60t)',  tip: 'Pro: Extended 60-tick plasticity burst', pro: true, feature: 'pro_bio_brain_deep' },
      { id: 'sleep_pro', grp: 'Cycle', label: 'Overnight Sleep (5x)',  tip: 'Pro: Automated multi-cycle hippocampal GGUF skill distillation', pro: true, feature: 'pro_sleep_distill_auto' }
    ]
  };

  function el(id) { return document.getElementById(id); }
  function isPro() { return window.jinxaiPro && window.jinxaiPro.isPro(); }

  function renderSubBar() {
    var bar = el('jxSubBar');
    if (!bar) {
      var intentBar = el('basicIntentBar');
      if (!intentBar || !intentBar.parentNode) return;
      bar = document.createElement('div');
      bar.id = 'jxSubBar';
      bar.className = 'jx-subbar basic-only';
      intentBar.parentNode.insertBefore(bar, intentBar.nextSibling);
    }
    var list = SUB_CHIPS[intent];
    if (!list) { bar.style.display = 'none'; bar.innerHTML = ''; return; }
    bar.style.display = 'flex';
    bar.innerHTML = '';
    var groups = {};
    var groupOrder = [];
    list.forEach(function (chip) {
      var gName = chip.grp || 'Options';
      if (!groups[gName]) { groups[gName] = []; groupOrder.push(gName); }
      groups[gName].push(chip);
    });
    groupOrder.forEach(function (gName) {
      var wrap = document.createElement('div');
      wrap.className = 'jx-subgrp';
      var lbl = document.createElement('span');
      lbl.className = 'jx-sublbl';
      lbl.textContent = gName;
      wrap.appendChild(lbl);
      groups[gName].forEach(function (chip) {
        var b = document.createElement('button');
        b.type = 'button';
        if (chip.tip) b.title = chip.tip;
        var isAct = chip.modelId ? (activeBrainId === chip.modelId) : (subOption[intent] === chip.id);
        b.className = 'jx-subchip' + (chip.pro ? ' pro' : '') + (isAct ? ' active' : '');
        b.innerHTML = chip.label + (chip.pro ? ' <span class="jx-pro-tag">' + (isPro() ? 'PRO \u2713' : 'PRO') + '</span>' : '');
        b.onclick = async function () {
          if (chip.pro && !isPro()) {
            if (window.jinxaiPro) window.jinxaiPro.openModal(chip.feature);
            return;
          }
          if (chip.action === 'rag_list') {
            if (typeof window.searchWorkspaceRag === 'function') window.searchWorkspaceRag('list');
            return;
          }
          if (chip.action === 'rag_index') {
            if (typeof window.searchWorkspaceRag === 'function') window.searchWorkspaceRag('index');
            return;
          }
          if (chip.action === 'set_goal') {
            var g = window.prompt('Set active session goal for 12D Omni-Awareness:');
            if (g && g.trim()) {
              var gr = await fetch('/api/awareness/goal', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: (typeof activeSessionId !== 'undefined' ? activeSessionId : 'main'), goal: g.trim() })
              });
              var gd = await gr.json();
              appendPacket('12D OMNI-AWARENESS', 'Active goal updated: ' + (gd.goal || g.trim()), 'xeno-origin');
            }
            return;
          }
          if (chip.modelId) {
            var prev = activeBrainId;
            activeBrainId = chip.modelId;
            renderSubBar();
            try {
              var r = await fetch('/api/profile', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id: chip.modelId, profile_id: chip.modelId })
              });
              var d = await r.json().catch(function () { return {}; });
              if (r.ok) {
                activeBrainId = (d.active_profile && d.active_profile.id) || chip.modelId;
                try { localStorage.setItem('jinxai_active_brain', activeBrainId); } catch (_) {}
                var psel = el('profileSel');
                if (psel) psel.value = activeBrainId;
              } else {
                activeBrainId = prev;
                if (typeof appendPacket === 'function') appendPacket('MODEL SWITCH', '[Could not activate ' + chip.label + ': ' + (d.error || 'HTTP ' + r.status) + ']', 'xeno-origin');
              }
            } catch (err) {
              activeBrainId = prev;
              if (typeof appendPacket === 'function') appendPacket('MODEL SWITCH', '[Error: ' + err.message + ']', 'xeno-origin');
            }
            renderSubBar();
            return;
          }
          subOption[intent] = chip.id;
          persistSubs();
          renderSubBar();
        };
        wrap.appendChild(b);
      });
      bar.appendChild(wrap);
    });
  }

  window.setBasicIntent = function (name, focus) {
    // Always close overlay modals so the main composer & #userInput are immediately visible
    ['agenticSwarmModal', 'platformHubModal'].forEach(function (mid) {
      var m = el(mid);
      if (m) m.style.display = 'none';
    });
    ['jxWsModal', 'jxProModal'].forEach(function (mid) {
      var m = el(mid);
      if (m) m.remove();
    });
    if (!PLACEHOLDERS[name]) name = 'chat';
    intent = name;
    ['chat', 'agentic', 'code', 'superagent', 'engineer', 'image', 'video', 'audio', 'biobrain'].forEach(function (k) {
      var p = el('intPill-' + k);
      if (p) p.classList.toggle('active', k === name);
    });
    var inp = el('userInput');
    if (inp) {
      inp.placeholder = PLACEHOLDERS[name];
      if (focus) {
        try { inp.scrollIntoView({ block: 'nearest' }); } catch (_) {}
        inp.focus();
      }
    }
    renderSubBar();
    if (typeof window.toggleBasicDeepSolve === 'function') {
      try { window.toggleBasicDeepSolve(false); } catch (_) {}
    }
  };
  window.getBasicIntent = function () { return intent; };

  function setBusyUI(on, label) {
    ['sendBtn', 'imagineBtn'].forEach(function (id) { var b = el(id); if (b) b.disabled = !!on; });
    var st = el('streamState'); if (st) st.textContent = label || 'ONLINE';
  }

  window.runVideo = async function (promptText) {
    if (typeof busy !== 'undefined' && busy) return;
    if (!promptText) return;
    var mode = subOption.video || 'zoom_pan';
    var isCinemaPro = (mode === 'cinema_pro');
    busy = true;
    setBusyUI(true, isCinemaPro ? 'RENDERING CINEMA HD...' : 'RENDERING MOTION...');
    appendPacket('HUMAN OPERATOR', '/video ' + promptText, 'user-origin');
    var bot = appendPacket('JINXAI MOTION', 'Rendering keyframes and blending smooth motion\u2026', 'xeno-origin');
    bot.content.classList.add('cursor');
    try {
      var res = await fetch('/api/video', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: promptText, style: mode, quality: isCinemaPro ? 'pro' : 'standard' })
      });
      var data = await res.json();
      if (res.status === 402 && data.requires_pro) {
        bot.content.classList.remove('cursor');
        bot.content.textContent = data.error;
        if (window.jinxaiPro) window.jinxaiPro.openModal(data.pro_feature_id);
        return;
      }
      if (!res.ok) throw new Error(data.error || 'Video generation failed');
      bot.content.classList.remove('cursor');
      bot.content.textContent = data.frames + ' frames \u00B7 ' + data.fps + ' fps \u00B7 ' + ((data.elapsed_ms || 0) / 1000).toFixed(1) + 's';
      var box = document.createElement('div');
      box.className = 'packet-images';
      box.style.cssText = 'display:flex;flex-direction:column;gap:8px;width:100%';
      var v = document.createElement('img');
      v.src = data.video_data_url; v.alt = 'Generated motion clip';
      v.style.cssText = 'width:100%;max-height:420px;object-fit:contain;border-radius:14px';
      var dl = document.createElement('a');
      dl.href = data.video_data_url; dl.download = 'jinxai_motion.' + (data.format || 'webp');
      dl.textContent = '\u2B07 Save clip'; dl.className = 'intent-pill';
      dl.style.cssText = 'align-self:flex-start;text-decoration:none';
      box.appendChild(v); box.appendChild(dl); bot.packet.appendChild(box);
    } catch (err) {
      bot.content.classList.remove('cursor');
      bot.content.textContent = '[Video error: ' + err.message + ']';
    } finally {
      busy = false; setBusyUI(false, 'ONLINE');
    }
  };

  window.runAudio = async function (promptText) {
    if (typeof busy !== 'undefined' && busy) return;
    if (!promptText) return;
    var mode = subOption.audio || 'speech';
    var proMaster = (mode === 'master_pro');
    busy = true;
    setBusyUI(true, 'SYNTHESIZING AUDIO...');
    appendPacket('HUMAN OPERATOR', '/audio [' + mode + '] ' + promptText, 'user-origin');
    var bot = appendPacket('JINXAI AUDIO STUDIO', 'Generating playable WAV audio\u2026', 'xeno-origin');
    try {
      var res = await fetch('/api/audio', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: promptText,
          mode: proMaster ? 'ambient' : mode,
          duration_s: proMaster ? 8.0 : 4.0,
          quality: proMaster ? 'pro' : 'standard'
        })
      });
      var data = await res.json();
      if (res.status === 402 && data.requires_pro) {
        bot.content.textContent = data.error;
        if (window.jinxaiPro) window.jinxaiPro.openModal(data.pro_feature_id);
        return;
      }
      if (!res.ok) throw new Error(data.error || 'Audio generation failed');
      bot.content.textContent = data.engine + ' \u00B7 ' + data.sample_rate + ' Hz \u00B7 ' + data.duration_s + 's \u00B7 ' + data.size_kb + ' KB';
      var card = document.createElement('div');
      card.className = 'jx-audio-card';
      var aud = document.createElement('audio');
      aud.controls = true; aud.src = data.audio_data_url;
      var dl = document.createElement('a');
      dl.href = data.audio_data_url; dl.download = data.filename || 'jinxai_audio.wav';
      dl.textContent = '\u2B07 Download WAV'; dl.className = 'intent-pill';
      dl.style.cssText = 'align-self:flex-start;text-decoration:none';
      card.appendChild(aud); card.appendChild(dl); bot.packet.appendChild(card);
    } catch (err) {
      bot.content.textContent = '[Audio error: ' + err.message + ']';
    } finally {
      busy = false; setBusyUI(false, 'ONLINE');
    }
  };

  window.runSuperAgent = async function (taskText) {
    if (typeof busy !== 'undefined' && busy) return;
    if (!taskText) return;
    var agentId = subOption.superagent || 'verified-answer';
    busy = true;
    setBusyUI(true, 'RUNNING SUPERAGENT...');
    appendPacket('HUMAN OPERATOR', '/superagent [' + agentId + '] ' + taskText, 'user-origin');
    var bot = appendPacket('JINXAI SUPERAGENT', 'Executing multi-stage pipeline (' + agentId + ')\u2026', 'xeno-origin');
    bot.content.classList.add('cursor');
    try {
      var res = await fetch('/api/superagents/run', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ agent_id: agentId, task: taskText })
      });
      var data = await res.json();
      bot.content.classList.remove('cursor');
      if (res.status === 402 && data.requires_pro) {
        bot.content.textContent = data.error;
        if (window.jinxaiPro) window.jinxaiPro.openModal(data.pro_feature_id);
        return;
      }
      if (!res.ok) throw new Error(data.error || 'SuperAgent run failed');
      bot.content.textContent = data.output || '(empty output)';
      if (Array.isArray(data.trace) && data.trace.length) {
        var list = document.createElement('div');
        list.className = 'jx-trace-list';
        data.trace.forEach(function (st) {
          var item = document.createElement('div');
          item.className = 'jx-trace-step';
          item.innerHTML = '<b>' + st.stage + '</b><br>' + String(st.output || '').slice(0, 320).replace(/</g, '&lt;');
          list.appendChild(item);
        });
        bot.packet.appendChild(list);
      }
    } catch (err) {
      bot.content.classList.remove('cursor');
      bot.content.textContent = '[SuperAgent error: ' + err.message + ']';
    } finally {
      busy = false; setBusyUI(false, 'ONLINE');
    }
  };

  window.runBioBrain = async function (promptText) {
    if (typeof busy !== 'undefined' && busy) return;
    var mode = subOption.biobrain || 'think';
    busy = true;
    setBusyUI(true, 'BIO-LATENT BRAIN...');
    appendPacket('HUMAN OPERATOR', '/biobrain [' + mode + '] ' + (promptText || '(autonomous cycle)'), 'user-origin');
    var bot = appendPacket('JINXAI BIO-LATENT BRAIN (GGUF v3 Q4_0)', 'Running biological cycle\u2026', 'xeno-origin');
    try {
      var url = '/api/bio-brain/think';
      var payload = { prompt: promptText || 'sensory pulse', ticks: 6, use_rf: true };
      if (mode === 'wake') { url = '/api/bio-brain/wake'; payload = { steps: 15, use_rf: true }; }
      else if (mode === 'wake_pro') { url = '/api/bio-brain/wake'; payload = { steps: 60, use_rf: true }; }
      else if (mode === 'sleep') { url = '/api/bio-brain/sleep'; payload = { replay_steps: 35 }; }
      else if (mode === 'sleep_pro') { url = '/api/bio-brain/sleep'; payload = { replay_steps: 120 }; }
      else if (mode === 'bitwise') { url = '/api/bitwise/run'; payload = { prompt: promptText || 'bitwise associative reflection', store_in_sdm: true }; }
      else if (mode === 'plug_pot') { url = '/api/bitwise/plugins/run'; payload = { plugin_id: 'gguf_pot_transcoder', prompt: promptText }; }
      else if (mode === 'plug_lut') { url = '/api/bitwise/plugins/run'; payload = { plugin_id: 'tmac_lut_compiler', prompt: promptText }; }
      else if (mode === 'plug_ssm') { url = '/api/bitwise/plugins/run'; payload = { plugin_id: 'ssm_fastweight_bridge', prompt: promptText }; }
      else if (mode === 'plug_sdm') { url = '/api/bitwise/plugins/run'; payload = { plugin_id: 'lsh_hopfield_sdm', prompt: promptText }; }
      var res = await fetch(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      var d = await res.json();
      if (res.status === 402 && d.requires_pro) {
        bot.content.textContent = d.error;
        if (window.jinxaiPro) window.jinxaiPro.openModal(d.pro_feature_id);
        return;
      }
      if (!res.ok) throw new Error(d.error || 'Bio-Brain call failed');
      if (d.plugin) {
        bot.content.textContent = 'BITWISE PLUGIN [' + d.plugin + '] \u00B7 ' + JSON.stringify(d);
      } else if (d.float_multiplies_in_kernel === 0 && d.ops) {
        var m = d.metrics || {};
        bot.content.textContent = 'BITWISE ASSOCIATIVE GGUF (0 Float Muls) \u00B7 source=' + d.source_gguf +
          ' \u00B7 XNOR-popcount=' + d.ops.xnor_popcount_words + 'w \u00B7 PoT shifts=' + d.ops.pot_bit_shifts +
          ' \u00B7 T-MAC LUT=' + d.ops.tmac_lut_lookups + ' \u00B7 LSH bucket #' + d.ops.lsh_bucket_id +
          ' (K=' + d.ops.sdm_probed_k + ' probed) \u00B7 cosine vs FP32=' + m.cosine_fidelity_vs_fp32 +
          ' \u00B7 state_rms=' + m.state_rms_q12 + ' \u00B7 ' + m.elapsed_ms + 'ms';
      } else if (d.consolidated_skill) {
        var sk = d.consolidated_skill;
        bot.content.textContent = 'SLEEP CONSOLIDATION COMPLETE \u00B7 Distilled permanent GGUF v3 Q4_0 skill: ' +
          sk.filename + ' (' + sk.size_bytes + ' bytes, ' + sk.segment_id + ') from ' + sk.replayed_episodes +
          ' hippocampal episodes in ' + sk.elapsed_ms + 'ms. Active GGUFs: ' + d.active_gguf_count + '.';
      } else if (d.run) {
        var r = d.run;
        bot.content.textContent = 'WAKE CYCLE (' + r.steps + ' ticks) \u00B7 surprise ' + r.start_surprise + ' \u2192 ' +
          r.end_surprise + ' \u00B7 avg_reward=' + r.avg_reward + ' \u00B7 active GGUFs=' + d.active_gguf_count +
          ' \u00B7 hippocampus=' + d.hippocampus_episodes + ' \u00B7 winners=' + (d.last_winners || []).join(', ');
      } else if (d.thought) {
        var th = d.thought;
        bot.content.textContent = 'RF-SENSORY THINK (' + th.ticks + ' ticks) \u00B7 surprise=' + th.final_surprise +
          ' \u00B7 reward=' + th.avg_reward + ' \u00B7 action_rms=' + th.action_bus_rms +
          ' \u00B7 winners=[' + (th.winning_gguf_segments || []).join(', ') + '] \u00B7 latent_z=' +
          JSON.stringify(th.latent_z_preview);
      }
    } catch (err) {
      bot.content.textContent = '[Bio-Brain error: ' + err.message + ']';
    } finally {
      busy = false; setBusyUI(false, 'ONLINE');
    }
  };

  window.basicHyperVideo = function () {
    var inp = el('userInput');
    var txt = inp ? inp.value.trim() : '';
    if (inp) inp.value = '';
    window.runVideo(txt || 'slow cinematic drift through a bioluminescent obsidian glass studio');
  };

  function syncActiveBrainFromServer() {
    fetch('/api/info').then(function (r) { return r.ok ? r.json() : null; }).then(function (info) {
      if (info && info.active_profile && info.active_profile.id) {
        activeBrainId = info.active_profile.id;
        try { localStorage.setItem('jinxai_active_brain', activeBrainId); } catch (_) {}
        renderSubBar();
      }
    }).catch(function () {});
  }

  function install() {
    document.addEventListener('jx-pro-change', renderSubBar);
    renderSubBar();
    syncActiveBrainFromServer();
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
        if (intent === 'superagent') { inp.value = ''; return window.runSuperAgent(txt); }
        if (intent === 'biobrain') { inp.value = ''; return window.runBioBrain(txt); }
        if (intent === 'audio') { inp.value = ''; return window.runAudio(txt); }
        if (intent === 'image') {
          inp.value = '';
          if (subOption.image === 'micro_16k' || subOption.image === 'micro_only' || subOption.image === 'micro_4p') {
            var renderAfter = (subOption.image !== 'micro_only');
            var passCount = (subOption.image === 'micro_4p') ? 4 : 3;
            appendPacket('HUMAN OPERATOR', '/te-16k-micro ' + txt, 'user-origin');
            var tb = appendPacket('JINXAI TE-v2-16K VLM MICRO-DETAILER', 'Running ' + passCount + ' iterative 2x object-anchored micro-detailing passes (16K encoder)\u2026', 'xeno-origin');
            try {
              var tr = await fetch('/api/te/detail', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: txt, passes: passCount, use_vlm: true })
              });
              var td = await tr.json();
              if (!tr.ok) throw new Error(td.error || 'TE-16K error');
              tb.content.textContent = td.detail_multiplier_final + ' micro-detail across [' +
                (td.anchored_objects || []).join(', ') + '] \u00B7 ' + td.base_tokens + ' \u2192 ' +
                td.final_tokens + ' / 16,384 tokens (' + td.chunks_encoded + ' chunks)' +
                (renderAfter ? ' \u00B7 rendering image\u2026' : '\n\n' + td.detailed_prompt);
              if (renderAfter) return window.runImagine(td.detailed_prompt);
              return;
            } catch (err) {
              tb.content.textContent = '[TE-16K error: ' + err.message + ']';
              return;
            }
          }
          return window.runImagine(txt);
        }
        if (intent === 'video') { inp.value = ''; return window.runVideo(txt); }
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
            bot.content.textContent = 'Running Predictive Engineer (' + (d.active_run && d.active_run.run_id) + ') on "' + txt.slice(0, 64) + '".';
            var stopBtn = document.createElement('button');
            stopBtn.className = 'intent-pill pink'; stopBtn.textContent = 'Stop Engineer'; stopBtn.style.marginTop = '8px';
            stopBtn.onclick = async function () {
              await fetch('/api/engineer/stop', { method: 'POST' });
              stopBtn.textContent = 'Stopped'; stopBtn.disabled = true;
            };
            bot.packet.appendChild(stopBtn);
          } catch (e) { bot.content.textContent = '[Engineer error: ' + e.message + ']'; }
          return;
        }
        if (intent === 'code') {
          var cm = subOption.code || 'generate';
          if (cm === 'self_prog') {
            inp.value = '';
            var nm = 'skill_' + Date.now().toString().slice(-4);
            var spBot = appendPacket('JINXAI SELF-PROGRAMMING FORGE', 'Verifying AST + py_compile for self-skill\u2026', 'xeno-origin');
            var sr = await fetch('/api/awareness/self-program', {
              method: 'POST', headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ name: nm, description: 'User-requested self-programmed skill', code: txt })
            });
            var sd = await sr.json();
            spBot.content.textContent = sd.ok
              ? 'Forged & verified self-skill: ' + sd.skill_name + '.py (' + sd.bytes + ' B, functions=' + JSON.stringify(sd.functions) + ')'
              : '[Self-Program refused: ' + sd.error + ']';
            return;
          }
          if (cm === 'evolve_pro') {
            inp.value = '';
            subOption.superagent = 'code-genius-ladder';
            return window.runSuperAgent('Design, test with G3 Red-Proof, and output a self-programmable Python skill for: ' + txt);
          }
          if (cm === 'audit_pro') {
            inp.value = '';
            subOption.superagent = 'code-auditor';
            return window.runSuperAgent(txt);
          }
          var looksLikePython = /(^|\n)\s*(import |from \w+ import |def |class |print\(|for .+:|while .+:)/.test(txt);
          if (cm === 'generate' && looksLikePython && typeof window.runCodeActUI === 'function') {
            inp.value = ''; return window.runCodeActUI(txt);
          }
          var prefix = cm === 'review' ? '[Code Review] Identify bugs, edge cases, and fixes:\n'
            : cm === 'refactor' ? '[Code Refactor] Cleanly refactor for clarity and performance:\n'
            : cm === 'tests' ? '[Unit Tests] Write focused pytest/unittest cases with edge cases:\n'
            : '[Code] Reply with one runnable code block and a one-line explanation:\n';
          inp.value = prefix + txt;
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
