/* Jarvis Home screen. Loaded after the page's own script, so it can use and extend its functions. */
'use strict';
(function () {
  const $ = (s) => document.querySelector(s);
  const PREFS_KEY = 'jarvis_prefs';
  const KEY_KEY = 'jarvis_key';
  let prefs = Object.assign({ speak: true, city: '', lat: null, lon: null, lastOpen: 0 },
    safeJson(localStorage.getItem(PREFS_KEY)));
  function safeJson(s) { try { return JSON.parse(s) || {}; } catch (e) { return {}; } }
  function savePrefs() { try { localStorage.setItem(PREFS_KEY, JSON.stringify(prefs)); } catch (e) { /* private mode */ } }
  const lsGet = (k) => { try { return localStorage.getItem(k) || ''; } catch (e) { return ''; } };
  const esc = (s) => String(s == null ? '' : s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  let awake = false, listening = false, voiceInitiated = false, currentView = 'home';

  function toast(text, ms) {
    const el = document.createElement('div');
    el.className = 'toast';
    el.textContent = text;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), ms || 3500);
  }

  // ---------- the orb ----------
  const Orb = (function () {
    const canvas = $('#orbCanvas');
    const ctx = canvas.getContext('2d');
    const palettes = { idle: [0, 180, 216], listening: [90, 225, 255], thinking: [255, 184, 0], speaking: [0, 255, 150] };
    let state = 'idle', color = palettes.idle.slice(), amp = 0.15, bump = 0, size = 0, dpr = 1, last = 0;
    const reduced = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;
    const particles = Array.from({ length: 44 }, (_, i) => ({ a: (i / 44) * Math.PI * 2, r: 1.55 + Math.random() * 0.5,
      s: (Math.random() * 0.5 + 0.2) * (Math.random() < 0.5 ? -1 : 1), z: Math.random() * 1.6 + 0.6 }));
    const ripples = [];
    let nextRipple = 0;

    function resize() {
      size = canvas.clientWidth || 280;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = canvas.height = Math.round(size * dpr);
    }
    function noise(t) { return 0.5 + 0.5 * Math.sin(t * 7.1) * Math.sin(t * 3.3 + 1.2) + 0.15 * Math.sin(t * 13.7); }
    function rgba(c, a) { return `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`; }

    function frame(ts) {
      requestAnimationFrame(frame);
      if (reduced && ts - last < 100) return;
      last = ts;
      const t = ts / 1000;
      const goal = palettes[state];
      for (let i = 0; i < 3; i++) color[i] += (goal[i] - color[i]) * 0.08;
      let target = 0.14 + 0.05 * Math.sin(t * 1.3);
      if (state === 'listening') target = 0.3 + 0.45 * noise(t);
      if (state === 'thinking') target = 0.28 + 0.06 * Math.sin(t * 5);
      if (state === 'speaking') target = 0.25 + 0.3 * noise(t * 1.4) + bump;
      bump *= 0.9;
      amp += (target - amp) * 0.14;

      const w = canvas.width, cx = w / 2, cy = w / 2, R = w * 0.2 * (1 + amp * 0.22);
      ctx.clearRect(0, 0, w, w);

      const glow = ctx.createRadialGradient(cx, cy, R * 0.4, cx, cy, R * 2.45);
      glow.addColorStop(0, rgba(color, 0.42 + amp * 0.35));
      glow.addColorStop(0.45, rgba(color, 0.1 + amp * 0.1));
      glow.addColorStop(1, rgba(color, 0));
      ctx.fillStyle = glow; ctx.beginPath(); ctx.arc(cx, cy, R * 2.45, 0, 7); ctx.fill();

      if (state === 'listening' && t > nextRipple) { ripples.push(t); nextRipple = t + 0.75; }
      for (let i = ripples.length - 1; i >= 0; i--) {
        const age = t - ripples[i];
        if (age > 1.6) { ripples.splice(i, 1); continue; }
        ctx.strokeStyle = rgba(color, 0.5 * (1 - age / 1.6)); ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.arc(cx, cy, R * (1.2 + age * 0.95), 0, 7); ctx.stroke();
      }

      const spin = state === 'thinking' ? 2.6 : state === 'listening' ? 0.9 : 0.35;
      for (let i = 0; i < 3; i++) {
        const rr = R * (1.28 + i * 0.24 + amp * 0.05);
        ctx.strokeStyle = rgba(color, 0.55 - i * 0.12);
        ctx.lineWidth = (2.4 - i * 0.5) * dpr;
        ctx.setLineDash([rr * (0.5 + i * 0.35), rr * (0.35 + i * 0.2)]);
        ctx.lineDashOffset = -t * spin * rr * (i % 2 ? -0.6 : 0.6);
        ctx.beginPath(); ctx.arc(cx, cy, rr, 0, 7); ctx.stroke();
      }
      ctx.setLineDash([]);

      for (const p of particles) {
        p.a += p.s * 0.004 * (state === 'thinking' ? 4 : 1);
        const rr = R * (p.r + amp * 0.25 + 0.05 * Math.sin(t * 2 + p.a * 3));
        ctx.fillStyle = rgba(color, 0.25 + amp * 0.5);
        ctx.beginPath(); ctx.arc(cx + Math.cos(p.a) * rr, cy + Math.sin(p.a) * rr, p.z * dpr, 0, 7); ctx.fill();
      }

      const core = ctx.createRadialGradient(cx - R * 0.35, cy - R * 0.4, R * 0.05, cx, cy, R);
      core.addColorStop(0, 'rgba(255,255,255,0.95)');
      core.addColorStop(0.25, rgba(color.map((c) => c + (255 - c) * 0.45), 0.95));
      core.addColorStop(0.7, rgba(color, 0.95));
      core.addColorStop(1, rgba(color.map((c) => c * 0.35), 1));
      ctx.fillStyle = core; ctx.beginPath(); ctx.arc(cx, cy, R, 0, 7); ctx.fill();
      ctx.strokeStyle = rgba(color, 0.9); ctx.lineWidth = 2 * dpr; ctx.stroke();
    }
    window.addEventListener('resize', resize);
    resize();
    requestAnimationFrame(frame);
    return {
      resize, get state() { return state; },
      setState(s) { state = palettes[s] ? s : 'idle'; canvas.dataset.state = state; },
      bump(v) { bump = Math.max(bump, v || 0.35); },
    };
  })();

  // ---------- sound: a synthesized power-up (original, not from any film) and optional music of your own ----------
  const Sound = (function () {
    let ctx = null;
    function ensure() {
      if (!ctx) { const AC = window.AudioContext || window.webkitAudioContext; if (!AC) return null; ctx = new AC(); }
      if (ctx.state === 'suspended') ctx.resume();
      return ctx;
    }
    function note(c, out, freq, start, dur, gain, type) {
      const o = c.createOscillator(), g = c.createGain();
      o.type = type || 'sine'; o.frequency.value = freq;
      g.gain.setValueAtTime(0.0001, start);
      g.gain.exponentialRampToValueAtTime(gain, start + 0.015);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur);
      o.connect(g); g.connect(out); o.start(start); o.stop(start + dur + 0.05);
    }
    function master(c, level) {
      const m = c.createGain(); m.gain.value = level;
      const comp = c.createDynamicsCompressor(); m.connect(comp); comp.connect(c.destination);
      return m;
    }
    return {
      unlock() { ensure(); },
      boot() {
        const c = ensure(); if (!c) return 0;
        const t0 = c.currentTime + 0.05, out = master(c, 0.5);
        // low thump
        const th = c.createOscillator(), tg = c.createGain();
        th.frequency.setValueAtTime(110, t0); th.frequency.exponentialRampToValueAtTime(38, t0 + 0.6);
        tg.gain.setValueAtTime(0.9, t0); tg.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.7);
        th.connect(tg); tg.connect(out); th.start(t0); th.stop(t0 + 0.8);
        // rising power sweep
        const sw = c.createOscillator(), sf = c.createBiquadFilter(), sg = c.createGain();
        sw.type = 'sawtooth'; sw.frequency.setValueAtTime(60, t0 + 0.2); sw.frequency.exponentialRampToValueAtTime(520, t0 + 1.7);
        sf.type = 'lowpass'; sf.frequency.setValueAtTime(180, t0 + 0.2); sf.frequency.exponentialRampToValueAtTime(5200, t0 + 1.7);
        sg.gain.setValueAtTime(0.0001, t0 + 0.2); sg.gain.exponentialRampToValueAtTime(0.28, t0 + 1.5); sg.gain.exponentialRampToValueAtTime(0.0001, t0 + 2.0);
        sw.connect(sf); sf.connect(sg); sg.connect(out); sw.start(t0 + 0.2); sw.stop(t0 + 2.1);
        // bright arpeggio, like systems coming online
        [440, 554.37, 659.25, 880, 1108.73, 1318.51].forEach((f, i) => {
          note(c, out, f, t0 + 1.55 + i * 0.11, 1.1, 0.16, 'sine');
          note(c, out, f * 2, t0 + 1.55 + i * 0.11, 0.7, 0.05, 'triangle');
        });
        // warm pad underneath that fades away
        [110, 164.81, 220, 329.63, 493.88].forEach((f, i) => {
          const o = c.createOscillator(), g = c.createGain(), d = c.createOscillator();
          o.type = 'triangle'; o.frequency.value = f; d.frequency.value = 0.3 + i * 0.07;
          const lfo = c.createGain(); lfo.gain.value = 1.2; d.connect(lfo); lfo.connect(o.detune);
          g.gain.setValueAtTime(0.0001, t0 + 1.0); g.gain.exponentialRampToValueAtTime(0.06, t0 + 2.6);
          g.gain.exponentialRampToValueAtTime(0.0001, t0 + 7.5);
          o.connect(g); g.connect(out); o.start(t0 + 1.0); o.stop(t0 + 7.6); d.start(t0); d.stop(t0 + 7.6);
        });
        return 7;
      },
      chime() {
        const c = ensure(); if (!c) return;
        const t0 = c.currentTime + 0.02, out = master(c, 0.4);
        note(c, out, 880, t0, 0.5, 0.2); note(c, out, 1318.51, t0 + 0.14, 0.8, 0.18);
      },
    };
  })();

  // Music you choose is kept on this phone only (IndexedDB) and plays as the intro instead of the synthesized sound.
  const Music = (function () {
    let audio = null, fadeTimer = null, name = '';
    const open = () => new Promise((res, rej) => {
      const req = indexedDB.open('jarvis', 1);
      req.onupgradeneeded = () => req.result.createObjectStore('kv');
      req.onsuccess = () => res(req.result); req.onerror = () => rej(req.error);
    });
    const tx = async (mode, fn) => { const db = await open(); return new Promise((res, rej) => { const r = fn(db.transaction('kv', mode).objectStore('kv')); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); }); };
    return {
      async load() { try { const blob = await tx('readonly', (s) => s.get('music')); name = (await tx('readonly', (s) => s.get('musicName'))) || ''; return blob || null; } catch (e) { return null; } },
      async save(file) { await tx('readwrite', (s) => s.put(file, 'music')); await tx('readwrite', (s) => s.put(file.name, 'musicName')); name = file.name; },
      async clear() { await tx('readwrite', (s) => s.delete('music')); await tx('readwrite', (s) => s.delete('musicName')); name = ''; },
      get name() { return name; },
      async playIntro() {
        const blob = await this.load();
        if (!blob) return Sound.boot();
        this.stop();
        audio = new Audio(URL.createObjectURL(blob));
        audio.volume = 0.6;
        try { await audio.play(); } catch (e) { return Sound.boot(); }
        fadeTimer = setTimeout(() => this.fadeOut(), 30000);
        return 30;
      },
      duck(on) { if (audio) audio.volume = on ? 0.18 : 0.5; },
      fadeOut() {
        if (!audio) return;
        const a = audio; clearTimeout(fadeTimer);
        const id = setInterval(() => { a.volume = Math.max(0, a.volume - 0.05); if (a.volume <= 0.01) { clearInterval(id); a.pause(); } }, 120);
        audio = null;
      },
      stop() { if (audio) { audio.pause(); audio = null; } clearTimeout(fadeTimer); },
    };
  })();

  // ---------- voice: hold to talk, and Jarvis speaks back ----------
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  let recognition = null, finalText = '', voices = [];
  const synth = window.speechSynthesis;
  function loadVoices() { if (synth) voices = synth.getVoices(); }
  if (synth) { loadVoices(); synth.onvoiceschanged = loadVoices; }
  function pickVoice() {
    const english = voices.filter((v) => /^en/i.test(v.lang));
    return english.find((v) => /en-GB/i.test(v.lang) && /Daniel|Arthur|George|Ryan|Oliver|Thomas|Male/i.test(v.name)) ||
      english.find((v) => /en-GB/i.test(v.lang)) || english.find((v) => /Male|David|Mark|Alex|Fred/i.test(v.name)) || english[0] || null;
  }
  function speakable(text) {
    let t = String(text || '');
    if (/\/media\/\S+/.test(t)) return "Here it is, Sir. It's on your screen.";
    t = t.replace(/```[\s\S]*?```/g, ' code omitted. ').replace(/https?:\/\/\S+/g, ' link ').replace(/[*_`#>]/g, '')
      .replace(/^\s*[-•]\s+/gm, '').replace(/\s+/g, ' ').trim();
    if (t.length > 520) { const cut = t.slice(0, 520); t = cut.slice(0, Math.max(cut.lastIndexOf('. '), 200) + 1); }
    return t;
  }
  function stopSpeaking() { if (synth) synth.cancel(); Music.duck(false); }
  function speak(text, done) {
    if (!synth || !text) { if (done) done(); return; }
    stopSpeaking();
    const parts = (text.match(/[^.!?]+[.!?]*/g) || [text]).map((s) => s.trim()).filter(Boolean);
    const voice = pickVoice();
    Music.duck(true);
    parts.forEach((part, i) => {
      const u = new SpeechSynthesisUtterance(part);
      try { if (voice) { u.voice = voice; u.lang = voice.lang; } else u.lang = 'en-GB'; } catch (e) { u.lang = 'en-GB'; }
      u.rate = 0.98; u.pitch = 0.82;
      u.onstart = () => { if (i === 0) Orb.setState('speaking'); };
      u.onboundary = () => Orb.bump(0.4);
      u.onend = u.onerror = () => { if (i === parts.length - 1) { Orb.setState('idle'); Music.duck(false); Music.fadeOut(); if (done) done(); } };
      synth.speak(u);
    });
  }

  const supportsVoice = !!SR;
  function showInterim(text, final) {
    const el = $('#homeReply'); el.classList.toggle('interim', !final); el.textContent = text;
  }

  // Listening session. While your finger is down Jarvis keeps listening, even through pauses, and only sends
  // when you let go. (The phone's recogniser stops itself after a short silence, so it is restarted.)
  let holding = false, interimTail = '', silenceTimer = null, sessionActive = false, maxHoldTimer = null;
  const MAX_HOLD_MS = 90000, TAP_FIRST_WORD_MS = 7000, TAP_SILENCE_MS = 1800;

  function armSilence(ms) { clearTimeout(silenceTimer); silenceTimer = setTimeout(stopListening, ms); }

  function startInstance() {
    recognition = new SR();
    recognition.lang = navigator.language || 'en-US';
    recognition.interimResults = true; recognition.continuous = true;
    recognition.onstart = () => { listening = true; Orb.setState('listening'); updateHint(); if (!finalText && !interimTail) showInterim('Listening...'); };
    recognition.onresult = (e) => {
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        if (r.isFinal) finalText += r[0].transcript + ' '; else interim += r[0].transcript;
      }
      interimTail = interim;
      showInterim((finalText + interim).trim() || 'Listening...');
      if (!holding) armSilence(TAP_SILENCE_MS);          // tap mode: send after a natural pause
    };
    recognition.onerror = (e) => {
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed') { toast('Allow the microphone to talk to Jarvis.', 5000); holding = false; sessionActive = false; }
      else if (e.error !== 'no-speech' && e.error !== 'aborted') toast('Voice problem: ' + e.error, 4000);
    };
    recognition.onend = () => {
      if (sessionActive && holding) { setTimeout(() => { if (sessionActive && holding) startInstance(); }, 150); return; }   // still holding: keep going
      finishListening();
    };
    try { recognition.start(); } catch (e) { if (sessionActive && holding) setTimeout(() => { if (sessionActive && holding) startInstance(); }, 300); else finishListening(); }
  }

  function startListening() {
    if (!SR) { toast('Voice input needs Chrome or Safari. You can type instead.', 4500); return; }
    if (sessionActive) return;
    stopSpeaking(); Music.stop();
    finalText = ''; interimTail = '';
    sessionActive = true;
    clearTimeout(maxHoldTimer); maxHoldTimer = setTimeout(stopListening, MAX_HOLD_MS);
    startInstance();
  }
  function stopListening() {
    holding = false; clearTimeout(silenceTimer);
    if (recognition) { try { recognition.stop(); } catch (e) { finishListening(); } } else finishListening();
  }
  function finishListening() {
    clearTimeout(silenceTimer); clearTimeout(maxHoldTimer);
    if (!sessionActive) return;
    sessionActive = false; listening = false; holding = false; updateHint();
    const text = (finalText + ' ' + interimTail).replace(/\s+/g, ' ').trim();
    finalText = ''; interimTail = '';
    if (text) { voiceInitiated = true; showInterim(text, true); sendVoice(text); }
    else { Orb.setState('idle'); showInterim(lastReply || ''); }
  }
  async function sendVoice(text) {
    const shot = typeof attachment !== 'undefined' ? attachment : null;
    if (shot && typeof clearAttachment === 'function') clearAttachment();
    await send(text, shot ? shot.b64 : undefined, shot ? shot.dataUrl : undefined);
  }

  // ---------- touch: hold to talk (release sends), or tap to start and it sends after you pause / tap again ----------
  let pressAt = 0;
  function pressStart(fromMic) {
    if (!awake) { wake(fromMic); return; }
    if (sessionActive) { stopListening(); return; }        // a second tap while listening sends what you said
    holding = true; pressAt = Date.now();
    startListening();
  }
  function pressEnd() {
    if (!holding) return;
    holding = false;
    if (Date.now() - pressAt > 450) stopListening();       // you held it: release means send
    else armSilence(TAP_FIRST_WORD_MS);                    // a quick tap: keep listening until you pause
    updateHint();
  }
  const stage = $('.orb-stage');
  stage.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    try { stage.setPointerCapture(e.pointerId); } catch (err) { /* older browsers */ }   // sliding off the orb keeps the hold
    pressStart(false);
  });
  stage.addEventListener('pointerup', pressEnd);
  stage.addEventListener('pointercancel', pressEnd);
  stage.addEventListener('contextmenu', (e) => e.preventDefault());       // a long press must not open a menu
  const mic = $('#micBtn');
  if (mic) {
    mic.removeAttribute('onclick');
    mic.addEventListener('pointerdown', (e) => { e.preventDefault(); try { mic.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ } pressStart(true); });
    mic.addEventListener('pointerup', pressEnd);
    mic.addEventListener('pointercancel', pressEnd);
    mic.addEventListener('contextmenu', (e) => e.preventDefault());
  }
  function updateHint() {
    const h = $('#orbHint');
    h.classList.toggle('pulse', !awake);
    h.textContent = !awake ? 'Tap to wake Jarvis' : sessionActive ? (holding ? 'Listening... release to send' : 'Listening... tap to send') : supportsVoice ? 'Hold to talk' : 'Type below to talk';
  }

  // ---------- the home cards ----------
  let lastReply = '', briefing = null;
  const iconFor = { done: '✅', pending: '⏳', running: '⚙️', error: '❌' };
  function locationQuery() {
    const p = new URLSearchParams();
    p.set('name', (typeof config !== 'undefined' && config.name) || 'Sir');
    p.set('tz', Intl.DateTimeFormat().resolvedOptions().timeZone || '');
    if (prefs.lat != null && prefs.lon != null) { p.set('lat', prefs.lat); p.set('lon', prefs.lon); }
    else if (prefs.city) p.set('city', prefs.city);
    p.set('since', prefs.lastOpen || 0);
    return p;
  }
  async function fetchBriefing() {
    const res = await fetch(apiBase() + '/api/briefing?' + locationQuery(), { signal: AbortSignal.timeout(25000) });
    if (!res.ok) throw new Error('briefing ' + res.status);
    return res.json();
  }
  function renderWeather(b) {
    const w = b && b.weather, el = $('#cardWeather');
    const locForm = '<div class="wx-loc"><input id="wxCity" placeholder="City, e.g. Kuala Lumpur" value="' + esc(prefs.city) + '">' +
      '<button id="wxSave">Set</button><button id="wxGeo" title="Use my location">📍</button></div>';
    if (!w) {
      el.innerHTML = '<h3>WEATHER</h3><div class="muted">' + esc((b && b.weather_error) || 'Set your city to see the weather.') + '</div>' + locForm;
    } else {
      el.innerHTML = '<h3>WEATHER <button id="wxEdit">change</button></h3><div class="wx"><div class="wx-icon">' + w.icon + '</div>' +
        '<div><div class="wx-temp">' + w.temp + '<small>°C</small></div><div class="wx-meta">' + esc(w.condition) + ' · ' + esc(w.place.split(',')[0]) + '</div></div></div>' +
        '<div class="wx-meta" style="margin-top:8px">High ' + w.high + '° · Low ' + w.low + '° · Feels ' + w.feels + '° · Rain ' + (w.rain_chance == null ? '–' : w.rain_chance + '%') + '</div>' +
        '<div id="wxForm" hidden>' + locForm + '</div>';
      const edit = $('#wxEdit'); if (edit) edit.onclick = () => { $('#wxForm').hidden = !$('#wxForm').hidden; };
    }
    const save = $('#wxSave'), geo = $('#wxGeo');
    if (save) save.onclick = () => { prefs.city = $('#wxCity').value.trim(); prefs.lat = prefs.lon = null; savePrefs(); const c = $('#cfgCity'); if (c) c.value = prefs.city; closeSheet(); refreshHome(); };
    if (geo) geo.onclick = useMyLocation;
  }
  function renderSchedule(b) {
    const el = $('#cardSchedule');
    let body;
    if (!b || b.events == null) body = '<div class="muted">' + esc((b && b.calendar_error) || 'Your calendar isn\'t connected. Add its link on the Settings page.') + '</div>';
    else if (!b.events.length) body = '<div class="muted">Nothing on your calendar today.</div>';
    else body = b.events.map((e) => '<div class="ev' + (e.past ? ' past' : '') + '"><time>' + esc(e.time) + '</time><span>' + esc(e.title) + '</span></div>').join('');
    el.innerHTML = '<h3>TODAY</h3>' + body;
  }
  function renderTasks(b) {
    const el = $('#cardTasks'), t = b && b.tasks;
    if (!t) { el.innerHTML = '<h3>TASKS</h3><div class="muted">Can\'t reach Jarvis.</div>'; return; }
    const count = (k, label) => '<div class="tcount ' + k + '"><b>' + t[k] + '</b><span>' + label + '</span></div>';
    const rows = (t.recent || []).slice(0, 4).map((r) => '<div class="trow"><span>' + (iconFor[r.status] || '•') + '</span><span>' + esc(r.title) + '</span></div>').join('');
    el.innerHTML = '<h3>TASKS <button id="tasksOpen">open</button></h3><div class="tcounts">' + count('pending', 'Pending') + count('running', 'Working') +
      count('done', 'Done') + count('error', 'Failed') + '</div>' + (rows || '<div class="muted">No tasks yet. Ask me for something.</div>');
    $('#tasksOpen').onclick = () => { closeSheet(); showView('dashboard'); if (typeof loadDashboard === 'function') loadDashboard(false); };
  }
  function setTile(id, value, sub, tone) {
    const el = $(id); if (!el) return;
    const v = el.querySelector('.tv'); v.textContent = value; v.className = 'tv' + (tone ? ' ' + tone : '');
    el.querySelector('.ts').textContent = sub;
  }
  function renderTiles(b) {
    const w = b && b.weather;
    if (w) setTile('#tileWeather', w.icon + ' ' + w.temp + '°', w.condition + ' · H' + w.high + ' L' + w.low + (w.rain_chance != null ? ' · ☔' + w.rain_chance + '%' : ''));
    else setTile('#tileWeather', '📍', (b && b.weather_error) ? 'Tap to set your city' : 'Tap to set your city', 'warn');
    const ev = b && b.events;
    if (ev == null) setTile('#tileSchedule', '—', 'Calendar not connected');
    else {
      const next = ev.filter((e) => !e.past);
      if (!ev.length) setTile('#tileSchedule', 'Clear', 'Nothing today', 'good');
      else if (!next.length) setTile('#tileSchedule', 'Done', 'No more events today', 'good');
      else setTile('#tileSchedule', next[0].time, next[0].title + (next.length > 1 ? ' +' + (next.length - 1) + ' more' : ''));
    }
    const t = b && b.tasks;
    if (!t) setTile('#tileTasks', '—', "Can't reach Jarvis", 'bad');
    else {
      const active = t.pending + t.running;
      setTile('#tileTasks', t.error ? t.error + ' failed' : active ? active + ' active' : t.done + ' done',
        (t.error ? active + ' active · ' : '') + t.done + ' done' + (!t.error && active ? ' · ' + active + ' pending' : ''), t.error ? 'bad' : active ? 'warn' : 'good');
    }
  }
  function openSheet(cardId) {
    ['cardWeather', 'cardSchedule', 'cardTasks'].forEach((id) => { document.getElementById(id).hidden = id !== cardId; });
    $('#sheet').hidden = false;
    const form = $('#wxForm'); if (form && cardId === 'cardWeather') form.hidden = false;
  }
  function closeSheet() { $('#sheet').hidden = true; }
  document.querySelectorAll('.tile').forEach((t) => { t.onclick = () => openSheet(t.dataset.card); });
  $('#sheetClose').onclick = closeSheet;
  $('#sheet').addEventListener('click', (e) => { if (e.target.id === 'sheet') closeSheet(); });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeSheet(); });
  function renderHome(b) { briefing = b; renderWeather(b); renderSchedule(b); renderTasks(b); renderTiles(b); if (b && b.greeting) $('#homeGreeting').textContent = b.greeting; }
  let refreshing = false;
  async function refreshHome() {
    if (refreshing) return; refreshing = true;
    try { renderHome(await fetchBriefing()); } catch (e) { renderTasks(null); renderTiles(null); } finally { refreshing = false; }
  }
  function useMyLocation() {
    if (!navigator.geolocation) { toast('This browser can\'t share your location.'); return; }
    navigator.geolocation.getCurrentPosition((pos) => {
      prefs.lat = +pos.coords.latitude.toFixed(3); prefs.lon = +pos.coords.longitude.toFixed(3); prefs.city = ''; savePrefs();
      const c = $('#cfgCity'); if (c) c.value = ''; refreshHome();
    }, () => toast('Location wasn\'t shared. Type your city instead.', 4500), { timeout: 10000 });
  }
  function tickClock() { $('#homeClock').textContent = new Date().toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }); }

  // ---------- waking up: power-up sound, then the spoken briefing ----------
  async function wake(fromMic) {
    if (awake) return;
    awake = true; updateHint();
    Sound.unlock();
    if (synth) { try { synth.speak(new SpeechSynthesisUtterance('')); } catch (e) { /* unlock for iOS */ } }
    Orb.setState('thinking');
    const started = Date.now();
    Music.playIntro();
    let b = null;
    try { b = await fetchBriefing(); renderHome(b); } catch (e) { /* offline or locked: greet anyway */ }
    const text = b ? b.speech : 'Good day, ' + ((typeof config !== 'undefined' && config.name) || 'Sir') + '. I am online, but I couldn\'t reach my servers.';
    if (!b) $('#homeGreeting').textContent = 'Systems online';
    prefs.lastOpen = Date.now() / 1000; savePrefs();
    showReply(text);
    const wait = Math.max(0, 2300 - (Date.now() - started));       // let the power-up sweep finish before the voice starts
    setTimeout(() => { if (prefs.speak) speak(text); else Orb.setState('idle'); }, wait);
    if (fromMic) setTimeout(() => startListening(), wait + 3500);
    ensureNotifications(false);
  }

  function showReply(text) {
    lastReply = text;
    const el = $('#homeReply'); el.classList.remove('interim');
    el.innerHTML = typeof formatText === 'function' ? formatText(esc(text)) : esc(text);
  }

  // ---------- hooks into the page's own functions ----------
  const baseAddMsg = window.addMsg;
  window.addMsg = function (role, text, noSave) {
    baseAddMsg.apply(this, arguments);
    if (noSave) return;
    if (role === 'jarvis') {
      showReply(text);
      if (prefs.speak && awake && (currentView === 'home' || voiceInitiated)) speak(speakable(text));
      else Orb.setState('idle');
      voiceInitiated = false;
      setTimeout(refreshHome, 800);
    } else if (role === 'system' && currentView === 'home') toast(text, 4500);
  };
  const baseSetState = window.setState;
  window.setState = function (state, text) {
    baseSetState.apply(this, arguments);
    if (state === 'thinking') Orb.setState('thinking');
    else if (Orb.state === 'thinking') Orb.setState('idle');
  };
  window.showView = function (name) {
    currentView = name;
    ['home', 'chat', 'dashboard'].forEach((v) => {
      const view = document.getElementById(v + 'View'); if (view) view.classList.toggle('active', v === name);
    });
    $('#homeTab').classList.toggle('active', name === 'home');
    $('#chatTab').classList.toggle('active', name === 'chat');
    $('#dashTab').classList.toggle('active', name === 'dashboard');
    document.body.classList.toggle('home-active', name === 'home');
    if (name === 'home') { Orb.resize(); refreshHome(); }
  };
  $('#homeTab').onclick = () => showView('home');

  // ---------- notifications ----------
  const urlB64 = (s) => { const pad = '='.repeat((4 - (s.length % 4)) % 4); const raw = atob((s + pad).replace(/-/g, '+').replace(/_/g, '/')); return Uint8Array.from(raw, (c) => c.charCodeAt(0)); };
  const pushOk = () => 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
  async function ensureNotifications(interactive) {
    if (!pushOk()) { if (interactive) toast('On iPhone: tap Share, then "Add to Home Screen", and open Jarvis from there (needs iOS 16.4 or newer).', 8000); return false; }
    try {
      const reg = await navigator.serviceWorker.ready;
      const { key } = await (await fetch(apiBase() + '/api/push/key')).json();
      const want = urlB64(key);
      let sub = await reg.pushManager.getSubscription();
      if (sub && sub.options && sub.options.applicationServerKey &&
        Array.from(new Uint8Array(sub.options.applicationServerKey)).join() !== Array.from(want).join()) { await sub.unsubscribe(); sub = null; }
      if (!sub) {
        if (Notification.permission === 'default' && interactive) await Notification.requestPermission();
        if (Notification.permission !== 'granted') { if (interactive) toast('Notifications are blocked. Allow them in your browser settings.', 6000); return false; }
        sub = await reg.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: want });
      }
      await fetch(apiBase() + '/api/push/subscribe', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(sub.toJSON()) });
      updateNotifyUi(true); return true;
    } catch (e) { if (interactive) toast('Couldn\'t turn on notifications: ' + e.message, 6000); return false; }
  }
  function updateNotifyUi(on) {
    const chip = $('#notifyChip'), note = $('#notifyNote');
    const granted = on !== undefined ? on : (pushOk() && Notification.permission === 'granted');
    if (chip) { chip.textContent = granted ? '🔔 Notifications on' : '🔕 Enable notifications'; chip.classList.toggle('on', granted); }
    if (note) note.textContent = granted ? 'On. Jarvis will notify you when tasks finish or something needs you.' :
      (pushOk() ? 'Off. Press Enable.' : 'Not available in this browser. On iPhone, add Jarvis to your Home Screen first.');
  }
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.addEventListener('message', (e) => {
      if (e.data && e.data.type === 'push' && e.data.data) { toast((e.data.data.title || 'Jarvis') + ': ' + (e.data.data.body || ''), 5000); Sound.chime(); refreshHome(); }
    });
  }
  let installPrompt = null;
  window.addEventListener('beforeinstallprompt', (e) => { e.preventDefault(); installPrompt = e; const c = $('#installChip'); if (c) c.hidden = false; });

  // ---------- settings panel pieces ----------
  const cfgCity = $('#cfgCity'); if (cfgCity) { cfgCity.value = prefs.city; cfgCity.onchange = () => { prefs.city = cfgCity.value.trim(); prefs.lat = prefs.lon = null; savePrefs(); refreshHome(); }; }
  const cfgSpeak = $('#cfgSpeak'); if (cfgSpeak) { cfgSpeak.checked = prefs.speak; cfgSpeak.onchange = () => { prefs.speak = cfgSpeak.checked; savePrefs(); updateSpeakChip(); if (!prefs.speak) stopSpeaking(); }; }
  const cfgKey = $('#cfgKey'); if (cfgKey) { cfgKey.value = lsGet(KEY_KEY); cfgKey.onchange = () => { try { localStorage.setItem(KEY_KEY, cfgKey.value.trim()); } catch (e) { /* ignore */ } refreshHome(); }; }
  const geoBtn = $('#cfgGeo'); if (geoBtn) geoBtn.onclick = useMyLocation;
  const musicName = $('#musicName'), musicFile = $('#musicFile');
  Music.load().then(() => { if (musicName) musicName.textContent = Music.name ? 'Using: ' + Music.name : 'Using Jarvis\'s own power-up sound'; });
  if ($('#musicPick')) $('#musicPick').onclick = () => musicFile.click();
  if (musicFile) musicFile.onchange = async () => { const f = musicFile.files[0]; if (!f) return; await Music.save(f); musicName.textContent = 'Using: ' + f.name; toast('Intro music saved on this phone.'); };
  if ($('#musicClear')) $('#musicClear').onclick = async () => { await Music.clear(); musicName.textContent = 'Using Jarvis\'s own power-up sound'; };
  if ($('#notifyEnable')) $('#notifyEnable').onclick = () => ensureNotifications(true);
  if ($('#notifyTest')) $('#notifyTest').onclick = async () => { const ok = await ensureNotifications(true); if (ok) { const r = await (await fetch(apiBase() + '/api/push/test', { method: 'POST' })).json(); toast(r.sent ? 'Test sent. Check your notifications.' : 'No device is subscribed yet.'); } };
  if ($('#notifyChip')) $('#notifyChip').onclick = () => ensureNotifications(true);
  if ($('#installChip')) $('#installChip').onclick = () => { if (installPrompt) installPrompt.prompt(); };
  function updateSpeakChip() { const c = $('#speakChip'); if (c) { c.textContent = prefs.speak ? '🔊 Voice on' : '🔇 Voice off'; c.classList.toggle('on', prefs.speak); } }
  if ($('#speakChip')) $('#speakChip').onclick = () => { prefs.speak = !prefs.speak; savePrefs(); if (cfgSpeak) cfgSpeak.checked = prefs.speak; updateSpeakChip(); if (!prefs.speak) stopSpeaking(); };

  // ---------- start ----------
  document.body.classList.add('home-active');
  updateHint(); updateSpeakChip(); updateNotifyUi(); tickClock();
  setInterval(tickClock, 20000);
  setInterval(() => { if (document.visibilityState === 'visible' && currentView === 'home') refreshHome(); }, 60000);
  document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && currentView === 'home') refreshHome(); });
  refreshHome();                          // cards fill in right away; the voice greeting waits for your first tap
  window.JarvisHome = { wake, speak, startListening, stopListening, refreshHome, get awake() { return awake; } };
})();
