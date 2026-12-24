(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const ENGINE_NAMES = {
    'gemini-live': 'Gemini Live',
    'gpt-live-subscription': 'ChatGPT Live',
    'local-cascade': 'Local',
  };
  const STATUS = {
    ready: 'Pronto',
    connecting: 'Conectando...',
    reconnecting: 'Reconectando...',
    listening: 'Ouvindo',
    thinking: 'Trabalhando...',
    speaking: 'Falando',
    'mic-blocked': 'Microfone bloqueado',
    'sound-blocked': 'Som bloqueado',
  };
  // The gateway reports `processing`; the UI calls it thinking.
  const SERVER_STATE = { listening: 'listening', processing: 'thinking', speaking: 'speaking' };

  const els = {};
  for (const id of ['login', 'login-form', 'login-title', 'username', 'password', 'login-submit',
    'login-error', 'voice', 'speaker', 'engine-badge', 'logout', 'orb', 'status', 'notice', 'mic',
    'mic-label', 'icon-mic', 'icon-mic-off', 'sound', 'sound-label', 'icon-sound', 'icon-sound-off',
    'connect', 'engine', 'engine-warning', 'doc-add', 'doc-label', 'doc-input', 'doc-status',
    'tab-voice', 'tab-messages', 'unread', 'panel-voice', 'panel-messages', 'push-toggle',
    'push-status', 'confirm-cards', 'live-cards', 'msg-list', 'msg-empty', 'msg-form', 'msg-input', 'msg-send',
    'usage-card', 'usage-gemini', 'bar-gpt-5h', 'pct-gpt-5h', 'bar-gpt-week', 'pct-gpt-week']) {
    els[id] = $(id);
  }

  let me = null;
  let ws = null;
  let ctx = null;
  let gain = null;
  let stream = null;
  let micSource = null;
  let micNode = null;
  let wakeLock = null;
  let wakeLockPending = false;
  let micMuted = false;
  let soundMuted = false;
  let playHead = 0;
  let playRate = 24000;
  let sources = new Set();
  let connected = false;
  let busy = false;
  // Documents are attached to the session of the call in progress, so they follow its lifetime.
  let sessionId = null;
  let docLimits = null;
  let documents = [];
  let docBusy = false;

  // ---- "still here" cues while the backend works -------------------------------------------
  // Gemini native audio goes quiet during a delegation and ignores interim tool responses, so
  // the app speaks for it: a soft tick when work starts, a short pre-recorded acknowledgement
  // in the same voice (Aoede) if she stays silent, then an occasional "still on it". Clips play
  // only on Gemini, whose voice they match. The other engines acknowledge out loud by
  // themselves, so for them the tick just repeats until the answer comes.
  const FILLERS = {
    ack: [[0, 125532], [125532, 169762], [295294, 84714], [380008, 104770]],
    still: [[484778, 174020], [658798, 113440], [772238, 126264], [898502, 97820]],
  };
  const FILLER_RATE = 24000;
  const ACK_AFTER_MS = 1500;
  const STILL_EVERY_MS = 12000;
  const MAX_FILLERS = 4;
  const TICK_EVERY_MS = 5000;
  const USER_VOICE_RMS = 0.03;
  let fillerPcm = null; // Promise<ArrayBuffer|null>, fetched on first use
  let currentEngine = '';
  let lastUserVoiceAt = 0;
  let lastBotAudioAt = 0;
  let work = null; // { fillers, timer, lastPick }

  function loadFillers() {
    if (!fillerPcm) {
      fillerPcm = fetch('/fillers.pcm', { credentials: 'same-origin' })
        .then((r) => (r.ok ? r.arrayBuffer() : null))
        .catch(() => null);
    }
    return fillerPcm;
  }

  function playTick() {
    if (!ctx || !gain || soundMuted || ctx.state !== 'running') return;
    const t = ctx.currentTime + 0.02;
    for (const [freq, at] of [[660, 0], [880, 0.09]]) {
      const osc = ctx.createOscillator();
      const env = ctx.createGain();
      osc.frequency.value = freq;
      env.gain.setValueAtTime(0, t + at);
      env.gain.linearRampToValueAtTime(0.08, t + at + 0.01);
      env.gain.exponentialRampToValueAtTime(0.0001, t + at + 0.12);
      osc.connect(env).connect(gain);
      osc.start(t + at);
      osc.stop(t + at + 0.14);
    }
  }

  function playFiller(kind) {
    const list = FILLERS[kind];
    let pick = Math.floor(Math.random() * list.length);
    if (work && pick === work.lastPick) pick = (pick + 1) % list.length;
    if (work) work.lastPick = pick;
    const [offset, length] = list[pick];
    loadFillers().then((buf) => {
      // Re-check: she may have started talking while the clip loaded.
      if (!buf || !work || els.orb.dataset.state !== 'thinking' || playRate !== FILLER_RATE) return;
      playPcm(buf.slice(offset, offset + length));
    });
  }

  function scheduleFiller(delay) {
    if (!work) return;
    clearTimeout(work.timer);
    work.timer = setTimeout(() => {
      if (!work || els.orb.dataset.state !== 'thinking') return;
      const now = performance.now();
      // Never talk over the user, over her, or over audio still queued for playback.
      if (now - lastUserVoiceAt < 1500 || now - lastBotAudioAt < 1500 || sources.size > 0) {
        scheduleFiller(1000);
        return;
      }
      if (work.fillers >= MAX_FILLERS) return;
      playFiller(work.fillers === 0 ? 'ack' : 'still');
      work.fillers++;
      scheduleFiller(STILL_EVERY_MS);
    }, delay);
  }

  function scheduleTick() {
    clearTimeout(work.timer);
    work.timer = setTimeout(() => {
      if (!work || els.orb.dataset.state !== 'thinking') return;
      const quietSince = Math.max(lastUserVoiceAt, lastBotAudioAt);
      if (performance.now() - quietSince >= 1500 && sources.size === 0) playTick();
      scheduleTick();
    }, TICK_EVERY_MS);
  }

  function workCue(prev, state) {
    if (state === 'thinking') {
      if (!work) {
        // A new piece of work: tick, then acknowledge if she stays silent.
        work = { fillers: 0, timer: null, lastPick: -1 };
        playTick();
        if (currentEngine === 'gemini-live') {
          loadFillers();
          scheduleFiller(ACK_AFTER_MS);
        } else {
          scheduleTick();
        }
      } else if (prev === 'speaking') {
        // Back to work after she spoke (her own acknowledgement counts as one).
        if (currentEngine === 'gemini-live') {
          work.fillers = Math.max(work.fillers, 1);
          scheduleFiller(STILL_EVERY_MS);
        } else {
          scheduleTick();
        }
      }
    } else if (state === 'speaking') {
      if (work) clearTimeout(work.timer);
    } else if (work) {
      clearTimeout(work.timer);
      work = null;
    }
  }

  // While the backend works the line is quiet, so a ticking clock shows the call is alive.
  let thinkingTimer = null;
  function setState(state) {
    const prev = els.orb.dataset.state;
    const wasThinking = prev === 'thinking';
    els.orb.dataset.state = state;
    workCue(prev, state);
    if (state === 'thinking') {
      if (wasThinking && thinkingTimer) return;
      const started = Date.now();
      const tick = () => {
        const secs = Math.floor((Date.now() - started) / 1000);
        els.status.textContent = secs < 2 ? 'Trabalhando...' : 'Trabalhando... ' + secs + ' s';
      };
      tick();
      thinkingTimer = setInterval(tick, 1000);
      return;
    }
    if (thinkingTimer) { clearInterval(thinkingTimer); thinkingTimer = null; }
    els.status.textContent = STATUS[state] || state;
  }

  function notice(text, isError) {
    els.notice.textContent = text || '';
    els.notice.hidden = !text;
    els.notice.classList.toggle('error', Boolean(isError));
  }

  async function api(path, opts) {
    const res = await fetch(path, { credentials: 'same-origin', ...opts });
    let body = null;
    try { body = await res.json(); } catch (_) { /* empty body */ }
    return { ok: res.ok, status: res.status, body };
  }

  function show(screen) {
    els.login.hidden = screen !== 'login';
    els.voice.hidden = screen !== 'voice';
  }

  function enterVoice(user) {
    me = user;
    docLimits = user.documents || null;
    document.title = user.app_title || document.title;
    els.speaker.textContent = 'Falando como ' + user.display_name;
    show('voice');
    setState('ready');
    startInbox();
    initPush();
    refreshUsage();
    const wanted = new URLSearchParams(location.search).get('tab');
    if (wanted === 'messages') showTab('messages');
    if (wanted) history.replaceState(null, '', '/');
  }

  async function boot() {
    if ('serviceWorker' in navigator) navigator.serviceWorker.register('/sw.js').catch(() => {});
    try {
      const r = await api('/v1/web/me');
      if (r.ok) { enterVoice(r.body); return; }
    } catch (_) { /* fall through to login */ }
    show('login');
  }

  els['login-form'].addEventListener('submit', async (ev) => {
    ev.preventDefault();
    els['login-error'].hidden = true;
    els['login-submit'].disabled = true;
    try {
      const r = await api('/v1/web/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: els.username.value, password: els.password.value }),
      });
      if (!r.ok) {
        els['login-error'].textContent = r.status === 429
          ? 'Muitas tentativas. Aguarde um minuto.'
          : 'Usuário ou senha inválidos.';
        els['login-error'].hidden = false;
        return;
      }
      els.password.value = '';
      const m = await api('/v1/web/me');
      if (m.ok) enterVoice(m.body);
    } catch (_) {
      els['login-error'].textContent = 'Sem conexão com o servidor.';
      els['login-error'].hidden = false;
    } finally {
      els['login-submit'].disabled = false;
    }
  });

  els.logout.addEventListener('click', async () => {
    hangUp();
    stopInbox();
    await disablePush(true);
    try { await api('/v1/web/logout', { method: 'POST' }); } catch (_) { /* cookie expires anyway */ }
    me = null;
    show('login');
  });

  // ---- mute toggles -------------------------------------------------------------------------
  function renderToggles() {
    els.mic.setAttribute('aria-pressed', String(micMuted));
    els.mic.setAttribute('aria-label', micMuted ? 'Microfone mudo. Toque para ativar' : 'Microfone ligado. Toque para silenciar');
    els['mic-label'].textContent = micMuted ? 'Mic mudo' : 'Mic';
    els['icon-mic'].hidden = micMuted;
    els['icon-mic-off'].hidden = !micMuted;
    els.sound.setAttribute('aria-pressed', String(soundMuted));
    els.sound.setAttribute('aria-label', soundMuted ? 'Som mudo. Toque para ativar' : 'Som ligado. Toque para silenciar');
    els['sound-label'].textContent = soundMuted ? 'Som mudo' : 'Som';
    els['icon-sound'].hidden = soundMuted;
    els['icon-sound-off'].hidden = !soundMuted;
  }

  els.mic.addEventListener('click', () => {
    micMuted = !micMuted;
    // Disabling the track as well as dropping frames keeps the device from capturing at all.
    if (stream) stream.getAudioTracks().forEach((t) => { t.enabled = !micMuted; });
    renderToggles();
  });

  els.sound.addEventListener('click', () => {
    soundMuted = !soundMuted;
    if (gain) gain.gain.value = soundMuted ? 0 : 1;
    if (soundMuted) flushPlayback();
    renderToggles();
  });

  // ---- playback -----------------------------------------------------------------------------
  let echoGuardUntil = 0;
  // Minimum RMS (0..1) required for mic audio to pass while the assistant is speaking on speaker,
  // preventing speaker bleed from triggering false server-side VAD interruptions on iOS Safari.
  const ECHO_GATE_RMS = 0.085;
  const ECHO_HANGOVER_MS = 260;

  function setAudioSession(type) {
    if (navigator.audioSession) {
      try { navigator.audioSession.type = type; } catch (_) { /* unsupported */ }
    }
  }

  function flushPlayback() {
    for (const s of sources) {
      try { s.onended = null; s.stop(); } catch (_) { /* already stopped */ }
    }
    sources = new Set();
    playHead = 0;
    echoGuardUntil = 0;
  }

  function playPcm(buf) {
    if (!ctx || soundMuted || buf.byteLength < 2) return;
    if (ctx.state === 'suspended') ctx.resume().catch(() => {});
    const pcm = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
    const audio = ctx.createBuffer(1, pcm.length, playRate);
    const ch = audio.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
    const src = ctx.createBufferSource();
    src.buffer = audio;
    src.connect(gain);
    // 120 ms initial jitter buffer absorbs mobile/tailnet bursts without gaps.
    const start = playHead > ctx.currentTime + 0.01 ? playHead : ctx.currentTime + 0.12;
    src.start(start);
    playHead = start + audio.duration;
    const endMs = performance.now() + Math.max(0, (playHead - ctx.currentTime) * 1000) + ECHO_HANGOVER_MS;
    if (endMs > echoGuardUntil) echoGuardUntil = endMs;
    sources.add(src);
    src.onended = () => sources.delete(src);
  }

  function pcmRms(buf) {
    const view = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
    if (!view.length) return 0;
    let sum = 0;
    for (let i = 0; i < view.length; i++) {
      const s = view[i] / 32768;
      sum += s * s;
    }
    return Math.sqrt(sum / view.length);
  }

  // ---- microphone ---------------------------------------------------------------------------
  function sendFrame(buf) {
    if (micMuted || !ws || ws.readyState !== WebSocket.OPEN) return;
    const rms = pcmRms(buf);
    if (rms > USER_VOICE_RMS) lastUserVoiceAt = performance.now();
    if ((sources.size > 0 || performance.now() < echoGuardUntil) && rms < ECHO_GATE_RMS) {
      return;
    }
    ws.send(buf);
  }

  async function startMic() {
    setAudioSession('auto');
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: { ideal: true },
          noiseSuppression: { ideal: true },
          autoGainControl: { ideal: true },
          channelCount: 1,
        },
      });
    } catch (_) {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    }
    setAudioSession('play-and-record');
    stream.getAudioTracks().forEach((t) => { t.enabled = !micMuted; });
    micSource = ctx.createMediaStreamSource(stream);
    if (ctx.audioWorklet) {
      try {
        await ctx.audioWorklet.addModule('/worklet.js');
        micNode = new AudioWorkletNode(ctx, 'pcm-framer', { numberOfInputs: 1, numberOfOutputs: 0 });
        micNode.port.onmessage = (e) => sendFrame(e.data);
        micSource.connect(micNode);
        return;
      } catch (_) { /* fall back below */ }
    }
    startScriptProcessor();
  }

  // Same 16 kHz / 320-sample framing as worklet.js, for browsers without AudioWorklet.
  function startScriptProcessor() {
    const ratio = ctx.sampleRate / 16000;
    let phase = 0; let acc = 0; let n = 0;
    let frame = new Int16Array(320); let filled = 0;
    micNode = ctx.createScriptProcessor(2048, 1, 1);
    micNode.onaudioprocess = (e) => {
      const input = e.inputBuffer.getChannelData(0);
      for (let i = 0; i < input.length; i++) {
        acc += input[i]; n++; phase += 1;
        if (phase < ratio) continue;
        phase -= ratio;
        const s = Math.max(-1, Math.min(1, acc / n));
        acc = 0; n = 0;
        frame[filled++] = s < 0 ? s * 0x8000 : s * 0x7fff;
        if (filled === 320) { sendFrame(frame.buffer); frame = new Int16Array(320); filled = 0; }
      }
    };
    micSource.connect(micNode);
    micNode.connect(ctx.destination); // required for onaudioprocess to fire; output is silent
  }

  function stopMic() {
    if (micNode) { try { micNode.disconnect(); } catch (_) { /* gone */ } micNode.onaudioprocess = null; }
    if (micSource) { try { micSource.disconnect(); } catch (_) { /* gone */ } }
    if (stream) stream.getTracks().forEach((t) => t.stop());
    micNode = micSource = stream = null;
    setAudioSession('auto');
  }

  // ---- session ------------------------------------------------------------------------------
  function setEngineBadge(engine) {
    currentEngine = engine || '';
    els['engine-badge'].textContent = ENGINE_NAMES[engine] || engine;
    els['engine-badge'].hidden = !engine;
  }

  function handleControl(msg) {
    switch (msg.type) {
      case 'live.ready':
        playRate = msg.output_sample_rate || 24000;
        setEngineBadge(msg.engine);
        setState(ctx && ctx.state !== 'running' ? 'sound-blocked' : 'listening');
        renderDocs();
        break;
      case 'state':
        if (SERVER_STATE[msg.state]) setState(SERVER_STATE[msg.state]);
        break;
      case 'playback.flush':
      case 'interrupted':
      case 'barge_in':
        flushPlayback();
        break;
      case 'engine.fallback':
        setEngineBadge(msg.to);
        notice('Motor alterado para ' + (ENGINE_NAMES[msg.to] || msg.to));
        break;
      case 'link.card':
        showLiveCard(msg.message);
        break;
      case 'confirm.request':
        showConfirmCard(msg);
        break;
      case 'confirm.resolved':
        resolveConfirmCard(msg);
        break;
      case 'confirm.done':
        finishConfirmCard(msg);
        break;
      case 'coding.planned':
        notice('Plano preparado: ' + (msg.title || '') + (msg.project ? ' (' + msg.project + ')' : '')
          + '. Confirme dizendo a sua frase de confirmação.');
        break;
      case 'coding.executed':
        notice('Tarefa enviada para execução: ' + (msg.title || '') + '.');
        break;
      case 'coding.expired':
        notice('O plano "' + (msg.title || '') + '" expirou sem confirmação. Peça novamente.', true);
        break;
      case 'coding.plan_failed':
        notice('Não foi possível preparar a tarefa de código'
          + (msg.code ? ' (' + msg.code + ')' : '') + '.', true);
        break;
      case 'coding.execute_failed':
        notice('A confirmação foi ouvida, mas o envio de "' + (msg.title || '') + '" falhou'
          + (msg.message ? ': ' + msg.message : '') + '. Peça o plano novamente.', true);
        break;
      case 'error':
        notice(msg.message || 'Erro na sessão de voz.', true);
        break;
      default:
        break;
    }
  }

  async function connect() {
    if (busy || connected) return;
    busy = true;
    notice('');
    clearConfirmCards();
    els['live-cards'].textContent = '';
    els['live-cards'].hidden = true;
    checkEngine();
    setState('connecting');
    els.connect.disabled = true;
    try {
      // Created inside the click handler: iOS only unlocks audio output on a user gesture.
      const AC = window.AudioContext || window.webkitAudioContext;
      ctx = new AC();
      gain = ctx.createGain();
      gain.gain.value = soundMuted ? 0 : 1;
      gain.connect(ctx.destination);
      await ctx.resume().catch(() => {});

      try {
        await startMic();
      } catch (_) {
        cleanup();
        setState('mic-blocked');
        notice('Permita o acesso ao microfone nas configurações do navegador.', true);
        return;
      }

      const created = await api('/v1/sessions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ channel: me.channel }),
      });
      if (created.status === 401) { cleanup(); show('login'); return; }
      if (!created.ok) throw new Error('session');
      sessionId = created.body.session_id;

      openSocket();
    } catch (_) {
      cleanup();
      setState('ready');
      notice('Não foi possível conectar.', true);
    } finally {
      busy = false;
      els.connect.disabled = false;
    }
  }

  // ---- live socket, heartbeat and reconnection ----------------------------------------------
  // A phone on the move drops its connection now and then. Rather than end the call, the app
  // keeps the microphone and audio running and reattaches to the same voice session, whose
  // recent conversation the gateway kept, so the assistant carries on where it was.
  const PING_EVERY_MS = 5000;
  const UNSTABLE_AFTER_MS = 12000;
  const DEAD_AFTER_MS = 20000;
  const RECONNECT_DELAYS_MS = [500, 1000, 2000, 4000, 8000, 8000];
  let reconnectAttempt = 0;
  let reconnectTimer = null;
  let heartbeat = null;
  let lastFrameAt = 0;
  let pongSeen = false;
  let unstable = false;
  let serverErrorAt = 0; // an error frame right before a close means the server ended the call

  function openSocket() {
    const params = new URLSearchParams({
      engine: els.engine.value, output_rate: '24000', language: 'pt-BR',
    });
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${proto}//${location.host}/v1/sessions/${encodeURIComponent(sessionId)}/live?${params}`);
    ws.binaryType = 'arraybuffer';
    const socket = ws;
    serverErrorAt = 0;
    socket.onopen = () => {
      if (socket !== ws) return;
      const resumed = reconnectAttempt > 0;
      connected = true;
      reconnectAttempt = 0;
      els.connect.textContent = 'Desligar';
      els.connect.classList.add('live');
      requestWakeLock();
      startHeartbeat(socket);
      if (resumed) {
        playTick();
        notice('Reconectado.');
        setTimeout(() => { if (els.notice.textContent === 'Reconectado.') notice(''); }, 3000);
      }
    };
    socket.onmessage = (e) => {
      if (socket !== ws) return;
      lastFrameAt = performance.now();
      if (unstable) { unstable = false; notice(''); }
      if (typeof e.data === 'string') {
        try {
          const msg = JSON.parse(e.data);
          if (msg.type === 'pong') pongSeen = true;
          if (msg.type === 'error') serverErrorAt = performance.now();
          handleControl(msg);
        } catch (_) { /* ignore malformed frame */ }
      } else {
        lastBotAudioAt = performance.now();
        playPcm(e.data);
      }
    };
    socket.onclose = () => { if (socket === ws) socketLost(); };
    socket.onerror = () => {};
  }

  function startHeartbeat(socket) {
    stopHeartbeat();
    lastFrameAt = performance.now();
    pongSeen = false;
    heartbeat = setInterval(() => {
      if (socket !== ws) { stopHeartbeat(); return; }
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'ping' }));
      // Only engines that answer pings can be judged by silence.
      if (!pongSeen) return;
      const quiet = performance.now() - lastFrameAt;
      if (quiet > DEAD_AFTER_MS) {
        socketLost();
      } else if (quiet > UNSTABLE_AFTER_MS && !unstable) {
        unstable = true;
        notice('Conexão instável... aguardando o servidor.', true);
      }
    }, PING_EVERY_MS);
  }

  function stopHeartbeat() {
    if (heartbeat) { clearInterval(heartbeat); heartbeat = null; }
  }

  // The socket closed or went silent without the user hanging up.
  function socketLost() {
    const wasConnected = connected || reconnectAttempt > 0;
    const serverError = serverErrorAt > 0 && performance.now() - serverErrorAt < 3000;
    stopHeartbeat();
    if (ws) { const s = ws; ws = null; s.onclose = null; try { s.close(); } catch (_) { /* closed */ } }
    connected = false;
    unstable = false;
    flushPlayback();
    // Dropping the WebSocket ends the live bridge on the server, which denies any open
    // confirmation, so unresolved cards must stop offering buttons across reconnects.
    cancelOpenConfirmCards();
    // Never retry a call that never opened, the server ended on purpose, or that is out of tries.
    if (!wasConnected || serverError || !sessionId || reconnectAttempt >= RECONNECT_DELAYS_MS.length) {
      const failedRetry = reconnectAttempt > 0;
      cleanup();
      setState('ready');
      if (!wasConnected) notice('Não foi possível conectar.', true);
      else if (failedRetry) notice('Não foi possível reconectar. Toque em Conectar.', true);
      else if (!serverError) notice('Sessão encerrada.');
      return;
    }
    setState('reconnecting');
    notice('A conexão caiu. Reconectando...', true);
    const delay = RECONNECT_DELAYS_MS[reconnectAttempt++];
    reconnectTimer = setTimeout(() => { reconnectTimer = null; if (sessionId) openSocket(); }, delay);
  }

  // Back online, or back in the foreground: retry now instead of waiting for the backoff.
  function retryNow() {
    if (!reconnectTimer || !sessionId) return;
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
    openSocket();
  }
  window.addEventListener('online', retryNow);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) retryNow(); });

  // Keeps the screen on during a call. The browser drops the lock whenever the page is hidden,
  // so it is re-requested from the visibilitychange handler below.
  async function requestWakeLock() {
    if (!navigator.wakeLock || wakeLock || wakeLockPending || !connected) return;
    wakeLockPending = true;
    try {
      const lock = await navigator.wakeLock.request('screen');
      if (!connected) { lock.release().catch(() => {}); return; }
      wakeLock = lock;
      lock.addEventListener('release', () => { if (wakeLock === lock) wakeLock = null; });
    } catch (_) { /* optional: denied or unsupported */ }
    finally { wakeLockPending = false; }
  }

  function cleanup() {
    connected = false;
    stopHeartbeat();
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    reconnectAttempt = 0;
    unstable = false;
    if (ws) { const s = ws; ws = null; s.onclose = null; try { s.close(); } catch (_) { /* closed */ } }
    flushPlayback();
    stopMic();
    if (ctx) { ctx.close().catch(() => {}); ctx = null; gain = null; }
    if (wakeLock) { const lock = wakeLock; wakeLock = null; lock.release().catch(() => {}); }
    els.connect.textContent = 'Conectar';
    els.connect.classList.remove('live');
    els['engine-badge'].hidden = true;
    sessionId = null;
    documents = [];
    clearConfirmCards();
    setDocStatus('');
    renderDocs();
  }

  function hangUp() {
    cleanup();
    if (me) {
      setState('ready');
      refreshUsage();
    }
  }

  els.connect.addEventListener('click', () => (connected || ws || reconnectTimer ? hangUp() : connect()));

  // Tapping the orb interrupts the assistant; it also retries a blocked audio output.
  els.orb.addEventListener('click', () => {
    if (ctx && ctx.state !== 'running') {
      ctx.resume().then(() => { if (connected) setState('listening'); }).catch(() => {});
    }
    if (connected && els.orb.dataset.state === 'speaking') {
      flushPlayback();
      ws.send(JSON.stringify({ type: 'barge_in' }));
    }
  });

  // Tells the user up front when the chosen engine cannot take the call, instead of letting
  // the connection fail or fall back without explanation.
  function engineWarning(text) {
    els['engine-warning'].textContent = text || '';
    els['engine-warning'].hidden = !text;
  }

  function fmtUsd(val) {
    const n = Number(val || 0);
    return 'US$ ' + n.toFixed(2).replace('.', ',');
  }

  function setUsageBar(fillEl, pctEl, pct) {
    const hasVal = typeof pct === 'number' && Number.isFinite(pct);
    const clamped = hasVal ? Math.max(0, Math.min(100, Math.round(pct))) : 0;
    fillEl.style.width = clamped + '%';
    fillEl.classList.toggle('warn', hasVal && clamped >= 60 && clamped < 85);
    fillEl.classList.toggle('high', hasVal && clamped >= 85);
    if (fillEl.parentElement) fillEl.parentElement.setAttribute('aria-valuenow', String(clamped));
    pctEl.textContent = hasVal ? (clamped + '%') : '--';
  }

  function renderUsage(statusBody) {
    if (!statusBody || !statusBody.engines || !els['usage-card']) return;
    const gem = statusBody.engines['gemini-live'];
    const gpt = statusBody.engines['gpt-live-subscription'];
    if (gem && els['usage-gemini']) {
      const avail = typeof gem.total_remaining_usd === 'number'
        ? gem.total_remaining_usd
        : ((gem.backends && gem.backends.vertex && gem.backends.vertex.spend && gem.backends.vertex.spend.remaining_usd) || 0);
      const monthSpent = typeof gem.monthly_spent_usd === 'number' ? gem.monthly_spent_usd : 0;
      const period = gem.monthly_period_key ? (' (' + gem.monthly_period_key + ')') : '';
      els['usage-gemini'].textContent = 'Disp. ' + fmtUsd(avail) + ' · Mês' + period + ': ' + fmtUsd(monthSpent);
    }
    const rl = gpt && gpt.rate_limits;
    setUsageBar(els['bar-gpt-5h'], els['pct-gpt-5h'], rl ? rl.primary_used_pct : null);
    setUsageBar(els['bar-gpt-week'], els['pct-gpt-week'], rl ? rl.secondary_used_pct : null);
    els['usage-card'].hidden = false;
  }

  async function refreshUsage() {
    if (!me) return;
    try {
      const r = await api('/v1/voice/status');
      if (r.ok && r.body) renderUsage(r.body);
    } catch (_) { /* non-blocking */ }
  }

  async function checkEngine() {
    engineWarning('');
    try {
      const r = await api('/v1/voice/status');
      if (!r.ok || !r.body) return;
      renderUsage(r.body);
      if (els.engine.value !== 'gpt-live-subscription') return;
      const info = r.body.engines && r.body.engines['gpt-live-subscription'];
      const wait = Number((r.body.cooldowns_secs || {})['gpt-live-subscription'] || 0);
      if (!info || !info.enabled || !info.configured) {
        engineWarning('O ChatGPT Live não está disponível neste servidor. Escolha Auto ou Gemini Live.');
      } else if (wait > 0) {
        engineWarning('O ChatGPT Live está em pausa por cerca de ' + Math.max(1, Math.ceil(wait / 60))
          + ' min após um limite ou falha recente. Escolha Auto ou Gemini Live, ou aguarde.');
      }
    } catch (_) { /* the call itself will report connectivity problems */ }
  }

  els.engine.addEventListener('change', () => {
    checkEngine();
    // `auto` is a connect-time policy; only explicit engines can be switched live.
    if (connected && els.engine.value !== 'auto') {
      ws.send(JSON.stringify({ type: 'engine.switch', engine: els.engine.value }));
    }
  });

  // ---- documents ----------------------------------------------------------------------------
  const DOC_ERRORS = {
    document_too_large: 'Arquivo grande demais.',
    unsupported_document_type: 'Tipo não suportado. Envie TXT, MD ou PDF com texto (DOCX: exporte como PDF).',
    document_not_text: 'O arquivo de texto precisa estar em UTF-8.',
    document_empty: 'O arquivo está vazio.',
    document_no_text: 'Esse PDF não tem texto selecionável (imagem digitalizada).',
    document_extract_timeout: 'A leitura do PDF demorou demais.',
    document_unreadable: 'Não consegui ler esse arquivo.',
    document_limit_reached: 'Limite de documentos nesta chamada.',
    document_busy: 'O servidor está ocupado; tente novamente.',
    pdf_tool_unavailable: 'Leitura de PDF não está disponível no servidor.',
    no_active_voice_session: 'Conecte a chamada antes de anexar documentos.',
  };

  function setDocStatus(text, isError) {
    els['doc-status'].textContent = text || '';
    els['doc-status'].title = text || '';
    els['doc-status'].hidden = !text;
    els['doc-status'].classList.toggle('error', Boolean(isError));
  }

  function renderDocs() {
    const ready = Boolean(sessionId && connected);
    els['doc-add'].disabled = !ready || docBusy;
    els['doc-add'].setAttribute('aria-label', ready
      ? (docBusy ? 'Enviando documento' : documents.length ? 'Adicionar outro documento' : 'Anexar documento')
      : 'Anexar documento: disponível durante a chamada');
    els['doc-label'].textContent = docBusy
      ? 'Enviando…'
      : documents.length ? 'Adicionar documento' : 'Anexar documento';
  }

  function docError(r) {
    const code = r.body && r.body.error && r.body.error.code;
    if (code === 'document_too_large' && docLimits) {
      return 'Arquivo grande demais (máximo ' + Math.round(docLimits.max_upload_bytes / 1048576) + ' MB).';
    }
    return DOC_ERRORS[code]
      || (r.body && r.body.error && r.body.error.message)
      || 'Falha ao enviar o documento.';
  }

  function docSummary(body) {
    const list = documents.join(', ');
    const count = ' (' + documents.length + '/' + body.max_files + ')';
    return documents.length >= body.max_files
      ? 'Anexados' + count + ': ' + list + '. Limite atingido.'
      : (documents.length > 1 ? 'Anexados' : 'Anexado') + count + ': ' + list;
  }

  async function sendDocument(file, targetSession) {
    setDocStatus('Enviando ' + file.name + '…');
    docBusy = true;
    renderDocs();
    try {
      const r = await api('/v1/sessions/' + encodeURIComponent(targetSession) + '/documents', {
        method: 'POST',
        headers: {
          'Content-Type': file.type || 'application/octet-stream',
          'Content-Disposition': "attachment; filename*=UTF-8''" + encodeURIComponent(file.name),
        },
        body: file,
      });
      // The call may have ended while the file was uploading; cleanup() already reset the UI.
      if (targetSession !== sessionId) return;
      if (!r.ok) { setDocStatus(docError(r), true); return; }
      documents.push(r.body.name);
      setDocStatus(docSummary(r.body));
    } catch (_) {
      if (targetSession === sessionId) setDocStatus('Sem conexão com o servidor.', true);
    } finally {
      docBusy = false;
      renderDocs();
    }
  }

  els['doc-add'].addEventListener('click', () => {
    if (!docBusy && sessionId && connected) els['doc-input'].click();
  });

  els['doc-input'].addEventListener('change', () => {
    const file = els['doc-input'].files && els['doc-input'].files[0];
    // Clearing the input allows picking the same file again later.
    els['doc-input'].value = '';
    if (!file || docBusy || !sessionId || !connected) return;
    if (docLimits && file.size > docLimits.max_upload_bytes) {
      setDocStatus('Arquivo grande demais (máximo ' + Math.round(docLimits.max_upload_bytes / 1048576) + ' MB).', true);
      return;
    }
    if (docLimits && documents.length >= docLimits.max_files_per_session) {
      setDocStatus(DOC_ERRORS.document_limit_reached, true);
      return;
    }
    sendDocument(file, sessionId);
  });


  // ---- tabs ---------------------------------------------------------------------------------
  let activeTab = 'voice';
  let unreadCount = 0;

  function showTab(tab) {
    activeTab = tab;
    const voice = tab === 'voice';
    els['panel-voice'].hidden = !voice;
    els['panel-messages'].hidden = voice;
    els['tab-voice'].setAttribute('aria-selected', String(voice));
    els['tab-messages'].setAttribute('aria-selected', String(!voice));
    if (!voice) {
      unreadCount = 0;
      renderUnread();
      pollInbox();
      scrollMessages();
    }
  }

  function renderUnread() {
    els.unread.hidden = unreadCount === 0;
    els.unread.textContent = '';
  }

  els['tab-voice'].addEventListener('click', () => showTab('voice'));
  els['tab-messages'].addEventListener('click', () => showTab('messages'));
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.addEventListener('message', (ev) => {
      if (ev.data && ev.data.type === 'open-messages' && me) showTab('messages');
    });
  }

  // ---- messages and link cards ----------------------------------------------------------------
  const CARD_SCHEMES = new Set(['https:', 'waze:', 'tel:', 'geo:']);
  const CARD_ACTIONS = { waze: 'Abrir no Waze', maps: 'Abrir no Maps', tel: 'Ligar', link: 'Abrir link' };
  const seenMessages = new Set();
  let lastMessageId = null;
  const liveShown = new Set(); // ids already seen on the voice tab: not unread
  let pollTimer = null;
  let sending = false;

  // The gateway already validates cards; checking the scheme again here keeps a bad card from
  // ever becoming a clickable `javascript:` link.
  function safeCardUrl(raw) {
    try {
      const url = new URL(String(raw));
      return CARD_SCHEMES.has(url.protocol) ? url.href : null;
    } catch (_) { return null; }
  }

  function renderCard(card) {
    const href = safeCardUrl(card.url);
    if (!href) return null;
    const a = document.createElement('a');
    a.className = 'card';
    a.href = href;
    if (href.startsWith('https:')) {
      a.target = '_blank';
      a.rel = 'noopener noreferrer';
    }
    const title = document.createElement('span');
    title.className = 'card-title';
    title.textContent = card.title || CARD_ACTIONS[card.kind] || 'Abrir';
    a.appendChild(title);
    if (card.subtitle) {
      const sub = document.createElement('span');
      sub.className = 'card-sub';
      sub.textContent = card.subtitle;
      a.appendChild(sub);
    }
    const action = document.createElement('span');
    action.className = 'card-action';
    action.textContent = (CARD_ACTIONS[card.kind] || 'Abrir') + ' ›';
    a.appendChild(action);
    return a;
  }

  // A card the voice model pushed during the call: shown on the voice tab right away and added
  // to the Mensagens list by an immediate poll (the gateway already stored it).
  function showLiveCard(msg) {
    if (!msg || typeof msg !== 'object') return;
    const box = els['live-cards'];
    const cards = Array.isArray(msg.cards) ? msg.cards.map(renderCard).filter(Boolean) : [];
    if (box && cards.length) {
      cards.forEach((c) => box.appendChild(c));
      while (box.children.length > 3) box.removeChild(box.firstChild);
      box.hidden = false;
    }
    // The list itself is filled only by the poll, so its order and `after` cursor stay intact.
    if (msg.id) {
      liveShown.add(msg.id);
      pollInbox();
    }
  }

  // ---- live confirmation cards --------------------------------------------------------------
  const confirmCards = new Map();

  function clearConfirmCards() {
    confirmCards.clear();
    if (els['confirm-cards']) {
      els['confirm-cards'].textContent = '';
      els['confirm-cards'].hidden = true;
    }
  }

  function cancelOpenConfirmCards() {
    for (const entry of confirmCards.values()) {
      if (entry.resolved) continue;
      entry.resolved = true;
      entry.approveBtn.disabled = true;
      entry.cancelBtn.disabled = true;
      entry.actions.hidden = true;
      if (entry.hintEl) entry.hintEl.hidden = true;
      entry.statusEl.className = 'confirm-status warn';
      entry.statusEl.textContent = 'Cancelado (conexão perdida)';
      entry.statusEl.hidden = false;
    }
  }

  function showConfirmCard(msg) {
    if (!msg || typeof msg !== 'object' || !msg.id) return;
    const box = els['confirm-cards'];
    if (!box) return;
    if (confirmCards.has(msg.id)) return;

    const card = document.createElement('div');
    card.className = msg.strong ? 'card confirm-card strong' : 'card confirm-card';
    card.dataset.confirmId = msg.id;

    const title = document.createElement('span');
    title.className = 'card-title';
    title.textContent = msg.text || 'Confirmar ação';
    card.appendChild(title);

    let hintEl = null;
    if (msg.strong) {
      hintEl = document.createElement('span');
      hintEl.className = 'card-sub confirm-hint';
      hintEl.textContent = 'Diga a sua frase de confirmação ou toque em Confirmar.';
      card.appendChild(hintEl);
    }

    const statusEl = document.createElement('span');
    statusEl.className = 'confirm-status';
    statusEl.hidden = true;
    card.appendChild(statusEl);

    const resultEl = document.createElement('span');
    resultEl.className = 'card-sub';
    resultEl.hidden = true;
    card.appendChild(resultEl);

    const actions = document.createElement('div');
    actions.className = 'confirm-actions';

    const approveBtn = document.createElement('button');
    approveBtn.type = 'button';
    approveBtn.className = 'primary';
    approveBtn.textContent = 'Confirmar';

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'ghost';
    cancelBtn.textContent = 'Cancelar';

    actions.appendChild(approveBtn);
    actions.appendChild(cancelBtn);
    card.appendChild(actions);

    const entry = {
      card,
      hintEl,
      approveBtn,
      cancelBtn,
      actions,
      statusEl,
      resultEl,
      resolved: false,
    };
    confirmCards.set(msg.id, entry);

    approveBtn.addEventListener('click', () => sendConfirmDecision(msg.id, true, entry));
    cancelBtn.addEventListener('click', () => sendConfirmDecision(msg.id, false, entry));

    box.appendChild(card);
    while (box.children.length > 3) {
      const oldest = box.firstChild;
      if (oldest && oldest.dataset && oldest.dataset.confirmId) {
        confirmCards.delete(oldest.dataset.confirmId);
      }
      box.removeChild(oldest);
    }
    box.hidden = false;
  }

  async function sendConfirmDecision(id, approve, entry) {
    if (!sessionId || entry.resolved) return;
    const targetSession = sessionId;
    entry.approveBtn.disabled = true;
    entry.cancelBtn.disabled = true;
    try {
      const r = await api(
        '/v1/sessions/' + encodeURIComponent(targetSession) + '/confirmations/' + encodeURIComponent(id),
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ approve }),
        },
      );
      if (targetSession !== sessionId) return;
      if (r.ok) {
        resolveConfirmCard({ id, approved: approve, by: 'tap' });
      } else if (r.status === 409) {
        if (!entry.resolved) {
          entry.resolved = true;
          entry.actions.hidden = true;
          if (entry.hintEl) entry.hintEl.hidden = true;
          entry.statusEl.className = 'confirm-status warn';
          entry.statusEl.textContent = 'Já respondida';
          entry.statusEl.hidden = false;
        }
      } else if (!entry.resolved) {
        entry.approveBtn.disabled = false;
        entry.cancelBtn.disabled = false;
        entry.statusEl.className = 'confirm-status danger';
        entry.statusEl.textContent = 'Não foi possível enviar a resposta.';
        entry.statusEl.hidden = false;
      }
    } catch (_) {
      if (targetSession !== sessionId || entry.resolved) return;
      entry.approveBtn.disabled = false;
      entry.cancelBtn.disabled = false;
      entry.statusEl.className = 'confirm-status danger';
      entry.statusEl.textContent = 'Sem conexão com o servidor.';
      entry.statusEl.hidden = false;
    }
  }

  function resolveConfirmCard(msg) {
    if (!msg || !msg.id) return;
    const entry = confirmCards.get(msg.id);
    if (!entry) return;
    entry.resolved = true;
    entry.approveBtn.disabled = true;
    entry.cancelBtn.disabled = true;
    entry.actions.hidden = true;
    if (entry.hintEl) entry.hintEl.hidden = true;
    if (msg.by === 'timeout') {
      entry.statusEl.className = 'confirm-status warn';
      entry.statusEl.textContent = 'Expirou';
    } else if (msg.approved) {
      entry.statusEl.className = 'confirm-status ok';
      entry.statusEl.textContent = 'Confirmado';
    } else {
      entry.statusEl.className = 'confirm-status danger';
      entry.statusEl.textContent = 'Cancelado';
    }
    entry.statusEl.hidden = false;
  }

  function finishConfirmCard(msg) {
    if (!msg || !msg.id || !msg.text) return;
    const entry = confirmCards.get(msg.id);
    if (!entry) return;
    entry.resultEl.textContent = msg.text;
    entry.resultEl.hidden = false;
  }

  function renderMessage(msg, extraClass) {
    const li = document.createElement('li');
    li.className = 'msg ' + (msg.role === 'user' ? 'user' : 'assistant') + (extraClass ? ' ' + extraClass : '');
    const bubble = document.createElement('div');
    bubble.className = 'bubble';
    bubble.textContent = msg.body;
    li.appendChild(bubble);
    const cards = Array.isArray(msg.cards) ? msg.cards.map(renderCard).filter(Boolean) : [];
    if (cards.length) {
      const wrap = document.createElement('div');
      wrap.className = 'cards';
      cards.forEach((c) => wrap.appendChild(c));
      li.appendChild(wrap);
    }
    if (msg.created_at) {
      const t = document.createElement('time');
      t.dateTime = msg.created_at;
      const d = new Date(msg.created_at);
      t.textContent = Number.isNaN(d.getTime()) ? '' : d.toLocaleTimeString('pt-BR', { hour: '2-digit', minute: '2-digit' });
      li.appendChild(t);
    }
    return li;
  }

  function scrollMessages() {
    els['msg-list'].scrollTop = els['msg-list'].scrollHeight;
  }

  function addMessages(list) {
    let fresh = 0;
    for (const msg of list) {
      if (seenMessages.has(msg.id)) continue;
      seenMessages.add(msg.id);
      lastMessageId = msg.id;
      els['msg-list'].appendChild(renderMessage(msg));
      if (msg.role === 'assistant' && !liveShown.delete(msg.id)) fresh++;
    }
    els['msg-empty'].hidden = seenMessages.size > 0;
    if (activeTab === 'messages') scrollMessages();
    else if (fresh) { unreadCount += fresh; renderUnread(); }
    return fresh;
  }

  async function pollInbox() {
    if (!me) return;
    const owner = me;
    try {
      const path = '/v1/web/messages' + (lastMessageId ? '?after=' + encodeURIComponent(lastMessageId) : '');
      const r = await api(path);
      if (r.status === 401 && owner === me) { stopInbox(); me = null; show('login'); return; }
      if (r.ok && owner === me) {
        // The first load is history, not news: it must not light the unread dot.
        const first = lastMessageId === null && seenMessages.size === 0;
        const before = unreadCount;
        addMessages(r.body.messages || []);
        if (first) { unreadCount = before; renderUnread(); }
      }
    } catch (_) { /* offline: try again on the next tick */ }
  }

  function startInbox() {
    stopInbox();
    pollInbox();
    pollTimer = setInterval(() => { if (document.visibilityState === 'visible') pollInbox(); }, 15000);
  }

  function stopInbox() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = null;
    seenMessages.clear();
    lastMessageId = null;
    unreadCount = 0;
    els['msg-list'].textContent = '';
    els['msg-empty'].hidden = false;
    renderUnread();
    showTab('voice');
  }

  els['msg-form'].addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const text = els['msg-input'].value.trim();
    if (!text || sending || !me) return;
    const owner = me;
    sending = true;
    els['msg-send'].disabled = true;
    els['msg-input'].value = '';
    els['msg-empty'].hidden = true;
    const pending = renderMessage({ role: 'assistant', body: 'Pensando…' }, 'pending');
    els['msg-list'].appendChild(renderMessage({ role: 'user', body: text, created_at: new Date().toISOString() }, 'local'));
    els['msg-list'].appendChild(pending);
    scrollMessages();
    try {
      const r = await api('/v1/web/messages', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text }),
      });
      if (owner !== me) return;
      els['msg-list'].querySelectorAll('.local, .pending').forEach((n) => n.remove());
      if (r.status === 401) { stopInbox(); me = null; show('login'); return; }
      if (!r.ok) {
        els['msg-list'].appendChild(renderMessage({
          role: 'assistant',
          body: (r.body && r.body.error && r.body.error.message) || 'Não consegui enviar a mensagem.',
        }, 'pending'));
        els['msg-input'].value = text;
      } else {
        addMessages([r.body.user, r.body.reply]);
      }
    } catch (_) {
      if (owner !== me) return;
      els['msg-list'].querySelectorAll('.local, .pending').forEach((n) => n.remove());
      els['msg-input'].value = text;
      els['msg-list'].appendChild(renderMessage({ role: 'assistant', body: 'Sem conexão com o servidor.' }, 'pending'));
    } finally {
      sending = false;
      els['msg-send'].disabled = false;
      if (owner === me) scrollMessages();
    }
  });

  // ---- Web Push -----------------------------------------------------------------------------
  const PUSH_ID_KEY = 'agenttalk.pushSubscriptionId';

  // `ready` never settles when the worker failed to register, which must not hang login/logout.
  function swReady() {
    return Promise.race([
      navigator.serviceWorker.ready,
      new Promise((_, reject) => setTimeout(() => reject(new Error('sw')), 4000)),
    ]);
  }

  function pushSupported() {
    return 'serviceWorker' in navigator && 'PushManager' in window && 'Notification' in window;
  }

  function setPushStatus(text, isError) {
    els['push-status'].textContent = text || '';
    els['push-status'].hidden = !text;
    els['push-status'].classList.toggle('error', Boolean(isError));
  }

  function renderPush(on) {
    els['push-toggle'].hidden = false;
    els['push-toggle'].setAttribute('aria-pressed', String(on));
    els['push-toggle'].textContent = on ? 'Notificações ativadas' : 'Ativar notificações';
  }

  function keyToBytes(b64) {
    const pad = '='.repeat((4 - (b64.length % 4)) % 4);
    const raw = atob((b64 + pad).replace(/-/g, '+').replace(/_/g, '/'));
    return Uint8Array.from(raw, (c) => c.charCodeAt(0));
  }

  async function registerSubscription(sub) {
    const r = await api('/v1/web/push/subscriptions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(sub.toJSON()),
    });
    if (!r.ok) throw new Error('subscribe');
    localStorage.setItem(PUSH_ID_KEY, r.body.id);
    return r.body.id;
  }

  async function initPush() {
    els['push-toggle'].hidden = true;
    setPushStatus('');
    if (!me || !me.push_enabled) return;
    if (!pushSupported()) {
      els['push-toggle'].hidden = false;
      els['push-toggle'].disabled = true;
      els['push-toggle'].textContent = 'Notificações indisponíveis';
      setPushStatus('Neste aparelho, instale o app na tela inicial para receber notificações.');
      return;
    }
    els['push-toggle'].disabled = false;
    try {
      const reg = await swReady();
      const sub = await reg.pushManager.getSubscription();
      // After a new login the server forgot this browser; registering again restores it.
      if (sub && Notification.permission === 'granted') await registerSubscription(sub);
      renderPush(Boolean(sub) && Notification.permission === 'granted');
    } catch (_) { renderPush(false); }
  }

  async function enablePush() {
    setPushStatus('');
    const permission = await Notification.requestPermission();
    if (permission !== 'granted') {
      renderPush(false);
      setPushStatus('Permita as notificações nas configurações do navegador para ativar.', true);
      return;
    }
    const key = await api('/v1/web/push/vapid-public-key');
    if (!key.ok) throw new Error('key');
    const reg = await swReady();
    let sub = await reg.pushManager.getSubscription();
    if (!sub) {
      sub = await reg.pushManager.subscribe({
        userVisibleOnly: true,
        applicationServerKey: keyToBytes(key.body.public_key),
      });
    }
    await registerSubscription(sub);
    renderPush(true);
  }

  // `quiet` is the logout path: nothing to report, and it must never block leaving.
  async function disablePush(quiet) {
    try {
      if (!pushSupported()) return;
      const reg = await swReady();
      const sub = await reg.pushManager.getSubscription();
      let id = localStorage.getItem(PUSH_ID_KEY);
      if (!id && sub && !quiet) id = await registerSubscription(sub);
      if (id) await api('/v1/web/push/subscriptions/' + encodeURIComponent(id), { method: 'DELETE' });
      localStorage.removeItem(PUSH_ID_KEY);
      if (sub) await sub.unsubscribe();
      if (!quiet) renderPush(false);
    } catch (_) {
      if (!quiet) setPushStatus('Não foi possível desativar as notificações.', true);
    }
  }

  els['push-toggle'].addEventListener('click', async () => {
    els['push-toggle'].disabled = true;
    try {
      if (els['push-toggle'].getAttribute('aria-pressed') === 'true') await disablePush(false);
      else await enablePush();
    } catch (_) {
      renderPush(false);
      setPushStatus('Não foi possível ativar as notificações.', true);
    } finally {
      els['push-toggle'].disabled = false;
    }
  });

  window.addEventListener('pagehide', hangUp);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState !== 'visible') return;
    if (connected) requestWakeLock();
    if (me) pollInbox();
  });

  renderToggles();
  renderDocs();
  boot();
})();
