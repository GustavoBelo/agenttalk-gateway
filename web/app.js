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
    listening: 'Ouvindo',
    thinking: 'Pensando...',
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
    'connect', 'engine', 'doc-add', 'doc-label', 'doc-input', 'doc-status']) {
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

  function setState(state) {
    els.orb.dataset.state = state;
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
  function flushPlayback() {
    for (const s of sources) {
      try { s.onended = null; s.stop(); } catch (_) { /* already stopped */ }
    }
    sources = new Set();
    playHead = 0;
  }

  function playPcm(buf) {
    if (!ctx || soundMuted || buf.byteLength < 2) return;
    const pcm = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
    const audio = ctx.createBuffer(1, pcm.length, playRate);
    const ch = audio.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
    const src = ctx.createBufferSource();
    src.buffer = audio;
    src.connect(gain);
    const start = Math.max(ctx.currentTime + 0.02, playHead);
    src.start(start);
    playHead = start + audio.duration;
    sources.add(src);
    src.onended = () => sources.delete(src);
  }

  // ---- microphone ---------------------------------------------------------------------------
  function sendFrame(buf) {
    if (micMuted || !ws || ws.readyState !== WebSocket.OPEN) return;
    ws.send(buf);
  }

  async function startMic() {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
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
  }

  // ---- session ------------------------------------------------------------------------------
  function setEngineBadge(engine) {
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

      const params = new URLSearchParams({
        engine: els.engine.value, output_rate: '24000', language: 'pt-BR',
      });
      const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
      ws = new WebSocket(`${proto}//${location.host}/v1/sessions/${encodeURIComponent(created.body.session_id)}/live?${params}`);
      ws.binaryType = 'arraybuffer';
      const socket = ws;
      socket.onopen = () => {
        connected = true;
        els.connect.textContent = 'Desligar';
        els.connect.classList.add('live');
        requestWakeLock();
      };
      socket.onmessage = (e) => {
        if (socket !== ws) return;
        if (typeof e.data === 'string') {
          try { handleControl(JSON.parse(e.data)); } catch (_) { /* ignore malformed frame */ }
        } else {
          playPcm(e.data);
        }
      };
      socket.onclose = () => {
        if (socket !== ws) return;
        const wasConnected = connected;
        cleanup();
        setState('ready');
        if (!wasConnected) notice('Não foi possível conectar.', true);
        else notice('Sessão encerrada.');
      };
      socket.onerror = () => {};
    } catch (_) {
      cleanup();
      setState('ready');
      notice('Não foi possível conectar.', true);
    } finally {
      busy = false;
      els.connect.disabled = false;
    }
  }

  async function requestWakeLock() {
    try { if (navigator.wakeLock) wakeLock = await navigator.wakeLock.request('screen'); } catch (_) { /* optional */ }
  }

  function cleanup() {
    connected = false;
    if (ws) { const s = ws; ws = null; s.onclose = null; try { s.close(); } catch (_) { /* closed */ } }
    flushPlayback();
    stopMic();
    if (ctx) { ctx.close().catch(() => {}); ctx = null; gain = null; }
    if (wakeLock) { wakeLock.release().catch(() => {}); wakeLock = null; }
    els.connect.textContent = 'Conectar';
    els.connect.classList.remove('live');
    els['engine-badge'].hidden = true;
    sessionId = null;
    documents = [];
    setDocStatus('');
    renderDocs();
  }

  function hangUp() {
    cleanup();
    if (me) setState('ready');
  }

  els.connect.addEventListener('click', () => (connected || ws ? hangUp() : connect()));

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

  els.engine.addEventListener('change', () => {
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

  window.addEventListener('pagehide', hangUp);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && connected && !wakeLock) requestWakeLock();
  });

  renderToggles();
  renderDocs();
  boot();
})();
