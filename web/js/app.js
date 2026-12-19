// BridgeCall controller: lobby -> model preload -> call -> live speech translation.
//
// Each side translates ITS OWN speech (Whisper + MT run where the voice is captured) and
// sends text over the data channel; the listener synthesizes it in THEIR language.
// Compute is split evenly, audio never leaves the device, and the payload is a few bytes.
import { LANGS, asrModel, mtModel, ttsModel, defaultAsrTier } from './config.js';
import { Call } from './rtc.js';
import { SpeechCapture, Playback } from './audio.js';
import { ServerInference } from './server-infer.js';

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);

const state = {
  role: params.get('role') === 'zh' ? 'zh' : params.get('role') === 'intl' ? 'intl' : null,
  intlLang: params.get('lang') === 'ta' ? 'ta' : 'en',
  room: params.get('room') || randomRoom(),
  peerLang: null, // what the other person speaks/hears
  device: 'wasm',
  mode: localStorage.getItem('bc.mode') || 'auto', // auto | browser | server
  mtProfile: localStorage.getItem('bc.mt') || 'quality', // quality (NLLB) | lite (opus-mt for en)
  headphones: localStorage.getItem('bc.headphones') === '1',
  asrTier: localStorage.getItem('bc.asr') || null, // null -> per-language default
  serverInference: false,
  iceServers: [],
  ready: new Set(),
  progress: new Map(),
  segSeq: 0,
  latency: [],
};

const speechWorker = new Worker(new URL('./speech-worker.js', import.meta.url), { type: 'module' });
const voiceWorker = new Worker(new URL('./voice-worker.js', import.meta.url), { type: 'module' });
const server = new ServerInference();
const playback = new Playback();
let call = null;
let capture = null;
let localStream = null;

function randomRoom() {
  const a = new Uint8Array(6);
  crypto.getRandomValues(a);
  return Array.from(a, (b) => 'abcdefghjkmnpqrstuvwxyz23456789'[b % 31]).join('');
}

const asrTier = () => state.asrTier || defaultAsrTier(myLang());
const myLang = () => (state.role === 'zh' ? 'zh' : state.intlLang);
const targetLang = () => (state.role === 'zh' ? state.peerLang || 'en' : 'zh');
// Translation text goes to the GPU server when one is deployed (Auto/Server modes): a few
// bytes per sentence, ~50 ms batched, versus 1-3 s for NLLB on a laptop CPU.
const serverMT = () => state.serverInference && state.mode !== 'browser';
const localMT = () => !useServerASR() && !serverMT();
const useServerASR = () => state.mode === 'server' || (state.mode === 'auto' && state.device !== 'webgpu' && state.serverInference);

// ---------------------------------------------------------------- worker plumbing
const waiters = new Map(); // key -> [resolve, reject][]
function whenReady(key) {
  if (state.ready.has(key)) return Promise.resolve();
  return new Promise((res, rej) => {
    if (!waiters.has(key)) waiters.set(key, []);
    waiters.get(key).push([res, rej]);
  });
}

function onWorkerMessage(e) {
  const m = e.data;
  switch (m.type) {
    case 'progress': {
      const p = state.progress.get(m.key) || {};
      p[m.file] = [m.loaded, m.total];
      state.progress.set(m.key, p);
      renderProgress();
      break;
    }
    case 'ready':
      state.ready.add(m.key);
      state.progress.delete(m.key);
      (waiters.get(m.key) || []).forEach(([res]) => res());
      waiters.delete(m.key);
      renderProgress();
      break;
    case 'error':
      console.error('worker error', m);
      if (m.id && pendingResults.has(m.id)) {
        pendingResults.get(m.id)({ type: 'dropped', reason: 'error' });
        pendingResults.delete(m.id);
        toast(`Translation error: ${m.message}`);
      }
      if (m.key) {
        (waiters.get(m.key) || []).forEach(([, rej]) => rej(new Error(m.message)));
        waiters.delete(m.key);
        toast(`Model ${m.key} failed: ${m.message}`);
      }
      break;
    default:
      pendingResults.get(m.id)?.(m);
  }
}
speechWorker.onmessage = onWorkerMessage;
voiceWorker.onmessage = onWorkerMessage;
const pendingResults = new Map();

function loadMT(src, tgt) {
  const key = `mt:${src}-${tgt}`;
  if (!state.ready.has(key) && !state.progress.has(key)) {
    state.progress.set(key, {});
    speechWorker.postMessage({ type: 'load', kind: 'mt', src, tgt });
  }
  return whenReady(key);
}
function loadTTS(lang) {
  const key = `tts:${lang}`;
  if (!state.ready.has(key) && !state.progress.has(key)) {
    state.progress.set(key, {});
    voiceWorker.postMessage({ type: 'load', lang });
  }
  return whenReady(key);
}
function loadASR() {
  if (!state.ready.has('asr') && !state.progress.has('asr')) {
    state.progress.set('asr', {});
    speechWorker.postMessage({ type: 'load', kind: 'asr' });
  }
  return whenReady('asr');
}

// ---------------------------------------------------------------- model planning
async function prepareModels() {
  const gpu = !!navigator.gpu && !!(await navigator.gpu.requestAdapter().catch(() => null));
  state.device = gpu && state.mode !== 'server' ? 'webgpu' : 'wasm';
  const init = await new Promise((res) => {
    const h = (e) => e.data.type === 'init' && (speechWorker.removeEventListener('message', h), res(e.data));
    speechWorker.addEventListener('message', h);
    speechWorker.postMessage({ type: 'init', device: state.device, tier: asrTier(), profile: state.mtProfile });
  });
  state.device = init.device;
  voiceWorker.postMessage({ type: 'init', device: state.device }); // processed before any load (FIFO)
  $('#device').textContent = `${init.device === 'webgpu' ? 'WebGPU' : 'CPU (WASM)'}${init.f16 ? ' · fp16' : ''}`;

  const jobs = [loadTTS(myLang())];
  if (!useServerASR()) jobs.push(loadASR());
  if (localMT()) jobs.push(loadMT(myLang(), targetLang()));
  await Promise.all(jobs);
  // Background-preload the other language so a mid-call switch is instant (desktop only).
  if ((navigator.deviceMemory || 8) >= 8) {
    if (state.role === 'zh') localMT() && loadMT('zh', targetLang() === 'en' ? 'ta' : 'en').catch(() => {});
    else {
      const other = state.intlLang === 'en' ? 'ta' : 'en';
      loadTTS(other).catch(() => {});
      if (localMT()) loadMT(other, 'zh').catch(() => {});
    }
  }
}

function gpuLikely() {
  return state.device === 'webgpu' || (!!navigator.gpu && state.mode !== 'server');
}

function planSummary() {
  const lang = myLang();
  const rows = [];
  if (useServerASR()) rows.push(['Speech → text → translation', 'GPU server (batched, int8)']);
  else {
    const a = asrModel(gpuLikely() ? 'webgpu' : 'wasm', true, asrTier());
    rows.push(['Speech recognition', `${a.id.split('/')[1]} · ${Object.values(a.dtype).join('/')} · ~${a.approxMB} MB`]);
    const m = mtModel(lang, targetLang(), state.mtProfile);
    rows.push(['Translation', serverMT() ? 'NLLB-600M on GPU server (text only, batched)' : `${m.id.split('/')[1]} · int8 · ~${m.approxMB} MB`]);
  }
  const t = ttsModel(lang, gpuLikely() ? 'webgpu' : 'wasm');
  rows.push(['Voice', t.webspeech ? 'System voice (no download)' : `${t.id.split('/')[1]} · ${t.dtype === 'q8' ? 'int8' : t.dtype} · ~${t.approxMB} MB`]);
  return rows;
}

// ---------------------------------------------------------------- speaking
async function onSegment({ audio, endedAt }) {
  if (!call?.peer) return; // nobody to talk to yet
  const id = `${Date.now().toString(36)}-${state.segSeq++}`;
  const src = myLang();
  const tgt = targetLang();
  const bubble = addBubble('me', id, '…', '');
  setSpeaking(false);
  let res;
  try {
    if (useServerASR()) {
      res = await server.speechToTranslation(audio, src, tgt);
    } else {
      res = await new Promise((resolve) => {
        pendingResults.set(id, (m) => {
          if (m.type === 'transcript') {
            updateBubble(bubble, m.text, '…');
            call.sendData({ t: 'partial', id, text: m.text, src });
            return;
          }
          pendingResults.delete(id);
          resolve(m);
        });
        speechWorker.postMessage({ type: 'speech', id, audio, src, tgt, skipMT: serverMT() }, [audio.buffer]);
      });
      if (serverMT() && res.text && res.type !== 'dropped') {
        res.translation = (await server.translate(res.text, src, tgt)).translation;
      }
    }
  } catch (err) {
    bubble.remove();
    toast(`Translation failed: ${err.message}`);
    return;
  }
  if (res.type === 'dropped' || !res.text) {
    bubble.remove();
    return;
  }
  const processMs = Math.round(performance.now() - endedAt);
  updateBubble(bubble, res.text, res.translation);
  call.sendData({ t: 'seg', id, src, tgt, text: res.text, translation: res.translation, processMs });
}

// ---------------------------------------------------------------- hearing
async function onPeerData(msg) {
  if (msg.t === 'partial') {
    const b = document.getElementById(`b-${msg.id}`) || addBubble('them', msg.id, msg.text, '…');
    updateBubble(b, msg.text, '…');
    return;
  }
  if (msg.t !== 'seg') return;
  const receivedAt = performance.now();
  const b = document.getElementById(`b-${msg.id}`) || addBubble('them', msg.id, msg.text, msg.translation);
  updateBubble(b, msg.text, msg.translation);
  if (msg.tgt !== myLang() || !msg.translation) return; // sent before a language switch
  const onStart = () => recordLatency(msg.processMs, Math.round(performance.now() - receivedAt));
  const tts = ttsModel(myLang(), state.device);
  if (tts.webspeech) {
    if (!playback.speak(msg.translation, LANGS[myLang()].bcp47, { onStart }) && !state.warnedVoice) {
      state.warnedVoice = true;
      toast(`No ${LANGS[myLang()].name} voice is installed on this system — showing captions only. Add one in your OS speech settings.`);
    }
    return;
  }
  let first = true;
  pendingResults.set(msg.id, (m) => {
    if (m.type !== 'audio') return;
    playback.enqueuePCM(m.audio, m.sampling_rate, first ? { onStart } : {});
    first = false;
    if (m.last) pendingResults.delete(msg.id);
  });
  voiceWorker.postMessage({ type: 'speak', id: msg.id, text: msg.translation, lang: myLang() });
}

function recordLatency(senderMs, receiverMs) {
  const oneWay = state.rttMs ? Math.round(state.rttMs / 2) : 0;
  const total = (senderMs || 0) + oneWay + receiverMs;
  state.latency.push(total);
  if (state.latency.length > 20) state.latency.shift();
  const avg = Math.round(state.latency.reduce((a, b) => a + b, 0) / state.latency.length);
  $('#latency').textContent = `${total} ms (avg ${avg}) · speech-end → translated voice`;
  $('#latency-detail').textContent = `their device ${senderMs} ms · network ${oneWay} ms · my voice ${receiverMs} ms`;
}

// ---------------------------------------------------------------- UI helpers
function addBubble(who, id, text, translation) {
  const el = document.createElement('div');
  el.className = `bubble ${who}`;
  el.id = `b-${id}`;
  el.innerHTML = '<div class="tr"></div><div class="orig"></div>';
  $('#captions').appendChild(el);
  updateBubble(el, text, translation);
  return el;
}
function updateBubble(el, text, translation) {
  const who = el.classList.contains('me') ? 'me' : 'them';
  // For the other person, the translation (my language) is the headline.
  el.querySelector('.tr').textContent = who === 'them' ? translation : text;
  el.querySelector('.orig').textContent = who === 'them' ? text : translation;
  const box = $('#captions');
  box.scrollTop = box.scrollHeight;
  while (box.children.length > 60) box.firstChild.remove();
}

function renderProgress() {
  const box = $('#progress');
  box.innerHTML = '';
  for (const [key, files] of state.progress) {
    let loaded = 0, total = 0;
    for (const [l, t] of Object.values(files)) { loaded += l || 0; total += t || 0; }
    const pct = total ? Math.round((loaded / total) * 100) : 0;
    const row = document.createElement('div');
    row.className = 'prog';
    row.innerHTML = `<span>${labelFor(key)}</span><progress max="100" value="${pct}"></progress><span>${total ? `${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB` : 'cached / starting…'}</span>`;
    box.appendChild(row);
  }
  $('#join').disabled = !isCoreReady();
}

function labelFor(key) {
  if (key === 'asr') return 'Speech recognition';
  if (key.startsWith('mt:')) { const [a, b] = key.slice(3).split('-'); return `Translate ${LANGS[a].name} → ${LANGS[b].name}`; }
  if (key.startsWith('tts:')) return `${LANGS[key.slice(4)].name} voice`;
  return key;
}

function isCoreReady() {
  const tts = state.ready.has(`tts:${myLang()}`);
  if (useServerASR()) return tts;
  if (!localMT()) return tts && state.ready.has('asr');
  return tts && state.ready.has('asr') && state.ready.has(`mt:${myLang()}-${targetLang()}`);
}

function setSpeaking(on) {
  $('#me-tile').classList.toggle('speaking', on);
}

function toast(text) {
  const t = $('#toast');
  t.textContent = text;
  t.hidden = false;
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.hidden = true), 5000);
}

function renderLobby() {
  $('#room').value = state.room;
  document.querySelectorAll('input[name=role]').forEach((r) => (r.checked = r.value === state.role));
  document.querySelectorAll('input[name=lang]').forEach((r) => (r.checked = r.value === state.intlLang));
  $('#lang-pick').hidden = state.role !== 'intl';
  $('#mode').value = state.mode;
  $('#headphones').checked = state.headphones;
  $('#asr-tier').value = asrTier();
  $('#mt-profile').value = state.mtProfile;
  $('#prepare').disabled = !state.role;
  $('#plan').innerHTML = state.role
    ? planSummary().map(([k, v]) => `<div><b>${k}</b><span>${v}</span></div>`).join('')
    : '';
}

function shareLink() {
  const other = state.role === 'zh' ? 'intl' : 'zh';
  const u = new URL(location.href);
  u.search = new URLSearchParams({ room: state.room, role: other }).toString();
  return u.toString();
}

// ---------------------------------------------------------------- lobby actions
document.querySelectorAll('input[name=role]').forEach((r) => r.addEventListener('change', () => { state.role = r.value; renderLobby(); }));
document.querySelectorAll('input[name=lang]').forEach((r) => r.addEventListener('change', () => { state.intlLang = r.value; renderLobby(); }));
$('#mt-profile').addEventListener('change', (e) => { state.mtProfile = e.target.value; localStorage.setItem('bc.mt', state.mtProfile); renderLobby(); });
$('#mode').addEventListener('change', (e) => { state.mode = e.target.value; localStorage.setItem('bc.mode', state.mode); renderLobby(); });
$('#asr-tier').addEventListener('change', (e) => { state.asrTier = e.target.value; localStorage.setItem('bc.asr', state.asrTier); renderLobby(); });
$('#headphones').addEventListener('change', (e) => { state.headphones = e.target.checked; localStorage.setItem('bc.headphones', state.headphones ? '1' : '0'); });
$('#room').addEventListener('input', (e) => (state.room = e.target.value.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64)));

$('#prepare').addEventListener('click', async () => {
  $('#prepare').disabled = true;
  document.querySelectorAll('#lobby fieldset').forEach((f) => (f.disabled = true));
  try {
    localStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
    });
    $('#local-video').srcObject = localStream;
    $('#preview').hidden = false;
    $('#share').value = shareLink();
    $('#share-row').hidden = false;
    renderProgress();
    await prepareModels();
    $('#join').disabled = false;
    $('#join').textContent = 'Join call';
  } catch (err) {
    toast(err.name === 'NotAllowedError' ? 'Camera/microphone permission is required.' : `Setup failed: ${err.message}`);
    $('#prepare').disabled = false;
    document.querySelectorAll('#lobby fieldset').forEach((f) => (f.disabled = false));
  }
});

$('#copy').addEventListener('click', () => navigator.clipboard.writeText($('#share').value).then(() => toast('Invite link copied')));

$('#join').addEventListener('click', async () => {
  await playback.resume();
  history.replaceState(null, '', `?room=${state.room}&role=${state.role}${state.role === 'intl' ? `&lang=${state.intlLang}` : ''}`);
  $('#lobby').hidden = true;
  $('#call').hidden = false;
  $('#me-video').srcObject = localStream;
  $('#my-lang').textContent = LANGS[myLang()].label;
  $('#lang-switch').hidden = state.role !== 'intl';
  syncLangButtons();

  call = new Call({ room: state.room, role: state.role, lang: myLang(), name: LANGS[myLang()].name, iceServers: state.iceServers });
  call.addEventListener('status', (e) => ($('#status').textContent = e.detail.text));
  call.addEventListener('fatal', (e) => { toast(e.detail.message); $('#status').textContent = e.detail.message; });
  call.addEventListener('peer', (e) => onPeer(e.detail));
  call.addEventListener('peer-left', () => { $('#peer-lang').textContent = '—'; $('#them-video').srcObject = null; });
  call.addEventListener('remote-stream', (e) => {
    const v = $('#them-video');
    v.srcObject = e.detail;
    v.play().catch(() => {});
    playback.attachRemote(v);
  });
  call.addEventListener('data', (e) => onPeerData(e.detail));
  call.addEventListener('state', (e) => ($('#conn').textContent = e.detail));
  await call.start(localStream);

  capture = new SpeechCapture(localStream.getAudioTracks()[0]);
  capture.addEventListener('speechstart', () => setSpeaking(true));
  capture.addEventListener('misfire', () => setSpeaking(false));
  capture.addEventListener('segment', (e) => onSegment(e.detail));
  await capture.start();
  playback.addEventListener('playing', (e) => {
    $('#them-tile').classList.toggle('speaking', e.detail);
    if (!state.headphones) capture.setGated(e.detail);
  });

  setInterval(async () => {
    const s = await call.stats();
    if (s?.rttMs != null) { state.rttMs = s.rttMs; $('#rtt').textContent = `${s.rttMs} ms`; }
  }, 2000);
});

async function onPeer(peer) {
  const prev = state.peerLang;
  state.peerLang = peer.lang;
  $('#peer-lang').textContent = LANGS[peer.lang].label;
  $('#status').textContent = '';
  if (state.role === 'zh' && prev !== peer.lang && localMT()) {
    const key = `mt:zh-${peer.lang}`;
    if (!state.ready.has(key)) {
      toast(`They switched to ${LANGS[peer.lang].name} — loading translator…`);
      renderProgress();
      await loadMT('zh', peer.lang).catch(() => {});
    }
  }
}

// ---------------------------------------------------------------- in-call controls
function syncLangButtons() {
  document.querySelectorAll('#lang-switch button').forEach((b) => b.classList.toggle('on', b.dataset.lang === state.intlLang));
}
document.querySelectorAll('#lang-switch button').forEach((b) => b.addEventListener('click', async () => {
  const lang = b.dataset.lang;
  if (lang === state.intlLang) return;
  state.intlLang = lang;
  syncLangButtons();
  $('#my-lang').textContent = LANGS[lang].label;
  call.setLang(lang);
  playback.stopAll();
  const jobs = [loadTTS(lang)];
  if (localMT()) jobs.push(loadMT(lang, 'zh'));
  if (jobs.some(() => true)) renderProgress();
  await Promise.all(jobs).catch((err) => toast(err.message));
}));

$('#mic').addEventListener('click', (e) => {
  const on = e.currentTarget.classList.toggle('off');
  localStream.getAudioTracks().forEach((t) => (t.enabled = !on));
  capture?.setMuted(on);
});
$('#cam').addEventListener('click', (e) => {
  const off = e.currentTarget.classList.toggle('off');
  localStream.getVideoTracks().forEach((t) => (t.enabled = !off));
});
$('#original').addEventListener('input', (e) => playback.setOriginalLevel(Number(e.target.value) / 100));
$('#hangup').addEventListener('click', () => {
  call?.hangup();
  capture?.destroy();
  localStream?.getTracks().forEach((t) => t.stop());
  location.href = location.pathname;
});

// ---------------------------------------------------------------- boot
(async () => {
  try {
    const cfg = await fetch('/api/config').then((r) => r.json());
    state.iceServers = cfg.iceServers;
    state.serverInference = cfg.serverInference;
    $('#mode option[value=server]').disabled = !cfg.serverInference;
    if (!cfg.serverInference && state.mode === 'server') state.mode = 'auto';
  } catch {
    state.iceServers = [{ urls: 'stun:stun.l.google.com:19302' }];
  }
  if (!navigator.gpu) $('#gpu-note').hidden = false;
  renderLobby();
})();

window.__bridgecall = { state, speechWorker, voiceWorker, playback, get call() { return call; }, get capture() { return capture; } }; // debugging/tests
