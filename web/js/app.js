// BridgeCall controller: lobby -> server check -> call -> live speech translation.
//
// No AI runs in the browser. Each side sends ITS OWN speech to the BridgeCall server
// (Whisper -> NLLB, batched with everyone else's) and passes the text to the other person
// over the WebRTC data channel; the listener asks the server to voice it in THEIR language.
import { LANGS } from './config.js';
import { Call } from './rtc.js';
import { SpeechCapture, Playback } from './audio.js';
import { ServerInference } from './server-infer.js';

const $ = (s) => document.querySelector(s);
const params = new URLSearchParams(location.search);
const hash = new URLSearchParams(location.hash.slice(1)); // #k=<api key> in invite links (never sent to servers)

const state = {
  role: params.get('role') === 'zh' ? 'zh' : params.get('role') === 'intl' ? 'intl' : null,
  intlLang: params.get('lang') === 'ta' ? 'ta' : 'en',
  room: params.get('room') || randomRoom(),
  peerLang: null, // what the other person speaks/hears
  apiKey: hash.get('k') || localStorage.getItem('bc.key') || '',
  keyRequired: true,
  headphones: localStorage.getItem('bc.headphones') === '1',
  iceServers: [],
  segSeq: 0,
  latency: [],
};
if (hash.get('k')) {
  localStorage.setItem('bc.key', state.apiKey);
  history.replaceState(null, '', location.pathname + location.search); // keep the key out of the address bar
}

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

const myLang = () => (state.role === 'zh' ? 'zh' : state.intlLang);
const targetLang = () => (state.role === 'zh' ? state.peerLang || 'en' : 'zh');

function planSummary() {
  return [
    ['Speech recognition', 'Whisper · on the BridgeCall server'],
    ['Translation', 'NLLB-200 · on the BridgeCall server'],
    ['Voice', `${myLang() === 'ta' ? 'MMS Tamil' : 'Piper'} · on the BridgeCall server`],
    ['Downloads to this device', 'None'],
  ];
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
    res = await server.speechToTranslation(audio, src, tgt);
  } catch (err) {
    bubble.remove();
    toast(`Translation failed: ${err.message}`);
    return;
  }
  if (!res.text) {
    bubble.remove();
    return;
  }
  const processMs = Math.round(performance.now() - endedAt);
  updateBubble(bubble, res.text, res.translation);
  call.sendData({ t: 'seg', id, src, tgt, text: res.text, translation: res.translation, processMs });
  $('#device').textContent = `server · ASR ${res.timings?.asr_ms ?? '?'} ms · MT ${res.timings?.mt_ms ?? '?'} ms`;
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
  let first = true;
  try {
    await server.speak(msg.translation, myLang(), (audio, sr) => {
      playback.enqueuePCM(audio, sr, first ? { onStart } : {});
      first = false;
    });
  } catch (err) {
    toast(`Voice failed: ${err.message}`);
  }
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
  $('#api-key').value = state.apiKey;
  $('#key-row').hidden = !state.keyRequired;
  document.querySelectorAll('input[name=role]').forEach((r) => (r.checked = r.value === state.role));
  document.querySelectorAll('input[name=lang]').forEach((r) => (r.checked = r.value === state.intlLang));
  $('#lang-pick').hidden = state.role !== 'intl';
  $('#headphones').checked = state.headphones;
  $('#prepare').disabled = !state.role || (state.keyRequired && !state.apiKey);
  $('#plan').innerHTML = state.role
    ? planSummary().map(([k, v]) => `<div><b>${k}</b><span>${v}</span></div>`).join('')
    : '';
}

function shareLink() {
  const other = state.role === 'zh' ? 'intl' : 'zh';
  const u = new URL(location.href);
  u.search = new URLSearchParams({ room: state.room, role: other }).toString();
  u.hash = state.apiKey && $('#share-key').checked ? `k=${encodeURIComponent(state.apiKey)}` : '';
  return u.toString();
}

// ---------------------------------------------------------------- lobby actions
document.querySelectorAll('input[name=role]').forEach((r) => r.addEventListener('change', () => { state.role = r.value; renderLobby(); }));
document.querySelectorAll('input[name=lang]').forEach((r) => r.addEventListener('change', () => { state.intlLang = r.value; renderLobby(); }));
$('#api-key').addEventListener('input', (e) => {
  state.apiKey = e.target.value.trim();
  localStorage.setItem('bc.key', state.apiKey);
  server.setKey(state.apiKey);
  renderLobby();
});
$('#share-key').addEventListener('change', () => ($('#share').value = shareLink()));
$('#headphones').addEventListener('change', (e) => { state.headphones = e.target.checked; localStorage.setItem('bc.headphones', state.headphones ? '1' : '0'); });
$('#room').addEventListener('input', (e) => (state.room = e.target.value.replace(/[^A-Za-z0-9_-]/g, '').slice(0, 64)));

const AUDIO = { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 };

// Camera is optional: if it is busy or missing, the call continues with voice and captions.
async function openMedia() {
  try {
    return await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
      audio: AUDIO,
    });
  } catch (err) {
    if (!['NotReadableError', 'NotFoundError', 'OverconstrainedError', 'AbortError'].includes(err.name)) throw err;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: AUDIO });
    toast('Camera unavailable (in use by another app or tab?) — joining with voice only.');
    return stream;
  }
}

function mediaErrorText(err) {
  if (err.name === 'NotAllowedError') return 'Allow camera and microphone in the address bar, then try again.';
  if (err.name === 'NotReadableError')
    return 'Your microphone is in use by another app or tab (WhatsApp, Zoom, Teams, another BridgeCall tab). Close it and try again.';
  if (err.name === 'NotFoundError') return 'No microphone found. Plug one in and try again.';
  return `Setup failed: ${err.message}`;
}

$('#prepare').addEventListener('click', async () => {
  $('#prepare').disabled = true;
  document.querySelectorAll('#lobby fieldset').forEach((f) => (f.disabled = true));
  try {
    localStream = await openMedia();
    $('#local-video').srcObject = localStream;
    $('#preview').hidden = false;
    $('#share').value = shareLink();
    $('#share-row').hidden = false;
    $('#share-key-row').hidden = !state.apiKey;
    $('#join').textContent = 'Connecting to server…';
    server.setKey(state.apiKey);
    await server.connect();
    $('#join').disabled = false;
    $('#join').textContent = 'Join call';
  } catch (err) {
    toast(err instanceof DOMException ? mediaErrorText(err) : err.message);
    $('#join').textContent = 'Join call';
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

function onPeer(peer) {
  state.peerLang = peer.lang;
  $('#peer-lang').textContent = LANGS[peer.lang].label;
  $('#status').textContent = '';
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
server.addEventListener('closed', (e) => { if (call) toast(`${e.detail.message} — reconnecting…`); });
(async () => {
  try {
    const cfg = await fetch('/api/config').then((r) => r.json());
    state.iceServers = cfg.iceServers;
    state.keyRequired = cfg.keyRequired !== false;
    if (!cfg.serverInference) toast('This server has no translation models loaded.');
  } catch {
    state.iceServers = [{ urls: 'stun:stun.l.google.com:19302' }];
  }
  server.setKey(state.apiKey);
  renderLobby();
})();

window.__bridgecall = { state, server, playback, get call() { return call; }, get capture() { return capture; } }; // debugging/tests
