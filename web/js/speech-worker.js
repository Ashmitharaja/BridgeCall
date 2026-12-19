// Speech worker: my voice -> text (Whisper, WebGPU) -> peer's language (opus-mt / NLLB).
// Runs off the main thread so video and UI never stutter during inference.
import { asrModel, mtModel, LANGS, HALLUCINATIONS } from './config.js';
import { loadPipeline, hasF16, splitSentences } from './model-loader.js';

const post = (m, transfer) => self.postMessage(m, transfer || []);
let device = 'wasm';
let f16 = false;
let tier = 'accurate';
let profile = 'quality';
const queue = [];
let busy = false;

function asrSpec() {
  return asrModel(device, f16, tier);
}

async function getASR() {
  return loadPipeline('automatic-speech-recognition', asrSpec(), 'asr', post);
}

async function getMT(src, tgt) {
  return loadPipeline('translation', mtModel(src, tgt, profile), mtKey(src, tgt), post);
}

async function translate(text, src, tgt) {
  if (!text || src === tgt) return text;
  const spec = mtModel(src, tgt, profile);
  const mt = await getMT(src, tgt);
  const sentences = splitSentences(text);
  // Batched: all sentences of the utterance go through the model in one call.
  const opts = spec.nllb ? { src_lang: LANGS[src].nllb, tgt_lang: LANGS[tgt].nllb, max_new_tokens: 256 } : { max_new_tokens: 256 };
  const out = await mt(sentences, opts);
  const joined = (Array.isArray(out) ? out : [out]).map((o) => o.translation_text.trim()).join(tgt === 'zh' ? '' : ' ');
  return tgt === 'zh' ? zhPunct(joined) : joined;
}

// NLLB emits ASCII punctuation in Chinese; full-width reads (and is spoken) naturally.
function zhPunct(s) {
  return s.replace(/,\s*/g, '，').replace(/\?\s*/g, '？').replace(/!\s*/g, '！').replace(/;\s*/g, '；').replace(/:\s*/g, '：')
    .replace(/\.(\s|$)/g, '。');
}

function rms(a) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * a[i];
  return Math.sqrt(s / a.length);
}

async function handle(msg) {
  switch (msg.type) {
    case 'init': {
      device = msg.device === 'webgpu' && navigator.gpu ? 'webgpu' : 'wasm';
      tier = msg.tier || 'accurate';
      profile = msg.profile || 'quality';
      f16 = device === 'webgpu' && (await hasF16());
      post({ type: 'init', device, f16, asr: asrSpec() });
      return;
    }
    case 'load': {
      if (msg.kind === 'asr') {
        const asr = await getASR();
        // Warm-up compiles the WebGPU shaders now instead of on the first real sentence.
        await asr(new Float32Array(16000), { language: 'english', task: 'transcribe', max_new_tokens: 4 });
        post({ type: 'ready', key: 'asr' });
      } else if (msg.kind === 'mt') {
        const key = mtKey(msg.src, msg.tgt);
        await getMT(msg.src, msg.tgt);
        await translate({ zh: '你好。', en: 'Hello.', ta: 'வணக்கம்.' }[msg.src], msg.src, msg.tgt);
        post({ type: 'ready', key });
      }
      return;
    }
    case 'translate': {
      // Text-only path (used to re-translate after a language switch, and for tests).
      const translation = await translate(msg.text, msg.src, msg.tgt);
      post({ type: 'translated', id: msg.id, translation });
      return;
    }
    case 'speech': {
      const { id, audio, src, tgt } = msg;
      const t0 = performance.now();
      if (rms(audio) < 0.004) return post({ type: 'dropped', id, reason: 'silence' });
      const asr = await getASR();
      const res = await asr(audio, { language: LANGS[src].whisper, task: 'transcribe', max_new_tokens: 160 });
      const text = (res.text || '').trim();
      const t1 = performance.now();
      if (!text || HALLUCINATIONS.some((r) => r.test(text))) return post({ type: 'dropped', id, reason: 'empty', text });
      post({ type: 'transcript', id, text, src, asr_ms: Math.round(t1 - t0) });
      // skipMT: the app translates the text on the GPU server instead.
      const translation = msg.skipMT ? '' : await translate(text, src, tgt);
      post({ type: 'result', id, text, translation, src, tgt,
        timings: { asr_ms: Math.round(t1 - t0), mt_ms: Math.round(performance.now() - t1), audio_ms: Math.round(audio.length / 16) } });
      return;
    }
  }
}

async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const msg = queue.shift();
    try {
      await handle(msg);
    } catch (err) {
      post({ type: 'error', id: msg.id, key: loadKey(msg),
        message: String(err?.message || err) });
    }
  }
  busy = false;
}

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.type === 'load' || msg.type === 'init') {
    // Model downloads run beside the work queue so a background preload never delays speech.
    handle(msg).catch((err) => post({ type: 'error', key: loadKey(msg), message: String(err?.message || err) }));
    return;
  }
  queue.push(msg);
  pump();
};

function loadKey(msg) {
  return msg.kind === 'asr' ? 'asr' : msg.kind === 'mt' ? mtKey(msg.src, msg.tgt) : undefined;
}

// Readiness key the app waits on; the same NLLB instance backs every pair it serves.
function mtKey(src, tgt) {
  return `mt:${src}-${tgt}`;
}
