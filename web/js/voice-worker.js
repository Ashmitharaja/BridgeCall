// Voice worker: translated text from the peer -> speech in MY language (MMS-TTS int8).
// Separate from the speech worker so hearing and speaking never wait on each other.
import { ttsModel } from './config.js';
import { loadPipeline, splitSentences } from './model-loader.js';

const post = (m, transfer) => self.postMessage(m, transfer || []);
// Warm-up text must be in the model's own script: MMS tokenizers drop every character
// outside their vocabulary, and an empty input crashes the ONNX session.
const WARMUP = { en: 'Hello.', ta: 'வணக்கம்.' };
const SPEAKABLE = { en: /[a-z0-9]/i, ta: /[\u0B80-\u0BFF0-9]/ };
const queue = [];
let device = 'wasm';
let busy = false;

async function handle(msg) {
  if (msg.type === 'init') {
    device = msg.device === 'webgpu' && navigator.gpu ? 'webgpu' : 'wasm';
    return post({ type: 'init', device });
  }
  if (msg.type === 'load') {
    const spec = ttsModel(msg.lang, device);
    if (spec.webspeech) return post({ type: 'ready', key: `tts:${msg.lang}` });
    const tts = await loadPipeline('text-to-speech', spec, `tts:${msg.lang}`, post);
    await tts(WARMUP[msg.lang]);
    return post({ type: 'ready', key: `tts:${msg.lang}` });
  }
  if (msg.type === 'speak') {
    const { id, text, lang } = msg;
    const tts = await loadPipeline('text-to-speech', ttsModel(lang, device), `tts:${lang}`, post);
    // Synthesize sentence by sentence and stream each chunk out: the listener hears the
    // first sentence while the rest is still being generated.
    const parts = splitSentences(text, 120).filter((p) => SPEAKABLE[lang].test(p));
    if (!parts.length) return post({ type: 'audio', id, seq: 0, last: true, audio: new Float32Array(0), sampling_rate: 16000, tts_ms: 0 });
    for (let i = 0; i < parts.length; i++) {
      const t0 = performance.now();
      const out = await tts(parts[i]);
      const audio = out.data ?? out.audio;
      post({ type: 'audio', id, seq: i, last: i === parts.length - 1, audio, sampling_rate: out.sampling_rate,
        tts_ms: Math.round(performance.now() - t0) }, [audio.buffer]);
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
      post({ type: 'error', id: msg.id, key: msg.type === 'load' ? `tts:${msg.lang}` : undefined, message: String(err?.message || err) });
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
  return msg.lang ? `tts:${msg.lang}` : undefined;
}
