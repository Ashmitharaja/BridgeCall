// Model registry. Every choice here was ranked by Hugging Face downloads + likes among
// models that (a) cover the language pair and (b) have a browser-ready ONNX build.
// Sizes are the actual download for the dtype chosen (first visit only; cached after).

export const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
export const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
export const VAD_URL = 'https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/';

export const LANGS = {
  zh: { label: '中文', name: 'Chinese', whisper: 'chinese', nllb: 'zho_Hans', bcp47: 'zh-CN' },
  en: { label: 'English', name: 'English', whisper: 'english', nllb: 'eng_Latn', bcp47: 'en-US' },
  ta: { label: 'தமிழ்', name: 'Tamil', whisper: 'tamil', nllb: 'tam_Taml', bcp47: 'ta-IN' },
};

// Speech recognition: OpenAI Whisper (onnx-community exports). Encoder fp16 (it is very
// sensitive to quantization), decoder 4-bit. Measured on an Intel Iris Xe iGPU for a 5 s
// utterance: whisper-base q4 ~1.0 s, whisper-small q4 ~1.9 s, whisper-base fp32 ~2.8 s.
// Discrete GPUs are ~5-8x faster. "accurate" matters most for Tamil and Chinese.
export function asrModel(device, f16, tier = 'accurate') {
  if (device === 'webgpu') {
    const small = tier === 'accurate';
    return {
      id: small ? 'onnx-community/whisper-small' : 'onnx-community/whisper-base', // openai/whisper-small: 5.5M downloads
      device: 'webgpu',
      dtype: { encoder_model: f16 ? 'fp16' : 'fp32', decoder_model_merged: 'q4' },
      approxMB: small ? (f16 ? 410 : 586) : (f16 ? 165 : 206),
    };
  }
  return {
    id: 'onnx-community/whisper-base', // CPU/WASM fallback: int8 is smallest+fastest here
    device: 'wasm',
    dtype: { encoder_model: 'q8', decoder_model_merged: 'q8' },
    approxMB: 77,
  };
}

export const defaultAsrTier = (lang) => (lang === 'en' ? 'fast' : 'accurate');

// Text translation. NLLB-200 distilled 600M (1,019 likes; the most-liked open MT model
// covering Tamil) is the default for every direction: it stays faithful on short phrases
// and one model serves zh<->en and zh<->ta, so switching language mid-call is instant.
// "lite" swaps in Marian opus-mt for zh<->en (113 MB vs 895 MB, faster) but opus-mt
// en->zh invents text on 1-3 word inputs ("Hello?" -> "喂？喂？来人啊？"), even in fp32.
// Runs on WASM int8: for small models it beat WebGPU (231 ms vs 822 ms per batch).
export function mtModel(src, tgt, profile = 'quality') {
  if (profile === 'lite') {
    if (src === 'zh' && tgt === 'en') return { id: 'Xenova/opus-mt-zh-en', dtype: 'q8', device: 'wasm', approxMB: 113 };
    if (src === 'en' && tgt === 'zh') return { id: 'Xenova/opus-mt-en-zh', dtype: 'q8', device: 'wasm', approxMB: 113 };
  }
  return { id: 'Xenova/nllb-200-distilled-600M', dtype: 'q8', device: 'wasm', approxMB: 895, nllb: true };
}

// Speech synthesis. Meta MMS-TTS (VITS). Measured in Chrome: WebGPU fp32 runs at 0.18x
// real time vs 1.4x for WASM int8, so GPU devices take the fp32 weights (cached after the
// first visit) and CPU-only devices take int8. (fp16 VITS exports break on
// RandomNormalLike, so there is no fp16 option.) Tamil is exported by
// scripts/export_mms_tts.py and served from /models. No compact open Chinese TTS has a
// browser build, so Chinese uses the platform voice (Web Speech API) – zero download.
export function ttsModel(lang, device = 'wasm') {
  const gpu = device === 'webgpu';
  const base = gpu ? { dtype: 'fp32', device: 'webgpu', approxMB: 114 } : { dtype: 'q8', device: 'wasm', approxMB: 38 };
  if (lang === 'en') return { id: 'Xenova/mms-tts-eng', ...base };
  if (lang === 'ta') return { id: 'bridgecall/mms-tts-tam', ...base, local: true };
  return { webspeech: true, approxMB: 0 };
}

// Voice activity detection tuned for conversation: end a turn after ~450 ms of silence.
export const VAD_OPTIONS = {
  model: 'v5',
  positiveSpeechThreshold: 0.5,
  negativeSpeechThreshold: 0.35,
  redemptionMs: 450,
  preSpeechPadMs: 250,
  minSpeechMs: 250,
};
export const MAX_SEGMENT_MS = 8000; // force-flush long monologues so captions keep flowing

// Whisper hallucinates these on silence/noise; never forward them.
export const HALLUCINATIONS = [
  /^(thank you|thanks for watching|subtitles by.*|you)[.!]?$/i,
  /字幕|谢谢观看|謝謝觀看|请不吝|請不吝|订阅|訂閱|明镜|明鏡/,
  /^[\s.,!?。，！？…-]*$/,
];
