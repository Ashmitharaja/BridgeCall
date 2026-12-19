// Shared loader used by both workers: one place that knows how to fetch a pipeline,
// report progress, and pick local (/models) vs Hugging Face hosting.
import { TRANSFORMERS_URL } from './config.js';

const T = await import(TRANSFORMERS_URL);
export const { pipeline, env } = T;

env.localModelPath = '/models/';
env.useBrowserCache = true; // Cache Storage: models download once per browser
// Multi-threaded WASM (needs cross-origin isolation, which the server's COOP/COEP enable).
env.backends.onnx.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 4) >> 1)) : 1;

const cache = new Map();
let loadChain = Promise.resolve(); // downloads run one at a time; inference never waits on this

export function loadPipeline(task, spec, key, report) {
  const cacheKey = `${task}|${spec.id}|${spec.device}|${JSON.stringify(spec.dtype)}`;
  if (!cache.has(cacheKey)) {
    const p = (loadChain = loadChain.catch(() => {}).then(async () => {
      // Loads are serialized by loadChain, so toggling these globals is safe.
      env.allowLocalModels = !!spec.local;
      env.allowRemoteModels = !spec.local;
      const t0 = performance.now();
      const pipe = await pipeline(task, spec.id, {
        device: spec.device,
        dtype: spec.dtype,
        progress_callback: (p) => {
          if (p.status === 'progress') report({ type: 'progress', key, file: p.file, loaded: p.loaded, total: p.total });
        },
      });
      report({ type: 'loaded', key, ms: Math.round(performance.now() - t0) });
      return pipe;
    }));
    p.catch(() => cache.delete(cacheKey));
    cache.set(cacheKey, p);
  }
  return cache.get(cacheKey);
}

export async function hasF16() {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    return !!adapter?.features.has('shader-f16');
  } catch {
    return false;
  }
}

// Sentence splitter that works for CJK, Tamil and Latin punctuation.
export function splitSentences(text, maxLen = 180) {
  const parts = text.match(/[^。！？!?.;；\n]+[。！？!?.;；]*/g) || [text];
  const out = [];
  for (let p of parts.map((s) => s.trim()).filter(Boolean)) {
    while (p.length > maxLen) {
      const cut = Math.max(p.lastIndexOf('，', maxLen), p.lastIndexOf(',', maxLen), p.lastIndexOf(' ', maxLen));
      const at = cut > maxLen / 3 ? cut + 1 : maxLen;
      out.push(p.slice(0, at).trim());
      p = p.slice(at).trim();
    }
    if (p) out.push(p);
  }
  return out;
}
