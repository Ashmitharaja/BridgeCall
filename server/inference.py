"""Server-side inference: batched Whisper ASR, batched NLLB translation and TTS.

The web app sends speech here and downloads no models itself; the same models back the
REST API (/api/v1/*) and offline batch jobs. Both models run on CTranslate2 with int8 weights (int8_float16 on
GPU), which gives TensorRT-class latency for these encoder-decoder models without an
engine build step. Heavy imports are lazy so the signaling server runs without them.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np

from .batching import DynamicBatcher

log = logging.getLogger("bridgecall.infer")

SAMPLE_RATE = 16_000
MAX_SECONDS = 30  # Whisper's window; the browser VAD cuts segments well below this

ASR_PROMPTS = {"zh": "以下是普通话的句子，使用简体中文。"}

# Whisper's stock phrases on silence/noise (learned from YouTube subtitles): never translate them.
HALLUCINATIONS = [
    re.compile(r"^(thank you|thanks for watching|subtitles by.*|you)[.!]?$", re.I),
    re.compile(r"字幕|谢谢观看|謝謝觀看|请不吝|請不吝|订阅|訂閱|明镜|明鏡"),
    re.compile(r"^[\s.,!?。，！？…-]*$"),
]

# App language code -> (Whisper code, NLLB code)
LANGS = {"zh": ("zh", "zho_Hans"), "en": ("en", "eng_Latn"), "ta": ("ta", "tam_Taml")}


@dataclass
class Settings:
    device: str = os.getenv("INFER_DEVICE", "auto")  # auto | cuda | cpu
    asr_model: str = os.getenv("ASR_MODEL", "")  # empty -> large-v3-turbo on GPU, small on CPU
    mt_model: str = os.getenv("MT_MODEL", "JustFrederik/nllb-200-distilled-600M-ct2-int8")
    mt_tokenizer: str = os.getenv("MT_TOKENIZER", "facebook/nllb-200-distilled-600M")
    max_batch: int = int(os.getenv("MAX_BATCH", "16"))
    max_wait_ms: float = float(os.getenv("MAX_WAIT_MS", "15"))
    cache_dir: str = os.getenv("MODEL_CACHE", str(Path(__file__).resolve().parent.parent / "models" / "server"))


def _resolve_device(pref: str) -> tuple[str, str]:
    import ctranslate2

    cuda = ctranslate2.get_cuda_device_count() > 0
    device = "cuda" if (pref == "cuda" or (pref == "auto" and cuda)) else "cpu"
    return device, ("int8_float16" if device == "cuda" else "int8")


class WhisperASR:
    def __init__(self, s: Settings, device: str, compute_type: str):
        import ctranslate2
        import tokenizers
        from faster_whisper.feature_extractor import FeatureExtractor
        from faster_whisper.utils import download_model

        name = s.asr_model or ("large-v3-turbo" if device == "cuda" else "small")
        path = Path(download_model(name, cache_dir=s.cache_dir))
        self.model = ctranslate2.models.Whisper(str(path), device=device, compute_type=compute_type,
                                                inter_threads=1, intra_threads=max(1, (os.cpu_count() or 4) // 2))
        self.fe = FeatureExtractor(feature_size=self.model.n_mels)
        self.hf_tok = tokenizers.Tokenizer.from_file(str(path / "tokenizer.json"))
        self.name = name
        log.info("ASR %s on %s/%s", name, device, compute_type)

    @lru_cache(maxsize=8)
    def _tok(self, lang: str):
        from faster_whisper.tokenizer import Tokenizer

        return Tokenizer(self.hf_tok, self.model.is_multilingual, task="transcribe", language=lang)

    def transcribe_batch(self, lang: str, audios: Sequence[np.ndarray]) -> list[str]:
        import ctranslate2

        frames = MAX_SECONDS * SAMPLE_RATE // self.fe.hop_length
        feats = []
        for a in audios:
            f = self.fe(a[: MAX_SECONDS * SAMPLE_RATE].astype(np.float32))[:, :frames]
            feats.append(np.pad(f, ((0, 0), (0, frames - f.shape[1]))) if f.shape[1] < frames else f)
        tok = self._tok(lang)
        prompt = list(tok.sot_sequence) + [tok.no_timestamps]
        if lang in ASR_PROMPTS:  # previous-text prompt steers the script (Whisper defaults to Traditional Chinese)
            prompt = [tok.sot_prev] + tok.encode(ASR_PROMPTS[lang]) + prompt
        out = self.model.generate(
            ctranslate2.StorageView.from_array(np.ascontiguousarray(np.stack(feats), dtype=np.float32)),
            [prompt] * len(feats), beam_size=1, max_length=224, suppress_blank=True,
            return_no_speech_prob=True, repetition_penalty=1.1, no_repeat_ngram_size=4,
        )
        texts = []
        for r in out:
            if r.no_speech_prob > 0.6:
                texts.append("")
                continue
            ids = [t for t in r.sequences_ids[0] if t < tok.eot]
            text = tok.decode(ids).strip()
            texts.append("" if any(h.search(text) for h in HALLUCINATIONS) else text)
        return texts


class NLLBTranslator:
    """One multilingual model serves every direction, so batches can mix language pairs."""

    def __init__(self, s: Settings, device: str, compute_type: str):
        import ctranslate2
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        path = s.mt_model if Path(s.mt_model).is_dir() else snapshot_download(s.mt_model, cache_dir=s.cache_dir)
        self.model = ctranslate2.Translator(path, device=device, compute_type=compute_type,
                                            inter_threads=1, intra_threads=max(1, (os.cpu_count() or 4) // 2))
        self.tok = AutoTokenizer.from_pretrained(s.mt_tokenizer, cache_dir=s.cache_dir)
        log.info("MT %s on %s/%s", s.mt_model, device, compute_type)

    def translate_batch(self, items: Sequence[tuple[str, str, str]]) -> list[str]:
        """items: (text, src_app_lang, tgt_app_lang)."""
        sources, prefixes, keep = [], [], []
        for i, (text, src, tgt) in enumerate(items):
            if not text.strip():
                continue
            self.tok.src_lang = LANGS[src][1]
            sources.append(self.tok.convert_ids_to_tokens(self.tok.encode(text)))
            prefixes.append([LANGS[tgt][1]])
            keep.append(i)
        out = [""] * len(items)
        if not sources:
            return out
        res = self.model.translate_batch(sources, target_prefix=prefixes, beam_size=2, max_decoding_length=256,
                                         max_batch_size=64, repetition_penalty=1.1)
        for i, r in zip(keep, res):
            toks = r.hypotheses[0][1:]  # drop the forced language token
            text = self.tok.decode(self.tok.convert_tokens_to_ids(toks), skip_special_tokens=True).strip()
            out[i] = zh_punct(text) if items[i][2] == "zh" else text
        return out


_ZH_PUNCT = [(re.compile(r",\s*"), "，"), (re.compile(r"\?\s*"), "？"), (re.compile(r"!\s*"), "！"),
             (re.compile(r";\s*"), "；"), (re.compile(r":\s*"), "："), (re.compile(r"\.(\s|$)"), "。")]


def zh_punct(s: str) -> str:
    """NLLB emits ASCII punctuation in Chinese; use full-width forms."""
    for pat, rep in _ZH_PUNCT:
        s = pat.sub(rep, s)
    return s


class InferenceService:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or Settings()
        self.asr: WhisperASR | None = None
        self.mt: NLLBTranslator | None = None
        self.tts = None  # TTSService
        self.asr_batcher = DynamicBatcher(self._asr_fn, max_batch=self.s.max_batch,
                                          max_wait_ms=self.s.max_wait_ms, name="asr")
        self.mt_batcher = DynamicBatcher(self._mt_fn, max_batch=self.s.max_batch * 2,
                                         max_wait_ms=self.s.max_wait_ms, name="mt")
        self.device = "unloaded"

    def load(self) -> None:
        device, ct = _resolve_device(self.s.device)
        self.device = f"{device}/{ct}"
        self.asr = WhisperASR(self.s, device, ct)
        self.mt = NLLBTranslator(self.s, device, ct)
        # Warm up both so the first real request doesn't pay graph/allocator setup.
        self.asr.transcribe_batch("en", [np.zeros(SAMPLE_RATE, dtype=np.float32)])
        self.mt.translate_batch([("hello", "en", "zh")])
        if os.getenv("ENABLE_TTS", "1") == "1":
            from .tts import TTSService

            self.tts = TTSService(self.s.cache_dir)
            self.tts.load()

    def start(self) -> None:
        self.asr_batcher.start()
        self.mt_batcher.start()

    async def stop(self) -> None:
        await self.asr_batcher.stop()
        await self.mt_batcher.stop()

    def _asr_fn(self, lang, audios):
        return self.asr.transcribe_batch(lang, audios)

    def _mt_fn(self, _key, items):
        return self.mt.translate_batch(items)

    async def speech_to_translation(self, audio: np.ndarray, src: str, tgt: str) -> dict:
        if src not in LANGS or tgt not in LANGS:
            raise ValueError("unsupported language")
        t0 = time.perf_counter()
        text = await self.asr_batcher.submit(LANGS[src][0], audio)
        t1 = time.perf_counter()
        translation = await self.mt_batcher.submit("nllb", (text, src, tgt)) if text else ""
        t2 = time.perf_counter()
        return {"text": text, "translation": translation,
                "timings": {"asr_ms": round((t1 - t0) * 1000), "mt_ms": round((t2 - t1) * 1000)}}

    async def translate_text(self, text: str, src: str, tgt: str) -> str:
        if src not in LANGS or tgt not in LANGS:  # validate before batching: one bad item must not fail a batch
            raise ValueError("unsupported language")
        return await self.mt_batcher.submit("nllb", (text, src, tgt))

    async def speak(self, text: str, lang: str) -> tuple[np.ndarray, int]:
        if self.tts is None:
            raise ValueError("text-to-speech is disabled on this server")
        if lang not in LANGS:
            raise ValueError("unsupported language")
        return await asyncio.to_thread(self.tts.synthesize, text, lang)

    async def transcribe(self, audio: np.ndarray, lang: str) -> str:
        if lang not in LANGS:
            raise ValueError("unsupported language")
        return await self.asr_batcher.submit(LANGS[lang][0], audio)

    async def speech_to_speech(self, audio: np.ndarray, src: str, tgt: str) -> dict:
        res = await self.speech_to_translation(audio, src, tgt)
        t0 = time.perf_counter()
        wav, sr = await self.speak(res["translation"], tgt) if res["translation"] else (np.zeros(0, np.float32), 16000)
        res["timings"]["tts_ms"] = round((time.perf_counter() - t0) * 1000)
        return {**res, "audio": wav, "sample_rate": sr}

    def stats(self) -> dict:
        return {"device": self.device, "tts": sorted(self.tts.voices) if self.tts else [], "asr": self.asr_batcher.stats, "mt": self.mt_batcher.stats,
                "queued": self.asr_batcher.pending() + self.mt_batcher.pending()}


def pcm16_to_float(buf: bytes) -> np.ndarray:
    return np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
