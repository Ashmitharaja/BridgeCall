"""Server-side text-to-speech, all ONNX on CPU (fast enough for real time: RTF ~0.05-0.2).

* Tamil   - Meta MMS-TTS (VITS), our ONNX export: AshmithaRaja/mms-tts-tam-onnx
* English - Piper en_US-lessac-medium (VITS, clearer than MMS English)
* Chinese - Piper zh_CN-huayan-medium (MMS has no Mandarin voice)

Voices are downloaded once from the Hugging Face Hub into MODEL_CACHE.
"""
from __future__ import annotations

import io
import logging
import os
import re
import threading
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger("bridgecall.tts")

PIPER_REPO = "rhasspy/piper-voices"
VOICES = {
    "ta": ("mms", os.getenv("TTS_TA_REPO", "AshmithaRaja/mms-tts-tam-onnx")),
    "en": ("piper", os.getenv("TTS_EN_VOICE", "en/en_US/lessac/medium/en_US-lessac-medium.onnx")),
    "zh": ("piper", os.getenv("TTS_ZH_VOICE", "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx")),
}
MAX_CHARS = 600


def _threads() -> int:
    return max(1, min(4, (os.cpu_count() or 2) // 2))


class MMSVoice:
    """VITS exported to ONNX (input_ids -> waveform), tokenised exactly like transformers' VitsTokenizer."""

    def __init__(self, repo: str, cache_dir: str):
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from transformers import VitsTokenizer

        path = Path(repo) if Path(repo).is_dir() else Path(snapshot_download(
            repo, cache_dir=cache_dir, allow_patterns=["*.json", "onnx/model.onnx"]))
        so = ort.SessionOptions()
        so.intra_op_num_threads = _threads()
        self.sess = ort.InferenceSession(str(path / "onnx" / "model.onnx"), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.tok = VitsTokenizer.from_pretrained(str(path))
        cfg = __import__("json").loads((path / "config.json").read_text(encoding="utf-8"))
        self.sample_rate = int(cfg.get("sampling_rate", 16000))

    def synthesize(self, text: str) -> np.ndarray:
        ids = self.tok(text, return_tensors="np")["input_ids"].astype(np.int64)
        if ids.shape[1] < 3:  # nothing speakable after normalisation (VITS crashes on empty input)
            return np.zeros(0, dtype=np.float32)
        feeds = {"input_ids": ids}
        if "attention_mask" in self.inputs:
            feeds["attention_mask"] = np.ones_like(ids)
        return np.asarray(self.sess.run(None, feeds)[0], dtype=np.float32).reshape(-1)


class PiperTTS:
    def __init__(self, file: str, cache_dir: str):
        from huggingface_hub import hf_hub_download
        from piper import PiperVoice

        model = file if Path(file).is_file() else hf_hub_download(PIPER_REPO, file, cache_dir=cache_dir)
        if not Path(file).is_file():
            hf_hub_download(PIPER_REPO, file + ".json", cache_dir=cache_dir)
        self.voice = PiperVoice.load(model)
        self.sample_rate = int(self.voice.config.sample_rate)

    def synthesize(self, text: str) -> np.ndarray:
        chunks = [c.audio_float_array for c in self.voice.synthesize(text)]
        return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, dtype=np.float32)


_SPEAKABLE = re.compile(r"[\w\u0B80-\u0BFF\u4E00-\u9FFF]", re.UNICODE)


class TTSService:
    def __init__(self, cache_dir: str, langs: tuple[str, ...] = ("ta", "en", "zh")):
        self.cache_dir = cache_dir
        self.langs = langs
        self.voices: dict[str, MMSVoice | PiperTTS] = {}
        self._locks = {lang: threading.Lock() for lang in langs}  # ORT sessions are reused per voice

    def load(self) -> None:
        for lang in self.langs:
            kind, ref = VOICES[lang]
            self.voices[lang] = MMSVoice(ref, self.cache_dir) if kind == "mms" else PiperTTS(ref, self.cache_dir)
            self.synthesize("வணக்கம்" if lang == "ta" else "你好" if lang == "zh" else "Hello", lang)  # warm up
            log.info("TTS %s ready (%s, %d Hz)", lang, ref, self.voices[lang].sample_rate)

    def synthesize(self, text: str, lang: str) -> tuple[np.ndarray, int]:
        """Returns (float32 mono audio, sample_rate). Empty audio for unspeakable text."""
        if lang not in self.voices:
            raise ValueError(f"no voice for {lang!r}")
        v = self.voices[lang]
        text = text.strip()[:MAX_CHARS]
        if not _SPEAKABLE.search(text):
            return np.zeros(0, dtype=np.float32), v.sample_rate
        with self._locks[lang]:
            audio = v.synthesize(text)
        peak = float(np.abs(audio).max()) if audio.size else 0.0
        if peak > 1.0:
            audio = audio / peak
        return audio, v.sample_rate


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def to_wav(audio: np.ndarray, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(to_pcm16(audio))
    return buf.getvalue()
