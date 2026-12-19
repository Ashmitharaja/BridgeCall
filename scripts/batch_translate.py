"""Offline batch speech translation through the same batched engine the server uses.

    python scripts/batch_translate.py --src zh --tgt ta clips/*.wav --out results.jsonl

Every file is submitted at once; the DynamicBatcher packs them into GPU batches.
Inputs: any format ffmpeg/soundfile can read is fine if `soundfile` is installed;
otherwise 16 kHz mono 16-bit WAV.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.inference import InferenceService, pcm16_to_float  # noqa: E402


def load_audio(path: Path) -> np.ndarray:
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        data = data.mean(axis=1)
        if sr != 16_000:
            idx = np.linspace(0, len(data) - 1, int(len(data) * 16_000 / sr))
            data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
        return data
    except ImportError:
        with wave.open(str(path)) as w:
            if w.getframerate() != 16_000 or w.getsampwidth() != 2 or w.getnchannels() != 1:
                raise SystemExit(f"{path}: need 16 kHz mono 16-bit WAV (or `pip install soundfile`)")
            return pcm16_to_float(w.readframes(w.getnframes()))


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--src", required=True, choices=["zh", "en", "ta"])
    ap.add_argument("--tgt", required=True, choices=["zh", "en", "ta"])
    ap.add_argument("--out", type=Path, default=Path("results.jsonl"))
    args = ap.parse_args()

    svc = InferenceService()
    await asyncio.to_thread(svc.load)
    svc.start()
    t0 = time.perf_counter()

    async def one(p: Path):
        try:
            return {"file": str(p), **await svc.speech_to_translation(load_audio(p), args.src, args.tgt)}
        except Exception as exc:  # noqa: BLE001
            return {"file": str(p), "error": str(exc)}

    results = await asyncio.gather(*(one(p) for p in args.files))
    await svc.stop()
    with args.out.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dt = time.perf_counter() - t0
    print(f"{len(results)} files in {dt:.1f}s · {svc.stats()} -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
