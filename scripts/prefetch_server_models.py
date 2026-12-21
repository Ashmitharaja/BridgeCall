"""Download every server model into MODEL_CACHE (run at image build so containers start offline)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from server.inference import Settings  # noqa: E402
from server.tts import TTSService  # noqa: E402

s = Settings()
from faster_whisper.utils import download_model  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

asr = s.asr_model or ("large-v3-turbo" if os.getenv("INFER_DEVICE", "auto") == "cuda" else "small")
print("ASR ->", download_model(asr, cache_dir=s.cache_dir))
print("MT  ->", snapshot_download(s.mt_model, cache_dir=s.cache_dir))
AutoTokenizer.from_pretrained(s.mt_tokenizer, cache_dir=s.cache_dir)
TTSService(s.cache_dir).load()
print("TTS -> ta, en, zh")
