"""Export a Meta MMS-TTS (VITS) checkpoint to a Transformers.js-ready ONNX folder.

Hugging Face has browser-ready ONNX builds of MMS-TTS for English (Xenova/mms-tts-eng)
but not for Tamil, so we build one:

    python scripts/export_mms_tts.py --model facebook/mms-tts-tam --out models/web/bridgecall/mms-tts-tam

Output layout (what Transformers.js expects):
    config.json, tokenizer.json, tokenizer_config.json, vocab.json, ...
    onnx/model.onnx            fp32
    onnx/model_quantized.onnx  int8 weights (~4x smaller), the default the browser loads
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download


class VitsWaveform(torch.nn.Module):
    """input_ids -> waveform, with the noise scales baked in like the Xenova exports."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).waveform


def build_tokenizer_json(vocab: dict[str, int], pad: str, unk: str) -> dict:
    """Mirror the tokenizer.json layout Xenova uses for MMS (VitsTokenizer).

    The normalizer lowercases, drops out-of-vocab characters, then interleaves the pad
    token between characters (VITS `add_blank`), exactly like VitsTokenizer in Python.
    """
    chars = "".join(re.escape(c) for c in vocab if len(c) == 1)
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": vocab.get(unk, len(vocab)), "content": unk, "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True}
        ],
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Lowercase"},
                {"type": "Replace", "pattern": {"Regex": f"[^{chars}]"}, "content": ""},
                {"type": "Strip", "strip_left": True, "strip_right": True},
                {"type": "Replace", "pattern": {"Regex": "(?=.)|(?<!^)$"}, "content": pad},
            ],
        },
        "pre_tokenizer": {"type": "Split", "pattern": {"Regex": ""}, "behavior": "Isolated", "invert": False},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": unk},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/mms-tts-tam")
    ap.add_argument("--out", default="models/web/bridgecall/mms-tts-tam")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    from transformers import VitsModel, VitsTokenizer

    src = Path(snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors"]))
    out = Path(args.out)
    (out / "onnx").mkdir(parents=True, exist_ok=True)

    model = VitsModel.from_pretrained(src).eval()
    tok = VitsTokenizer.from_pretrained(src)

    # Copy configs, then write the fast-tokenizer JSON Transformers.js needs.
    for name in ["config.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json"]:
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    vocab = json.loads((src / "vocab.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((src / "tokenizer_config.json").read_text(encoding="utf-8"))
    pad, unk = tok_cfg.get("pad_token", "k"), tok_cfg.get("unk_token", "<unk>")
    if unk not in vocab:
        vocab[unk] = len(vocab)
        (out / "added_tokens.json").write_text(json.dumps({unk: vocab[unk]}), encoding="utf-8")
    (out / "tokenizer.json").write_text(
        json.dumps(build_tokenizer_json(vocab, pad, unk), ensure_ascii=False), encoding="utf-8")
    # Make the copied tokenizer_config sane for JS (Python's sentinel max length overflows).
    tok_cfg["model_max_length"] = 4096
    (out / "tokenizer_config.json").write_text(json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    sample = tok("வணக்கம், எப்படி இருக்கிறீர்கள்?", return_tensors="pt")
    wrapper = VitsWaveform(model)
    fp32 = out / "onnx" / "model.onnx"
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32),
        input_names=["input_ids", "attention_mask"],
        output_names=["waveform"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "waveform": {0: "batch", 1: "samples"},
        },
        opset_version=args.opset,
        dynamo=False,  # VITS has data-dependent duration upsampling; the tracer handles it.
    )

    from onnxruntime.quantization import QuantType, quantize_dynamic

    q8 = out / "onnx" / "model_quantized.onnx"
    quantize_dynamic(str(fp32), str(q8), weight_type=QuantType.QUInt8, per_channel=True, reduce_range=True,
                     op_types_to_quantize=["MatMul", "Gemm", "Conv", "ConvTranspose"])
    for f in (fp32, q8):
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
