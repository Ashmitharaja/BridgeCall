---
license: cc-by-nc-4.0
language: ta
library_name: transformers.js
pipeline_tag: text-to-speech
base_model: facebook/mms-tts-tam
tags: [onnx, vits, mms, tamil]
---

# MMS-TTS Tamil (ONNX, for Transformers.js)

Browser-ready ONNX export of [facebook/mms-tts-tam](https://huggingface.co/facebook/mms-tts-tam) (Meta MMS, CC-BY-NC 4.0).

- `onnx/model.onnx` – fp32 (use on WebGPU: ~0.18x real time)
- `onnx/model_quantized.onnx` – int8 (use on CPU/WASM)

```js
import { pipeline } from '@huggingface/transformers';
const tts = await pipeline('text-to-speech', 'AshmithaRaja/mms-tts-tam-onnx', { dtype: 'fp32', device: 'webgpu' });
const out = await tts('வணக்கம்');
```

Exported for BridgeCall with `scripts/export_mms_tts.py`.
