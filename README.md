# BridgeCall

Browser video calls with live speech translation: **中文 (fixed side) ⇄ தமிழ் / English (switchable mid-call)**.
Speech recognition, translation and voice run **in the browser on WebGPU** with 4-bit / 8-bit weights.
An optional GPU container does batched inference for devices without WebGPU and for offline batch jobs.

```
 Speaker's browser                                        Listener's browser
 mic ─► Silero VAD ─► Whisper (WebGPU, q4) ─► NLLB (int8) ──text──► MMS-TTS (WebGPU) ─► speaker
         (450 ms end-of-turn)                    │   WebRTC data channel      │
 camera ────────────────────────────── WebRTC video + original voice (ducked) ┘
```

Each side translates **its own** speech and sends only text (a few bytes) peer-to-peer. The listener
synthesizes it in their own language. Compute is split evenly and audio never leaves the device.

## Model choices (from live Hugging Face stats, Dec 2026)

Hugging Face's `audio-to-audio` tag holds no Chinese→Tamil speech translator: its top models by downloads
and likes are codecs, vocoders, voice isolators and English/Japanese speech agents. The one true
speech-to-speech translator, `facebook/seamless-m4t-v2-large` (412k downloads, 1,033 likes), is 2.3B
parameters (far too big for a browser) and **cannot output Tamil speech**. So the pipeline is three stages,
each the most-downloaded/most-liked model that covers the languages and has a browser-ready ONNX build:

| Stage | Model | HF stats | Browser format | Download |
|---|---|---|---|---|
| Speech recognition | `openai/whisper-small` (onnx-community) | 5.5M downloads, 650 likes | encoder fp16 + decoder **q4** (WebGPU) | ~410 MB |
| — fast tier / CPU | `openai/whisper-base` | 4.8M downloads | fp16+q4 (WebGPU) / int8 (CPU) | 165 / 77 MB |
| Translation (all pairs) | `facebook/nllb-200-distilled-600M` | 530k downloads, **1,019 likes** | int8 | ~895 MB |
| — "Lite" zh⇄en | `Helsinki-NLP/opus-mt-zh-en` / `en-zh` | 569 / 412 likes | int8 | 113 MB |
| Voice: English | `facebook/mms-tts-eng` (Xenova) | 179 likes | fp32 (WebGPU) / int8 (CPU) | 114 / 38 MB |
| Voice: Tamil | `facebook/mms-tts-tam` | 15 likes (only open Tamil TTS) | **exported by us** (`scripts/export_mms_tts.py`) | 114 / 38 MB |
| Voice: Chinese | OS voice via Web Speech API | — | — | 0 |
| Speech detection | Silero VAD v5 | — | ONNX | 2 MB |

Models download once and are cached by the browser (Cache Storage).

### Why these precisions (measured in Chrome, Intel Iris Xe iGPU)

| What | Result |
|---|---|
| whisper-base, 5.3 s utterance | **q4 decoder: 1.0 s** · fp32: 2.8 s, with identical text |
| whisper-small, 5.9 s utterance | q4: 1.9 s |
| MMS-TTS Tamil, 6 s of speech | **WebGPU fp32: 1.06 s (0.18× real time)** · WASM fp32: 4.9 s · WASM int8: 8.8 s |
| opus-mt en→zh, 2-sentence batch | **WASM int8: 231 ms** · WebGPU fp32: 822 ms |
| NLLB-600M int8 (WASM), 1 sentence | 1.4–2.7 s on a laptop CPU, so with a GPU server it translates there (below) |
| Receiver: caption arrives → translated voice starts | 0.5–0.65 s |

Notes:
- int4 is not automatically smaller. Whisper's q4 decoder is *larger* than int8 because the embedding
  matrix stays fp32, but on WebGPU it's the fast path. The fp16 VITS exports (ours and Xenova's) fail on
  `RandomNormalLike`, so TTS uses fp32 on the GPU and int8 on the CPU.
- opus-mt en→zh invents text on 1–3 word inputs (`"Hello?" → "喂？喂？来人啊？"`), even in fp32 PyTorch.
  That's why NLLB is the default.
- A discrete GPU (RTX-class) is 5–8× faster than the iGPU numbers above.

### Why not Ollama / TensorRT

- **Ollama** serves GGUF LLMs. It can't run Whisper, NLLB or VITS, so it has no role here.
- **TensorRT** doesn't run in a browser. For the server fallback we use **CTranslate2** (the engine behind
  faster-whisper) with `int8_float16`. It gives TensorRT-class latency for encoder-decoder models with no
  per-GPU engine build. It's verified here on CPU int8: one batched call per stage for 3 clips, with
  correct en→zh, en→ta and ta→zh output.

## Run locally

The Tamil voice models are stored with [Git LFS](https://git-lfs.com), so install it before cloning:

```bash
git lfs install
git clone https://github.com/Ashmitharaja/BridgeCall.git
cd BridgeCall
pip install -r requirements.txt
uvicorn server.app:app --port 8000
```

To rebuild the Tamil voice instead of downloading it: `python scripts/export_mms_tts.py` (needs torch and onnx).

A diagram of the whole pipeline is in [docs/BridgeCall_Pipeline.pdf](docs/BridgeCall_Pipeline.pdf).

Open `http://localhost:8000`, pick a side, click **Get ready**, and send the invite link to the other person.
Use Chrome or Edge 121+ for WebGPU. Without WebGPU it falls back to CPU (slower) or to the GPU server.

With the GPU fallback (any machine; CUDA recommended):

```bash
pip install -r requirements-inference.txt
ENABLE_INFERENCE=1 uvicorn server.app:app --port 8000
```

Offline batch translation through the same batched engine:

```bash
python scripts/batch_translate.py --src zh --tgt ta clips/*.wav --out results.jsonl
curl -F src=zh -F tgt=en -F files=@a.wav -F files=@b.wav http://localhost:8000/api/v1/batch
```

## Deploy (Docker)

```bash
export DOMAIN=call.example.com TURN_SECRET=$(openssl rand -hex 32)
docker compose --profile cpu up -d    # in-browser inference only (small CPU image)
docker compose --profile gpu up -d    # + batched GPU fallback (needs nvidia-container-toolkit)
```

The stack is Caddy (automatic HTTPS, which browsers require for camera/mic), the app, and coturn for TURN.
Without TURN, calls fail behind symmetric NAT and on many mobile networks. The app issues short-lived
TURN credentials (`/api/config`). Open UDP 3478 and 49160–49200 on the host.

| Env var | Default | Purpose |
|---|---|---|
| `ENABLE_INFERENCE` | `0` | Load the batched Whisper+NLLB fallback |
| `INFER_DEVICE` | `auto` | `cuda` / `cpu` |
| `ASR_MODEL` | large-v3-turbo (GPU) / small (CPU) | faster-whisper model name |
| `MT_MODEL` | `JustFrederik/nllb-200-distilled-600M-ct2-int8` | CTranslate2 NLLB |
| `MAX_BATCH` / `MAX_WAIT_MS` | `16` / `15` | Dynamic batching window |
| `TURN_URLS`, `TURN_SECRET`, `TURN_TTL` | — | TURN REST credentials |
| `ALLOWED_ORIGINS` | any | WebSocket origin allowlist |

## How the latency is kept low

- VAD ends a turn after 450 ms of silence and force-flushes monologues every 8 s.
- Whisper uses an fp16 encoder and a q4 decoder on WebGPU. Shaders are warmed up at load time, not on the
  first sentence.
- Translation batches all sentences of an utterance into one call.
- TTS streams sentence by sentence and runs in its own worker, so hearing never waits on speaking.
- The receiver starts playback on the first synthesized sentence. If it falls more than 1.5 s behind,
  playback speeds up slightly to catch up.
- Captions travel on an unordered data channel with no retransmits, and the transcript is sent before the
  translation is ready.
- The other person's original voice is ducked to 6% while the translation plays. It stays on the `<video>`
  element so the browser's echo canceller can see it.
- Without headphones the mic is muted while translated speech plays, so the app never translates its own
  output.
- The server batches concurrent requests from all calls for up to 15 ms. Text-only server translation
  costs a few bytes per sentence.

## Tests

```bash
pip install pytest httpx && pytest -q
```

## Known limitations

- **Chinese voice** depends on an installed OS voice: Windows "Microsoft Huihui", macOS "Tingting", or
  Chrome's Google voices. Without one, the Chinese side gets captions only and the app says so.
- **First visit downloads** are 0.6–1.5 GB per side, depending on role and settings. They're cached after
  that. Use "Fastest" + "Lite" on slow links.
- **Phones**: WebGPU is available in Chrome on Android 12+. iOS Safari falls back to CPU or the GPU server.
- Whisper-small's Tamil is usable but weaker than its Chinese/English. `large-v3-turbo` on the GPU server
  is noticeably better.
