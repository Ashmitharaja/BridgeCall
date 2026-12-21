# BridgeCall

Live video calls with speech translation between **Chinese (中文)** and **Tamil (தமிழ்) or English**.
The Chinese side is fixed; the other side can switch between Tamil and English mid-call.

```
speaker's mic ──► BridgeCall server: Whisper (speech→text) ─► NLLB-200 (translate) ──► text over WebRTC
                                                                                        │
listener's speakers ◄── BridgeCall server: MMS / Piper voice (text→speech) ◄────────────┘
video + original voice go peer-to-peer (WebRTC); the browser downloads no AI models
```

## What runs where

| Stage | Model | Runtime |
|---|---|---|
| Speech → text | `openai/whisper-small` (`large-v3-turbo` on GPU) | CTranslate2 int8, dynamic batching |
| Translation | `facebook/nllb-200-distilled-600M` | CTranslate2 int8, dynamic batching |
| Tamil voice | Meta MMS-TTS Tamil, ONNX export: `AshmithaRaja/mms-tts-tam-onnx` | ONNX Runtime |
| English voice | Piper `en_US-lessac-medium` | ONNX Runtime |
| Chinese voice | Piper `zh_CN-huayan-medium` (MMS has no Mandarin voice) | ONNX Runtime |
| Speech detection | energy-based detector in an AudioWorklet | browser (no model) |

Requests from every call share model batches (`server/batching.py`: up to 16 items, 15 ms max wait).
Measured on a 12-thread laptop CPU: end of speech → translated voice ≈ 3–4 s, almost all of it Whisper.
On an NVIDIA GPU (`Dockerfile.gpu`) the same path is well under 1 s.

## API keys

Every model endpoint needs a key (`X-API-Key: bc_…` or `Authorization: Bearer bc_…`).
Keys are stored only as SHA-256 hashes, and each has a rate limit (`RATE_LIMIT_PER_MIN`, default 600).

```powershell
python -m server.keys create "alice laptop"   # prints the key once
python -m server.keys list
python -m server.keys revoke <id>
```

Or set `ADMIN_TOKEN` and use `POST /api/v1/keys`, `GET /api/v1/keys` and `DELETE /api/v1/keys/{id}`.
On hosts whose disk is wiped on restart, pass keys in `API_KEYS=bc_one,bc_two`.

In the web app, paste the key in the lobby. "Copy invite" can put it in the link's `#fragment`,
which browsers never send to any server.

## Model API (interactive docs at `/docs`)

| Endpoint | In | Out |
|---|---|---|
| `POST /api/v1/translate` | `{"text", "src", "tgt"}` | `{"translation"}` |
| `POST /api/v1/transcribe` | form: `file` (any audio format), `lang` | `{"text"}` |
| `POST /api/v1/speak` | `{"text", "lang"}` | `audio/wav` |
| `POST /api/v1/speech-translate` | form: `file`, `src`, `tgt`, `voice` | transcript, translation, base64 WAV |
| `POST /api/v1/batch` | form: `files[]`, `src`, `tgt` | one result per clip (batched together) |
| `WS /ws/infer` | used by the web app: auth message, then binary frames | streamed results and voice |

Languages: `zh`, `en`, `ta`.

```powershell
curl.exe -X POST http://localhost:8000/api/v1/translate -H "X-API-Key: bc_..." -H "content-type: application/json" -d '{\"text\":\"Where is the station?\",\"src\":\"en\",\"tgt\":\"ta\"}'
```

## Run with Docker

```powershell
docker build -t bridgecall .
docker run -d --name bridgecall -p 8000:8000 -v bridgecall-data:/data -e ADMIN_TOKEN=change-me bridgecall
docker exec bridgecall python -m server.keys create owner
```

Open http://localhost:8000. The image (~3.5 GB) has every model built in, so it starts offline in
about a minute and needs about 3 GB of RAM. API keys live in the `/data` volume.

Production with HTTPS and a TURN relay (`deploy/Caddyfile`, coturn):

```bash
DOMAIN=call.example.com TURN_SECRET=$(openssl rand -hex 32) ADMIN_TOKEN=$(openssl rand -hex 24) \
  docker compose --profile cpu up -d      # or --profile gpu on an NVIDIA host
```

## Run on this PC and share it (free)

```powershell
powershell -ExecutionPolicy Bypass -File .\run_local.ps1
```

This installs everything into `~\.bridgecall`, creates your first API key, starts the server and
opens a free Cloudflare quick tunnel. Share the printed `https://….trycloudflare.com` link; it works
while the PC is on and changes on every start.

## Configuration

| Variable | Default | |
|---|---|---|
| `ENABLE_INFERENCE` | `1` | `0` = signaling only |
| `ENABLE_TTS` | `1` | server voices |
| `INFER_DEVICE` | `auto` | `cpu` / `cuda` |
| `ASR_MODEL` | `small` (CPU), `large-v3-turbo` (GPU) | e.g. `base` for lower latency on weak CPUs |
| `MAX_BATCH`, `MAX_WAIT_MS` | `16`, `15` | dynamic batching |
| `API_KEYS`, `ADMIN_TOKEN`, `KEYS_DB`, `RATE_LIMIT_PER_MIN` | | API keys |
| `TURN_URLS` + `TURN_SECRET`, or `CF_TURN_KEY_ID` + `CF_TURN_API_TOKEN` | | TURN relay (coturn or Cloudflare) |
| `ALLOWED_ORIGINS` | any | restrict WebSocket origins |

## Tests

```powershell
python -m pytest -q tests
```

Batching, signaling rooms, API keys (create, use, revoke, rate limit), every REST endpoint and the
live WebSocket protocol, all with a stub model service so they run in seconds.

## Batch translation from the command line

`scripts/batch_translate.py` sends a folder of audio clips through the same batched models.

## Known limitations

- On CPU, speech recognition is the slow step (≈2–3 s per turn). Use a GPU, or `ASR_MODEL=base` (faster, weaker Tamil).
- Without a TURN relay, some mobile and office networks can't connect the call itself.
- Quick-tunnel links change on each start; use a named Cloudflare tunnel or a domain for a fixed address.
