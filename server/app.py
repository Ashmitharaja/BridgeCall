"""BridgeCall server: the web app, WebRTC signaling, and the speech-translation model API.

All AI runs here (the browser downloads no models):
  speech -> Whisper (batched)  -> NLLB-200 (batched) -> MMS/Piper voice

Model endpoints need an API key (header ``X-API-Key`` or ``Authorization: Bearer``).
Interactive API docs: /docs

    uvicorn server.app:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import struct
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import (Depends, FastAPI, File, Form, HTTPException, Request, Security, UploadFile, WebSocket,
                     WebSocketDisconnect)
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .auth import KeyInfo, KeyStore
from .signaling import Rooms

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("bridgecall")

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
ENABLE_INFERENCE = os.getenv("ENABLE_INFERENCE", "1") == "1"
AUTH_DISABLED = os.getenv("AUTH_DISABLED", "0") == "1"  # local development only
STUN_URLS = [u for u in os.getenv("STUN_URLS", "stun:stun.l.google.com:19302").split(",") if u]
TURN_URLS = [u for u in os.getenv("TURN_URLS", "").split(",") if u]
TURN_SECRET = os.getenv("TURN_SECRET", "")
TURN_TTL = int(os.getenv("TURN_TTL", "3600"))
ALLOWED_ORIGINS = {o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o}
# Cloudflare Realtime TURN (free tier): for hosts where you can't run coturn.
CF_TURN_KEY_ID = os.getenv("CF_TURN_KEY_ID", "")
CF_TURN_API_TOKEN = os.getenv("CF_TURN_API_TOKEN", "")
_cf_cache: dict = {"until": 0.0, "servers": []}
MAX_AUDIO_BYTES = 30 * 16_000 * 2  # 30 s of 16 kHz PCM16
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
Lang = Literal["zh", "en", "ta"]

rooms = Rooms()
keys = KeyStore()
service = None  # InferenceService when ENABLE_INFERENCE=1


def _cloudflare_turn() -> list[dict]:
    """Short-lived TURN credentials from Cloudflare, cached for half their lifetime."""
    import urllib.request

    now = time.time()
    if now < _cf_cache["until"]:
        return _cf_cache["servers"]
    req = urllib.request.Request(
        f"https://rtc.live.cloudflare.com/v1/turn/keys/{CF_TURN_KEY_ID}/credentials/generate-ice-servers",
        data=json.dumps({"ttl": TURN_TTL}).encode(), method="POST",
        headers={"Authorization": f"Bearer {CF_TURN_API_TOKEN}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            body = json.loads(r.read())
    except Exception as exc:  # noqa: BLE001 - calls still work on STUN for most networks
        log.warning("cloudflare TURN credentials failed: %s", exc)
        return []
    servers = body.get("iceServers", [])
    servers = servers if isinstance(servers, list) else [servers]
    _cf_cache.update(until=now + TURN_TTL / 2, servers=servers)
    return servers


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service
    if ENABLE_INFERENCE:
        from .inference import InferenceService

        service = InferenceService()
        await asyncio.to_thread(service.load)
        service.start()
        log.info("inference ready on %s", service.device)
    if not AUTH_DISABLED and not keys.has_keys():
        log.warning("no API keys yet: create one with `python -m server.keys create NAME`, "
                    "POST /api/v1/keys (ADMIN_TOKEN), or set API_KEYS")
    yield
    if service:
        await service.stop()


app = FastAPI(
    title="BridgeCall API", version="2.0", lifespan=lifespan, redoc_url=None,
    description="Speech translation between Chinese and Tamil/English: speech recognition (Whisper), "
                "translation (NLLB-200) and speech synthesis (MMS / Piper). Send your key in `X-API-Key`.",
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    path = request.url.path
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if not path.startswith("/docs") and path != "/openapi.json":  # Swagger UI loads from a CDN
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Permissions-Policy"] = "camera=(self), microphone=(self), display-capture=()"
    if path.startswith("/js/") or path.endswith(".css"):
        resp.headers["Cache-Control"] = "public, max-age=300"
    return resp


def _origin_ok(ws: WebSocket) -> bool:
    return not ALLOWED_ORIGINS or ws.headers.get("origin") in ALLOWED_ORIGINS


# ---------------------------------------------------------------- auth
_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Your BridgeCall API key")
_bearer = HTTPBearer(auto_error=False)


def _check_key(key: str | None, cost: float = 1.0) -> KeyInfo:
    if AUTH_DISABLED:
        return KeyInfo(id="dev", name="dev", source="env")
    info = keys.verify(key)
    if info is None:
        raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})
    if not keys.allow(info, cost):
        raise HTTPException(429, "rate limit exceeded for this API key")
    return info


def require_key(key: str | None = Security(_key_header),
                bearer: HTTPAuthorizationCredentials | None = Security(_bearer)) -> KeyInfo:
    return _check_key(key or (bearer.credentials if bearer else None))


def require_admin(bearer: HTTPAuthorizationCredentials | None = Security(_bearer)) -> None:
    if not keys.is_admin(bearer.credentials if bearer else None):
        raise HTTPException(403, "admin token required (Authorization: Bearer $ADMIN_TOKEN)")


def _svc():
    if service is None:
        raise HTTPException(503, "model inference is disabled on this server (ENABLE_INFERENCE=0)")
    return service


# ---------------------------------------------------------------- health + web config
@app.get("/healthz", include_in_schema=False)
async def healthz():
    return {"ok": True, "rooms": rooms.count(), "inference": service.stats() if service else None}


@app.get("/api/config", include_in_schema=False)
async def config():
    ice = [{"urls": STUN_URLS}] if STUN_URLS else []
    if TURN_URLS and TURN_SECRET:
        # coturn "use-auth-secret" REST credentials: short-lived, nothing stored server-side.
        username = f"{int(time.time()) + TURN_TTL}:bridgecall"
        digest = hmac.new(TURN_SECRET.encode(), username.encode(), hashlib.sha1).digest()
        ice.append({"urls": TURN_URLS, "username": username, "credential": base64.b64encode(digest).decode()})
    elif CF_TURN_KEY_ID and CF_TURN_API_TOKEN:
        ice.extend(await asyncio.to_thread(_cloudflare_turn))
    return {"iceServers": ice, "serverInference": service is not None, "keyRequired": not AUTH_DISABLED}


# ---------------------------------------------------------------- admin: API keys
class KeyCreate(BaseModel):
    name: str = Field(..., max_length=80, examples=["alice laptop"])


@app.post("/api/v1/keys", tags=["admin"], dependencies=[Depends(require_admin)])
async def create_key(body: KeyCreate):
    """Create an API key. The plaintext key is returned once and never stored."""
    kid, key = keys.create(body.name)
    return {"id": kid, "name": body.name, "key": key}


@app.get("/api/v1/keys", tags=["admin"], dependencies=[Depends(require_admin)])
async def list_keys():
    return {"keys": keys.list()}


@app.delete("/api/v1/keys/{kid}", tags=["admin"], dependencies=[Depends(require_admin)])
async def revoke_key(kid: str):
    if not keys.revoke(kid):
        raise HTTPException(404, "no such active key")
    return {"revoked": kid}


# ---------------------------------------------------------------- model API
class TranslateIn(BaseModel):
    text: str = Field(..., max_length=2000, examples=["Hello, how are you?"])
    src: Lang = Field(examples=["en"])
    tgt: Lang = Field(examples=["zh"])


class SpeakIn(BaseModel):
    text: str = Field(..., max_length=600, examples=["வணக்கம், எப்படி இருக்கிறீர்கள்?"])
    lang: Lang = Field(examples=["ta"])


async def _read_audio(f: UploadFile):
    """Any common audio format (wav, mp3, m4a, ogg, webm...) -> 16 kHz mono float32."""
    data = await f.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "audio file too large (max 25 MB)")
    try:
        return await asyncio.to_thread(_decode_audio, data)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not decode audio: {exc}") from exc


def _decode_audio(data: bytes, rate: int = 16_000):
    import io

    import av
    import numpy as np

    chunks = []
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(stream):
            chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(frame)]
        chunks += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    if not chunks:
        raise ValueError("no audio found")
    return np.concatenate(chunks).astype(np.float32) / 32768.0


@app.get("/api/v1/languages", tags=["models"])
async def languages(_: KeyInfo = Depends(require_key)):
    return {"languages": {"zh": "Chinese (Mandarin)", "en": "English", "ta": "Tamil"},
            "models": {"asr": "openai/whisper (CTranslate2 int8)", "mt": "facebook/nllb-200-distilled-600M (int8)",
                       "tts": {"ta": "MMS-TTS Tamil", "en": "Piper lessac", "zh": "Piper huayan"}},
            "inference": service.stats() if service else None}


@app.post("/api/v1/translate", tags=["models"])
async def translate(body: TranslateIn, _: KeyInfo = Depends(require_key)):
    """Text → text translation."""
    return {"translation": await _svc().translate_text(body.text, body.src, body.tgt)}


@app.post("/api/v1/transcribe", tags=["models"])
async def transcribe(file: UploadFile = File(...), lang: Lang = Form(...), _: KeyInfo = Depends(require_key)):
    """Speech → text (one utterance, up to 30 s)."""
    return {"text": await _svc().transcribe(await _read_audio(file), lang)}


@app.post("/api/v1/speak", tags=["models"], response_class=Response,
          responses={200: {"content": {"audio/wav": {}}, "description": "16-bit mono WAV"}})
async def speak(body: SpeakIn, _: KeyInfo = Depends(require_key)):
    """Text → speech (WAV)."""
    from .tts import to_wav

    try:
        audio, sr = await _svc().speak(body.text, body.lang)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(to_wav(audio, sr), media_type="audio/wav")


@app.post("/api/v1/speech-translate", tags=["models"])
async def speech_translate(file: UploadFile = File(...), src: Lang = Form(...), tgt: Lang = Form(...),
                           voice: bool = Form(True), _: KeyInfo = Depends(require_key)):
    """Speech → translated speech. Returns the transcript, the translation and (if `voice`) a base64 WAV."""
    from .tts import to_wav

    audio = await _read_audio(file)
    svc = _svc()
    if not voice:
        return await svc.speech_to_translation(audio, src, tgt)
    res = await svc.speech_to_speech(audio, src, tgt)
    wav = to_wav(res.pop("audio"), res.pop("sample_rate"))
    return {**res, "audio_wav_base64": base64.b64encode(wav).decode()}


@app.post("/api/v1/batch", tags=["models"])
async def batch_translate(src: Lang = Form(...), tgt: Lang = Form(...), files: list[UploadFile] = File(...),
                          info: KeyInfo = Depends(require_key)):
    """Offline batch: many clips in, transcripts + translations out. All clips are submitted
    at once so the dynamic batcher packs them into shared model batches."""
    svc = _svc()
    if len(files) > 256:
        raise HTTPException(413, "max 256 files per request")
    if not AUTH_DISABLED and not keys.allow(info, len(files)):
        raise HTTPException(429, "rate limit exceeded for this API key")

    async def one(f: UploadFile):
        try:
            audio = await _read_audio(f)
        except HTTPException as exc:
            return {"file": f.filename, "error": exc.detail}
        return {"file": f.filename, **await svc.speech_to_translation(audio, src, tgt)}

    return JSONResponse({"results": await asyncio.gather(*(one(f) for f in files))})


# ---------------------------------------------------------------- realtime (web app)
@app.websocket("/ws/room/{room}")
async def ws_room(ws: WebSocket, room: str):
    if not _origin_ok(ws):
        await ws.close(code=4403)
        return
    await rooms.handle(ws, room)


@app.websocket("/ws/infer")
async def ws_infer(ws: WebSocket):
    """Live inference for the web app.

    First message (text): {"type": "auth", "key": "<api key>"}  -> {"type": "ready"}
    Then binary frames: uint32 LE header length | JSON header | payload
      {"id", "op": "asr_mt", "src", "tgt"} + PCM16 LE @16 kHz -> JSON {id, text, translation, timings}
      {"id", "op": "mt", "src", "tgt", "text"}                -> JSON {id, text, translation}
      {"id", "op": "tts", "lang", "text"}                     -> binary: uint32 len | JSON {id, sample_rate, last} | PCM16
    """
    if not _origin_ok(ws):
        await ws.close(code=4403)
        return
    await ws.accept()
    if service is None:
        await ws.close(code=4503, reason="server inference disabled")
        return
    try:
        hello = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
        info = _check_key(hello.get("key") if hello.get("type") == "auth" else None)
    except HTTPException as exc:
        await ws.close(code=4401 if exc.status_code == 401 else 4429, reason=exc.detail)
        return
    except Exception:  # noqa: BLE001
        await ws.close(code=4401, reason="expected auth message")
        return
    await ws.send_text(json.dumps({"type": "ready"}))
    tasks: set[asyncio.Task] = set()
    send_lock = asyncio.Lock()

    async def send_json(obj: dict):
        async with send_lock:
            await ws.send_text(json.dumps(obj, ensure_ascii=False))

    async def run(header: dict, payload: bytes):
        from .inference import pcm16_to_float
        from .tts import to_pcm16

        rid = header.get("id")
        try:
            if not AUTH_DISABLED and not keys.allow(info):
                raise ValueError("rate limit exceeded for this API key")
            op = header.get("op")
            if op == "mt":
                text = str(header.get("text", ""))[:2000]
                await send_json({"id": rid, "text": text,
                                 "translation": await service.translate_text(text, header["src"], header["tgt"])})
            elif op == "tts":
                from .inference import LANGS

                text, lang = str(header.get("text", ""))[:2000], header.get("lang")
                if lang not in LANGS:
                    raise ValueError("unsupported language")
                # Sentence by sentence: the first sentence plays while the rest is synthesized.
                parts = _sentences(text) or [""]
                for i, part in enumerate(parts):
                    audio, sr = await service.speak(part, lang)
                    head = json.dumps({"id": rid, "sample_rate": sr, "last": i == len(parts) - 1}).encode()
                    async with send_lock:
                        await ws.send_bytes(struct.pack("<I", len(head)) + head + to_pcm16(audio))
            else:
                res = await service.speech_to_translation(pcm16_to_float(payload), header["src"], header["tgt"])
                await send_json({"id": rid, **res})
        except Exception as exc:  # noqa: BLE001
            try:
                await send_json({"id": rid, "error": str(exc)})
            except Exception:  # noqa: BLE001 - socket already gone
                pass

    try:
        while True:
            msg = await ws.receive_bytes()
            if len(msg) < 4:
                continue
            (hlen,) = struct.unpack_from("<I", msg, 0)
            if hlen > 8192 or len(msg) - 4 - hlen > MAX_AUDIO_BYTES:
                continue
            t = asyncio.create_task(run(json.loads(msg[4:4 + hlen]), msg[4 + hlen:]))
            tasks.add(t)
            t.add_done_callback(tasks.discard)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        for t in tasks:
            t.cancel()


def _sentences(text: str, max_len: int = 220) -> list[str]:
    import re

    parts = [p.strip() for p in re.findall(r"[^。！？!?.;；\n]+[。！？!?.;；]*", text) if p.strip()]
    out = []
    for p in parts:
        while len(p) > max_len:
            out.append(p[:max_len])
            p = p[max_len:]
        if p:
            out.append(p)
    return out


# ---------------------------------------------------------------- static web app
@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
