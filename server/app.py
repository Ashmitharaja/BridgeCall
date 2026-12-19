"""BridgeCall server: static web app, WebRTC signaling, TURN credentials, and an
optional batched GPU inference fallback.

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

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .signaling import Rooms

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("bridgecall")

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
WEB_MODELS_DIR = Path(os.getenv("WEB_MODELS_DIR", ROOT / "models" / "web"))  # served to browsers
ENABLE_INFERENCE = os.getenv("ENABLE_INFERENCE", "0") == "1"
STUN_URLS = [u for u in os.getenv("STUN_URLS", "stun:stun.l.google.com:19302").split(",") if u]
TURN_URLS = [u for u in os.getenv("TURN_URLS", "").split(",") if u]
TURN_SECRET = os.getenv("TURN_SECRET", "")
TURN_TTL = int(os.getenv("TURN_TTL", "3600"))
ALLOWED_ORIGINS = {o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o}
MAX_AUDIO_BYTES = 30 * 16_000 * 2  # 30 s of 16 kHz PCM16

rooms = Rooms()
service = None  # InferenceService when ENABLE_INFERENCE=1


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global service
    if ENABLE_INFERENCE:
        from .inference import InferenceService

        service = InferenceService()
        await asyncio.to_thread(service.load)
        service.start()
        log.info("server inference ready on %s", service.device)
    yield
    if service:
        await service.stop()


app = FastAPI(title="BridgeCall", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    # Cross-origin isolation enables SharedArrayBuffer -> multi-threaded WASM inference.
    resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    resp.headers["Cross-Origin-Embedder-Policy"] = "credentialless"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Permissions-Policy"] = "camera=(self), microphone=(self), display-capture=()"
    path = request.url.path
    if path.startswith("/models/"):
        resp.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    elif path.startswith("/js/") or path.endswith(".css"):
        resp.headers["Cache-Control"] = "public, max-age=300"
    return resp


def _origin_ok(ws: WebSocket) -> bool:
    return not ALLOWED_ORIGINS or ws.headers.get("origin") in ALLOWED_ORIGINS


@app.get("/healthz")
async def healthz():
    return {"ok": True, "rooms": rooms.count(), "inference": service.stats() if service else None}


@app.get("/api/config")
async def config():
    ice = [{"urls": STUN_URLS}] if STUN_URLS else []
    if TURN_URLS and TURN_SECRET:
        # coturn "use-auth-secret" REST credentials: short-lived, nothing stored server-side.
        username = f"{int(time.time()) + TURN_TTL}:bridgecall"
        digest = hmac.new(TURN_SECRET.encode(), username.encode(), hashlib.sha1).digest()
        ice.append({"urls": TURN_URLS, "username": username, "credential": base64.b64encode(digest).decode()})
    return {"iceServers": ice, "serverInference": service is not None,
            "localModels": sorted(str(p.parent.relative_to(WEB_MODELS_DIR)).replace("\\", "/")
                                  for p in WEB_MODELS_DIR.glob("*/*/config.json"))}


@app.websocket("/ws/room/{room}")
async def ws_room(ws: WebSocket, room: str):
    if not _origin_ok(ws):
        await ws.close(code=4403)
        return
    await rooms.handle(ws, room)


@app.websocket("/ws/infer")
async def ws_infer(ws: WebSocket):
    """Binary frame: uint32 LE header length | JSON header {id, src, tgt} | PCM16 LE @16 kHz."""
    if not _origin_ok(ws):
        await ws.close(code=4403)
        return
    await ws.accept()
    if service is None:
        await ws.close(code=4503, reason="server inference disabled")
        return
    tasks: set[asyncio.Task] = set()

    async def run(header: dict, pcm: bytes):
        from .inference import pcm16_to_float

        try:
            if header.get("op") == "mt":
                text = str(header.get("text", ""))[:2000]
                res = {"text": text, "translation": await service.translate_text(text, header["src"], header["tgt"])}
            else:
                res = await service.speech_to_translation(pcm16_to_float(pcm), header["src"], header["tgt"])
            await ws.send_text(json.dumps({"id": header.get("id"), **res}, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            await ws.send_text(json.dumps({"id": header.get("id"), "error": str(exc)}))

    try:
        while True:
            msg = await ws.receive_bytes()
            if len(msg) < 4:
                continue
            (hlen,) = struct.unpack_from("<I", msg, 0)
            if hlen > 4096 or len(msg) - 4 - hlen > MAX_AUDIO_BYTES:
                continue
            header = json.loads(msg[4:4 + hlen])
            t = asyncio.create_task(run(header, msg[4 + hlen:]))
            tasks.add(t)
            t.add_done_callback(tasks.discard)
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()


@app.post("/api/v1/batch")
async def batch_translate(src: str = Form(...), tgt: str = Form(...), files: list[UploadFile] = File(...)):
    """Offline batch: many 16 kHz mono WAV clips in, transcripts + translations out.
    All clips are submitted at once so the batcher packs them into GPU batches."""
    if service is None:
        raise HTTPException(503, "server inference disabled (set ENABLE_INFERENCE=1)")
    if len(files) > 256:
        raise HTTPException(413, "max 256 files per request")
    import io
    import wave

    from .inference import pcm16_to_float

    async def one(f: UploadFile):
        data = await f.read()
        try:
            with wave.open(io.BytesIO(data)) as w:
                if w.getframerate() != 16_000 or w.getsampwidth() != 2 or w.getnchannels() != 1:
                    return {"file": f.filename, "error": "need 16 kHz mono 16-bit WAV"}
                pcm = w.readframes(w.getnframes())
        except wave.Error as exc:
            return {"file": f.filename, "error": f"bad wav: {exc}"}
        return {"file": f.filename, **await service.speech_to_translation(pcm16_to_float(pcm), src, tgt)}

    return JSONResponse({"results": await asyncio.gather(*(one(f) for f in files))})


if WEB_MODELS_DIR.is_dir():
    app.mount("/models", StaticFiles(directory=WEB_MODELS_DIR), name="models")


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/", StaticFiles(directory=WEB_DIR), name="web")
