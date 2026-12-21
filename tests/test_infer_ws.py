import base64
import io
import json
import struct
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server.app as appmod

KEY = "env-test-key"  # from conftest API_KEYS


class StubService:
    async def translate_text(self, text, src, tgt):
        return f"[{src}->{tgt}] {text}"

    async def speech_to_translation(self, audio, src, tgt):
        return {"text": f"{len(audio)} samples", "translation": f"{src}->{tgt}", "timings": {}}

    async def transcribe(self, audio, lang):
        return f"{lang}:{len(audio)}"

    async def speak(self, text, lang):
        return np.full(800, 0.1, dtype=np.float32), 16000

    async def speech_to_speech(self, audio, src, tgt):
        return {**await self.speech_to_translation(audio, src, tgt), "audio": np.zeros(160, np.float32), "sample_rate": 16000}

    def stats(self):
        return {}


def frame(header, pcm=b""):
    h = json.dumps(header).encode()
    return struct.pack("<I", len(h)) + h + pcm


def wav_bytes(seconds=1.0, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.zeros(int(seconds * rate), dtype="<i2").tobytes())
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(appmod, "service", StubService())
    return TestClient(appmod.app)


def auth(ws, key=KEY):
    ws.send_text(json.dumps({"type": "auth", "key": key}))
    return json.loads(ws.receive_text())


def test_infer_ws_text_speech_and_voice(client):
    with client.websocket_connect("/ws/infer") as ws:
        assert auth(ws) == {"type": "ready"}
        ws.send_bytes(frame({"id": "1", "op": "mt", "text": "hello", "src": "en", "tgt": "zh"}))
        assert json.loads(ws.receive_text()) == {"id": "1", "text": "hello", "translation": "[en->zh] hello"}
        pcm = np.zeros(16000, dtype="<i2").tobytes()
        ws.send_bytes(frame({"id": "2", "op": "asr_mt", "src": "ta", "tgt": "zh"}, pcm))
        r = json.loads(ws.receive_text())
        assert r["id"] == "2" and r["text"] == "16000 samples" and r["translation"] == "ta->zh"
        # Two sentences -> two streamed voice chunks, the second marked last.
        ws.send_bytes(frame({"id": "3", "op": "tts", "lang": "ta", "text": "வணக்கம். நன்றி."}))
        heads = []
        for _ in range(2):
            msg = ws.receive_bytes()
            (hlen,) = struct.unpack_from("<I", msg)
            heads.append(json.loads(msg[4:4 + hlen]))
            assert len(msg) - 4 - hlen == 800 * 2
        assert [h["last"] for h in heads] == [False, True] and heads[0]["sample_rate"] == 16000


def test_infer_ws_rejects_bad_or_missing_key(client):
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_text(json.dumps({"type": "auth", "key": "bc_wrong"}))
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 4401


def test_infer_ws_disabled_without_service(monkeypatch):
    monkeypatch.setattr(appmod, "service", None)
    with TestClient(appmod.app).websocket_connect("/ws/infer") as ws:
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 4503


def test_rest_api_requires_key(client):
    body = {"text": "hi", "src": "en", "tgt": "zh"}
    assert client.post("/api/v1/translate", json=body).status_code == 401
    assert client.post("/api/v1/translate", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    r = client.post("/api/v1/translate", json=body, headers={"X-API-Key": KEY})
    assert r.status_code == 200 and r.json() == {"translation": "[en->zh] hi"}
    r = client.post("/api/v1/translate", json=body, headers={"Authorization": f"Bearer {KEY}"})
    assert r.status_code == 200
    assert client.post("/api/v1/translate", json={**body, "tgt": "fr"}, headers={"X-API-Key": KEY}).status_code == 422


def test_rest_speak_transcribe_and_speech_translate(client):
    h = {"X-API-Key": KEY}
    r = client.post("/api/v1/speak", json={"text": "வணக்கம்", "lang": "ta"}, headers=h)
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    r = client.post("/api/v1/transcribe", data={"lang": "zh"}, files={"file": ("a.wav", wav_bytes(), "audio/wav")}, headers=h)
    assert r.json() == {"text": "zh:16000"}
    # Any sample rate is accepted and resampled to 16 kHz.
    r = client.post("/api/v1/transcribe", data={"lang": "en"}, files={"file": ("a.wav", wav_bytes(1.0, 44100), "audio/wav")}, headers=h)
    assert r.json() == {"text": "en:16000"}
    r = client.post("/api/v1/speech-translate", data={"src": "en", "tgt": "ta"},
                    files={"file": ("a.wav", wav_bytes(), "audio/wav")}, headers=h)
    j = r.json()
    assert j["translation"] == "en->ta" and base64.b64decode(j["audio_wav_base64"])[:4] == b"RIFF"
    r = client.post("/api/v1/transcribe", data={"lang": "en"}, files={"file": ("a.wav", b"not audio", "audio/wav")}, headers=h)
    assert r.status_code == 400


def test_admin_creates_lists_and_revokes_keys(client):
    assert client.post("/api/v1/keys", json={"name": "x"}).status_code == 403
    assert client.post("/api/v1/keys", json={"name": "x"}, headers={"Authorization": "Bearer wrong"}).status_code == 403
    adm = {"Authorization": "Bearer test-admin"}
    made = client.post("/api/v1/keys", json={"name": "alice"}, headers=adm).json()
    assert made["key"].startswith("bc_")
    body = {"text": "hi", "src": "en", "tgt": "zh"}
    assert client.post("/api/v1/translate", json=body, headers={"X-API-Key": made["key"]}).status_code == 200
    listed = client.get("/api/v1/keys", headers=adm).json()["keys"]
    mine = next(k for k in listed if k["id"] == made["id"])
    assert mine["uses"] == 1 and "key" not in mine and "key_hash" not in mine
    assert client.delete(f"/api/v1/keys/{made['id']}", headers=adm).status_code == 200
    assert client.post("/api/v1/translate", json=body, headers={"X-API-Key": made["key"]}).status_code == 401


def test_rate_limit_per_key(client, monkeypatch):
    from server.auth import RateLimiter

    monkeypatch.setattr(appmod.keys, "limiter", RateLimiter(6))  # burst of 1
    h = {"X-API-Key": KEY}
    body = {"text": "hi", "src": "en", "tgt": "zh"}
    codes = [client.post("/api/v1/translate", json=body, headers=h).status_code for _ in range(3)]
    assert codes[0] == 200 and 429 in codes
