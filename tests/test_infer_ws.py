import json
import struct

import numpy as np
from fastapi.testclient import TestClient

import server.app as appmod


class StubService:
    async def translate_text(self, text, src, tgt):
        return f"[{src}->{tgt}] {text}"

    async def speech_to_translation(self, audio, src, tgt):
        return {"text": f"{len(audio)} samples", "translation": f"{src}->{tgt}", "timings": {}}

    def stats(self):
        return {}


def frame(header, pcm=b""):
    h = json.dumps(header).encode()
    return struct.pack("<I", len(h)) + h + pcm


def test_infer_ws_text_and_speech(monkeypatch):
    monkeypatch.setattr(appmod, "service", StubService())
    client = TestClient(appmod.app)
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_bytes(frame({"id": "1", "op": "mt", "text": "hello", "src": "en", "tgt": "zh"}))
        assert json.loads(ws.receive_text()) == {"id": "1", "text": "hello", "translation": "[en->zh] hello"}
        pcm = (np.zeros(16000, dtype="<i2")).tobytes()
        ws.send_bytes(frame({"id": "2", "op": "asr_mt", "src": "ta", "tgt": "zh"}, pcm))
        r = json.loads(ws.receive_text())
        assert r["id"] == "2" and r["text"] == "16000 samples" and r["translation"] == "ta->zh"


def test_infer_ws_disabled_without_service(monkeypatch):
    monkeypatch.setattr(appmod, "service", None)
    client = TestClient(appmod.app)
    import pytest
    from starlette.websockets import WebSocketDisconnect

    with client.websocket_connect("/ws/infer") as ws:
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 4503
