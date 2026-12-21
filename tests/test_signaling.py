import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from server.app import app

client = TestClient(app)


def join(ws, role, lang=None):
    ws.send_text(json.dumps({"type": "join", "role": role, "lang": lang}))
    return json.loads(ws.receive_text())


def test_static_and_config_and_headers():
    r = client.get("/")
    assert r.status_code == 200 and "BridgeCall" in r.text
    assert r.headers["cross-origin-opener-policy"] == "same-origin"
    cfg = client.get("/api/config").json()
    assert cfg["iceServers"] and cfg["serverInference"] is False and cfg["keyRequired"] is True


def test_two_party_room_relays_signals_and_language_switch():
    with client.websocket_connect("/ws/room/testroom1") as a:
        wa = join(a, "zh")
        assert wa["type"] == "welcome" and wa["peers"] == [] and wa["polite"] is False
        with client.websocket_connect("/ws/room/testroom1") as b:
            wb = join(b, "intl", "ta")
            assert wb["peers"][0]["role"] == "zh" and wb["polite"] is True
            assert json.loads(a.receive_text())["peer"]["lang"] == "ta"

            b.send_text(json.dumps({"type": "signal", "data": {"description": {"type": "offer", "sdp": "x"}}}))
            msg = json.loads(a.receive_text())
            assert msg["type"] == "signal" and msg["data"]["description"]["type"] == "offer"

            b.send_text(json.dumps({"type": "lang", "lang": "en"}))
            upd = json.loads(a.receive_text())
            assert upd["type"] == "peer-updated" and upd["peer"]["lang"] == "en"
        assert json.loads(a.receive_text())["type"] == "peer-left"


def test_room_rejects_third_person_and_duplicate_role():
    with client.websocket_connect("/ws/room/testroom2") as a:
        join(a, "zh")
        with client.websocket_connect("/ws/room/testroom2") as b:
            b.send_text(json.dumps({"type": "join", "role": "zh"}))
            with pytest.raises(WebSocketDisconnect) as e:
                b.receive_text()
            assert e.value.code == 4409


def test_bad_join_is_rejected():
    with client.websocket_connect("/ws/room/testroom3") as a:
        a.send_text(json.dumps({"type": "join", "role": "intl", "lang": "fr"}))
        with pytest.raises(WebSocketDisconnect) as e:
            a.receive_text()
        assert e.value.code == 4400


def test_cloudflare_turn_credentials_are_added_and_cached(monkeypatch):
    import io

    import server.app as appmod

    calls = []

    def fake_urlopen(req, timeout=0):
        calls.append(req.full_url)
        body = {"iceServers": [{"urls": ["stun:stun.cloudflare.com:3478"]},
                               {"urls": ["turn:turn.cloudflare.com:3478?transport=udp"], "username": "u", "credential": "c"}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr(appmod, "CF_TURN_KEY_ID", "key123")
    monkeypatch.setattr(appmod, "CF_TURN_API_TOKEN", "tok")
    monkeypatch.setattr(appmod, "_cf_cache", {"until": 0.0, "servers": []})
    for _ in range(2):
        ice = client.get("/api/config").json()["iceServers"]
        assert any(s.get("username") == "u" for s in ice)
    assert len(calls) == 1 and "keys/key123/credentials/generate-ice-servers" in calls[0]
