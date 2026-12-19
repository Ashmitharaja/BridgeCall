"""WebRTC signaling: two-party rooms over WebSocket.

The server only relays SDP offers/answers and ICE candidates; media and translated
captions flow peer-to-peer (or via TURN), so this process never touches call audio.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from dataclasses import dataclass, field

from fastapi import WebSocket, WebSocketDisconnect

log = logging.getLogger("bridgecall.signal")

ROOM_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
ROLES = {"zh", "intl"}  # Chinese side is fixed; the "intl" side speaks Tamil or English
INTL_LANGS = {"ta", "en"}
MAX_MSG_BYTES = 64 * 1024
RATE_PER_SEC = 50


@dataclass
class Peer:
    ws: WebSocket
    id: str
    role: str
    lang: str
    name: str
    joined: float = field(default_factory=time.time)
    _window: float = 0.0
    _count: int = 0

    def allow(self) -> bool:
        now = time.monotonic()
        if now - self._window >= 1.0:
            self._window, self._count = now, 0
        self._count += 1
        return self._count <= RATE_PER_SEC

    def public(self) -> dict:
        return {"id": self.id, "role": self.role, "lang": self.lang, "name": self.name}


class Rooms:
    def __init__(self) -> None:
        self._rooms: dict[str, dict[str, Peer]] = {}
        self._lock = asyncio.Lock()

    def count(self) -> int:
        return len(self._rooms)

    async def _send(self, peer: Peer, msg: dict) -> None:
        try:
            await peer.ws.send_text(json.dumps(msg, separators=(",", ":")))
        except Exception:  # noqa: BLE001 - peer went away; its own handler cleans up
            pass

    async def _broadcast(self, room: str, msg: dict, exclude: str | None = None) -> None:
        for p in list(self._rooms.get(room, {}).values()):
            if p.id != exclude:
                await self._send(p, msg)

    async def handle(self, ws: WebSocket, room: str) -> None:
        await ws.accept()
        if not ROOM_RE.match(room):
            await ws.close(code=4400, reason="bad room id")
            return
        try:
            hello = json.loads(await asyncio.wait_for(ws.receive_text(), timeout=10))
        except Exception:  # noqa: BLE001
            await ws.close(code=4400, reason="expected join")
            return
        role = hello.get("role")
        lang = "zh" if role == "zh" else hello.get("lang", "en")
        if hello.get("type") != "join" or role not in ROLES or (role == "intl" and lang not in INTL_LANGS):
            await ws.close(code=4400, reason="bad join")
            return
        name = str(hello.get("name") or ("中文" if role == "zh" else "Guest"))[:40]
        peer = Peer(ws=ws, id=secrets.token_urlsafe(8), role=role, lang=lang, name=name)

        async with self._lock:
            members = self._rooms.setdefault(room, {})
            if len(members) >= 2:
                await ws.close(code=4409, reason="room full")
                return
            if any(p.role == role for p in members.values()):
                await ws.close(code=4409, reason=f"the {role} seat is taken")
                return
            others = [p.public() for p in members.values()]
            members[peer.id] = peer

        # The newcomer makes the offer; "polite" decides who yields on offer glare.
        await self._send(peer, {"type": "welcome", "id": peer.id, "peers": others,
                                "polite": bool(others)})
        await self._broadcast(room, {"type": "peer-joined", "peer": peer.public()}, exclude=peer.id)
        log.info("join room=%s role=%s lang=%s", room, role, lang)

        try:
            while True:
                raw = await ws.receive_text()
                if len(raw) > MAX_MSG_BYTES or not peer.allow():
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = msg.get("type")
                if kind == "signal":
                    await self._broadcast(room, {"type": "signal", "from": peer.id, "data": msg.get("data")},
                                          exclude=peer.id)
                elif kind == "lang" and peer.role == "intl" and msg.get("lang") in INTL_LANGS:
                    peer.lang = msg["lang"]
                    await self._broadcast(room, {"type": "peer-updated", "peer": peer.public()}, exclude=peer.id)
                elif kind == "ping":
                    await self._send(peer, {"type": "pong", "t": msg.get("t")})
        except WebSocketDisconnect:
            pass
        finally:
            async with self._lock:
                members = self._rooms.get(room, {})
                members.pop(peer.id, None)
                if not members:
                    self._rooms.pop(room, None)
            await self._broadcast(room, {"type": "peer-left", "id": peer.id})
            log.info("leave room=%s role=%s", room, role)
