"""API keys for the model API.

Keys look like ``bc_<32 random url-safe chars>``. Only their SHA-256 is stored, so a leaked
database does not leak usable keys. Two sources are merged:

* ``API_KEYS`` env var (comma-separated plaintext keys) for hosts whose disk is wiped on
  every restart (Cloud Run, Render free tier, ...).
* A SQLite file (``KEYS_DB``) managed with ``python -m server.keys`` or the admin API,
  which is authenticated with ``ADMIN_TOKEN``.

Each key also has a request budget (``RATE_LIMIT_PER_MIN``) enforced with a token bucket.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

PREFIX = "bc_"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def new_key() -> str:
    return PREFIX + secrets.token_urlsafe(24)


@dataclass
class KeyInfo:
    id: str
    name: str
    source: str  # "db" | "env"


class RateLimiter:
    def __init__(self, per_min: int):
        self.rate = per_min / 60.0
        self.cap = max(1.0, per_min / 6.0)  # allow short bursts (10 s worth)
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, who: str, cost: float = 1.0) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            tokens, last = self._b.get(who, (self.cap, now))
            tokens = min(self.cap, tokens + (now - last) * self.rate)
            ok = tokens >= cost
            self._b[who] = (tokens - cost if ok else tokens, now)
            return ok


class KeyStore:
    def __init__(self, db_path: str | Path | None = None, env_keys: str | None = None,
                 admin_token: str | None = None, per_min: int | None = None):
        self.db_path = Path(db_path or os.getenv("KEYS_DB", Path(__file__).resolve().parent.parent / "data" / "keys.db"))
        raw = os.getenv("API_KEYS", "") if env_keys is None else env_keys
        self._env = {hash_key(k.strip()): KeyInfo(id=f"env{i}", name="env", source="env")
                     for i, k in enumerate(raw.split(",")) if k.strip()}
        self.admin_token = os.getenv("ADMIN_TOKEN", "") if admin_token is None else admin_token
        self.limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MIN", "600")) if per_min is None else per_min)
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, key_hash TEXT UNIQUE NOT NULL,
                created REAL NOT NULL, revoked REAL, last_used REAL, uses INTEGER NOT NULL DEFAULT 0)""")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5, isolation_level=None)

    # ------------------------------------------------------------------ admin
    def create(self, name: str) -> tuple[str, str]:
        """Returns (id, plaintext key). The key is shown once and never stored."""
        name = (name or "unnamed").strip()[:80]
        key, kid = new_key(), secrets.token_hex(4)
        with self._lock, self._db() as db:
            db.execute("INSERT INTO api_keys (id, name, key_hash, created) VALUES (?, ?, ?, ?)",
                       (kid, name, hash_key(key), time.time()))
        return kid, key

    def list(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT id, name, created, revoked, last_used, uses FROM api_keys ORDER BY created").fetchall()
        out = [dict(zip(("id", "name", "created", "revoked", "last_used", "uses"), r), source="db") for r in rows]
        out += [{"id": k.id, "name": k.name, "source": "env"} for k in self._env.values()]
        return out

    def revoke(self, kid: str) -> bool:
        with self._lock, self._db() as db:
            return db.execute("UPDATE api_keys SET revoked = ? WHERE id = ? AND revoked IS NULL",
                              (time.time(), kid)).rowcount > 0

    def is_admin(self, token: str | None) -> bool:
        return bool(self.admin_token and token and hmac.compare_digest(token, self.admin_token))

    # ------------------------------------------------------------------ auth
    def has_keys(self) -> bool:
        if self._env:
            return True
        with self._db() as db:
            return db.execute("SELECT 1 FROM api_keys WHERE revoked IS NULL LIMIT 1").fetchone() is not None

    def verify(self, key: str | None) -> KeyInfo | None:
        if not key or not key.startswith(PREFIX) and hash_key(key) not in self._env:
            return None
        h = hash_key(key)
        if h in self._env:
            return self._env[h]
        with self._lock, self._db() as db:
            row = db.execute("SELECT id, name FROM api_keys WHERE key_hash = ? AND revoked IS NULL", (h,)).fetchone()
            if row:
                db.execute("UPDATE api_keys SET last_used = ?, uses = uses + 1 WHERE id = ?", (time.time(), row[0]))
        return KeyInfo(id=row[0], name=row[1], source="db") if row else None

    def allow(self, info: KeyInfo, cost: float = 1.0) -> bool:
        return self.limiter.allow(info.id, cost)
