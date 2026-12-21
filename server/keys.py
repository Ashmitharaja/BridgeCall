"""Manage API keys from the command line.

    python -m server.keys create "alice laptop"
    python -m server.keys list
    python -m server.keys revoke <id>

Inside the container:  docker compose exec app python -m server.keys create NAME
"""
from __future__ import annotations

import argparse
import datetime as dt

from .auth import KeyStore


def _ts(t):
    return dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if t else "-"


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m server.keys")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("create").add_argument("name")
    sub.add_parser("list")
    sub.add_parser("revoke").add_argument("id")
    a = p.parse_args()
    store = KeyStore()
    if a.cmd == "create":
        kid, key = store.create(a.name)
        print(f"id:  {kid}\nkey: {key}\nStore it now: it is not saved anywhere and cannot be shown again.")
    elif a.cmd == "list":
        for k in store.list():
            state = "revoked" if k.get("revoked") else "active"
            print(f"{k['id']:10} {k['source']:4} {state:8} uses={k.get('uses', '-'):<6} "
                  f"last={_ts(k.get('last_used'))}  {k['name']}")
    else:
        print("revoked" if store.revoke(a.id) else "no such active key")


if __name__ == "__main__":
    main()
