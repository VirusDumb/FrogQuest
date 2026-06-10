"""Durable per-user storage for FrogQuest — a single SQLite DB holding the WHOLE app state.

Why this exists: `gr.BrowserState` (localStorage) is wiped by OS/browser cache clears and capped
at ~5MB, so quests/campaigns/images don't survive on real devices. With HF login giving a stable
per-user id, we persist the entire state dict (profile, campaigns, quests, generated images, chat,
pending) server-side, keyed by that id. BrowserState stays as a fast cache / anonymous fallback;
SQLite is the durable source of truth.

Storage location:
  - On a HF Space with Persistent Storage, `/data` is mounted and survives restarts -> `/data/frogquest.db`.
  - Locally (dev) `/data` doesn't exist -> fall back to `./.frogquest/frogquest.db`.
  - `FROGQUEST_DB_PATH` overrides both.

Schema is deliberately trivial: one row per user, the state stored as a JSON blob (mirrors the
app's in-memory state dict exactly, so there's no object-relational mapping to drift). Images are
data-URL strings inside that JSON — SQLite has no 5MB cap, so `_trim_images` is unnecessary here.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def _db_path() -> str:
    override = os.environ.get("FROGQUEST_DB_PATH")
    if override:
        return override
    if os.path.isdir("/data") and os.access("/data", os.W_OK):  # HF Persistent Storage
        return "/data/frogquest.db"
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".frogquest")  # local dev
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, "frogquest.db")


def _get_conn() -> sqlite3.Connection:
    """Lazily open one shared connection. check_same_thread=False + the module _lock make it safe
    across Gradio's worker threads; WAL keeps reads from blocking the single writer."""
    global _conn
    if _conn is None:
        path = _db_path()
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        _conn = sqlite3.connect(path, check_same_thread=False)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA synchronous=NORMAL")
        _conn.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "  uid TEXT PRIMARY KEY,"
            "  state TEXT NOT NULL,"
            "  updated_at TEXT NOT NULL"
            ")"
        )
        _conn.commit()
    return _conn


def load(uid: str | None) -> dict | None:
    """Return the saved state dict for this user, or None if absent / not logged in / unreadable."""
    if not uid:
        return None
    with _lock:
        row = _get_conn().execute("SELECT state FROM users WHERE uid = ?", (uid,)).fetchone()
    if not row:
        return None
    try:
        data = json.loads(row[0])
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def save(uid: str | None, state: dict) -> None:
    """Upsert the full state dict for this user. No-op when not logged in (anonymous -> BrowserState
    only). Never raises into the request path: persistence failures are swallowed and logged."""
    if not uid or not isinstance(state, dict):
        return
    try:
        blob = json.dumps(state, ensure_ascii=False)
    except (TypeError, ValueError):
        return
    now = datetime.now(timezone.utc).isoformat()
    try:
        with _lock:
            conn = _get_conn()
            conn.execute(
                "INSERT INTO users (uid, state, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(uid) DO UPDATE SET state=excluded.state, updated_at=excluded.updated_at",
                (uid, blob, now),
            )
            conn.commit()
    except sqlite3.Error as e:
        print(f"[store] save failed for uid={uid!r}: {e}")


if __name__ == "__main__":  # quick self-test (no model, no network)
    os.environ.setdefault("FROGQUEST_DB_PATH", os.path.join(os.path.dirname(__file__), ".frogquest", "selftest.db"))
    assert load("nobody") is None
    sample = {"profile": {"theme": "fantasy"}, "quests": [{"id": "q1"}], "images": {"q1": {"initial": "data:..."}}}
    save("user-123", sample)
    got = load("user-123")
    assert got == sample, got
    sample["quests"].append({"id": "q2"})
    save("user-123", sample)
    assert len(load("user-123")["quests"]) == 2
    print("store.py self-test OK ->", _db_path())
