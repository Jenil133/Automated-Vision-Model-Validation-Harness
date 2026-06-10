from __future__ import annotations

import hashlib
import json
import sqlite3

from ... import db  # facade
from ...errors import HarnessError


def cache_key(*, model_id: str, base_url: str, temperature: float,
              max_tokens: int, prompt: str, repeat: int) -> str:
    """`repeat` is part of the key ON PURPOSE: within one run, repeats must be
    independent samples; across runs, every repeat replays -> zero-cost reruns.
    Trade-off (documented): a fully cached rerun freezes consistency_* at the
    first run's diversity; use --no-cache to re-measure fresh."""
    payload = json.dumps({"model_id": model_id, "base_url": base_url,
                          "temperature": temperature, "max_tokens": max_tokens,
                          "prompt": prompt, "repeat": repeat},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


class ResponseCache:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn

    def get(self, key: str) -> dict | None:
        try:
            row = self._conn.execute("SELECT response_json FROM llm_cache WHERE key = ?",
                                     (key,)).fetchone()
        except sqlite3.Error as exc:
            raise HarnessError(f"response cache read failed: {exc}") from exc
        return json.loads(row[0]) if row else None

    def put(self, key: str, model_id: str, response: dict) -> None:
        # Fail loudly as HarnessError (exit 2): silent cache loss corrupts
        # cache_hit_rate, and a raw sqlite3 error would escape the CLI as exit 1.
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (key, model_id, created_at, "
                "response_json) VALUES (?, ?, ?, ?)",
                (key, model_id, db.utcnow(), json.dumps(response)))
            self._conn.commit()
        except sqlite3.Error as exc:
            raise HarnessError(f"response cache write failed: {exc}") from exc
