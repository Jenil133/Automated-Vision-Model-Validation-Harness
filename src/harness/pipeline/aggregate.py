"""Aggregation over ingested transcripts (`pipeline stats`) and the quarantine
reason summary. Latency percentiles via numpy on fetched arrays — SQLite lacks
percentile_cont."""
from __future__ import annotations

import sqlite3

import numpy as np


def transcript_stats(conn: sqlite3.Connection, since: str | None = None) -> list[dict]:
    where = ""
    params: tuple = ()
    if since is not None:
        where, params = "AND ts >= ?", (since,)
    models = [r[0] for r in conn.execute(
        f"SELECT DISTINCT model_id FROM transcripts WHERE model_id IS NOT NULL {where} "
        "ORDER BY model_id", params)]
    out = []
    for m in models:
        n = conn.execute(f"SELECT COUNT(*) FROM transcripts WHERE model_id = ? {where}",
                         (m, *params)).fetchone()[0]
        lats = np.array([r[0] for r in conn.execute(
            f"SELECT latency_ms FROM transcripts WHERE model_id = ? "
            f"AND latency_ms IS NOT NULL {where}", (m, *params))], dtype=float)
        tokens = conn.execute(
            f"SELECT COALESCE(SUM(total_tokens), 0) FROM transcripts WHERE model_id = ? "
            f"{where}", (m, *params)).fetchone()[0]
        out.append({
            "model_id": m,
            "n": n,
            "mean_latency_ms": float(lats.mean()) if lats.size else 0.0,
            "p50_latency_ms": float(np.percentile(lats, 50)) if lats.size else 0.0,
            "p95_latency_ms": float(np.percentile(lats, 95)) if lats.size else 0.0,
            "total_tokens_sum": int(tokens),
        })
    return out


def quarantine_summary(conn: sqlite3.Connection) -> list[dict]:
    return [{"reason": r["reason"], "count": r["n"]} for r in conn.execute(
        "SELECT reason, COUNT(*) AS n FROM transcript_quarantine "
        "GROUP BY reason ORDER BY n DESC, reason")]
