"""SQLite data-access layer — the only module that speaks SQL."""
from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,                 -- uuid4 hex
    created_at  TEXT NOT NULL,                    -- UTC ISO-8601
    suite       TEXT NOT NULL,                    -- e.g. 'vision_smoke'
    model_id    TEXT NOT NULL,                    -- e.g. 'dummy_color_v1'
    git_sha     TEXT,                             -- optional, set by CI in Phase 3
    status      TEXT NOT NULL DEFAULT 'running',  -- running|completed|failed
    duration_s  REAL,
    config_json TEXT NOT NULL                     -- resolved suite-config snapshot (audit)
);

CREATE TABLE IF NOT EXISTS results (
    run_id     TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    sample_id  TEXT NOT NULL,
    expected   TEXT,
    predicted  TEXT,
    correct    INTEGER,       -- 1 correct, 0 wrong, NULL = sample errored
    score      REAL,          -- model confidence (vision) / grade score (llm, Phase 2)
    latency_ms REAL,
    raw_json   TEXT,          -- full adapter output for auditability
    PRIMARY KEY (run_id, sample_id)
);

CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name   TEXT NOT NULL,     -- 'accuracy', 'n_samples', 'n_errors', 'mean_latency_ms', ...
    value  REAL NOT NULL,
    PRIMARY KEY (run_id, name)
);

CREATE INDEX IF NOT EXISTS idx_runs_suite_created ON runs (suite, created_at);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")   # per-connection pragma, not in DDL
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def create_run(conn, *, suite: str, model_id: str, config_json: str,
               git_sha: str | None = None) -> str:
    run_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO runs (id, created_at, suite, model_id, git_sha, status, config_json) "
        "VALUES (?, ?, ?, ?, ?, 'running', ?)",
        (run_id, utcnow(), suite, model_id, git_sha, config_json),
    )
    conn.commit()
    return run_id


def finish_run(conn, run_id: str, status: str, duration_s: float) -> None:
    conn.execute("UPDATE runs SET status = ?, duration_s = ? WHERE id = ?",
                 (status, duration_s, run_id))
    conn.commit()


def insert_results(conn, rows: list[tuple]) -> None:
    # rows: (run_id, sample_id, expected, predicted, correct, score, latency_ms, raw_json)
    # WHY executemany + one commit: per-row commits are ~100x slower on SQLite.
    conn.executemany(
        "INSERT INTO results (run_id, sample_id, expected, predicted, correct, score, "
        "latency_ms, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def upsert_metric(conn, run_id: str, name: str, value: float) -> None:
    conn.execute("INSERT OR REPLACE INTO metrics (run_id, name, value) VALUES (?, ?, ?)",
                 (run_id, name, float(value)))
    conn.commit()


def get_run(conn, run_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()


def find_runs(conn, run_id_prefix: str, limit: int = 2) -> list[sqlite3.Row]:
    """Prefix lookup so users can paste the truncated ids `runs list` displays.
    Returns up to `limit` matches; the caller decides how to treat ambiguity."""
    return conn.execute(
        "SELECT * FROM runs WHERE id LIKE ? || '%' ORDER BY created_at DESC LIMIT ?",
        (run_id_prefix, limit)).fetchall()


def get_metrics(conn, run_id: str) -> dict[str, float]:
    return {r["name"]: r["value"] for r in
            conn.execute("SELECT name, value FROM metrics WHERE run_id = ?", (run_id,))}


def list_runs(conn, suite: str | None = None, limit: int = 20) -> list[sqlite3.Row]:
    sql = "SELECT * FROM runs" + (" WHERE suite = ?" if suite else "") + \
          " ORDER BY created_at DESC LIMIT ?"
    params = (suite, limit) if suite else (limit,)
    return conn.execute(sql, params).fetchall()


def latest_run(conn, suite: str, status: str = "completed") -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM runs WHERE suite = ? AND status = ? ORDER BY created_at DESC LIMIT 1",
        (suite, status)).fetchone()
