"""SQLite data-access layer — the only package that speaks SQL.
Schema DDL lives in migrations.py; this module is the DAL only."""
from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")   # per-connection pragma, not in DDL
    conn.row_factory = sqlite3.Row
    return conn


def create_run(conn: sqlite3.Connection, *, suite: str, model_id: str, config_json: str,
               git_sha: str | None = None) -> str:
    run_id = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO runs (id, created_at, suite, model_id, git_sha, status, config_json) "
        "VALUES (?, ?, ?, ?, ?, 'running', ?)",
        (run_id, utcnow(), suite, model_id, git_sha, config_json),
    )
    conn.commit()
    return run_id


def finish_run(conn: sqlite3.Connection, run_id: str, status: str, duration_s: float) -> None:
    conn.execute("UPDATE runs SET status = ?, duration_s = ? WHERE id = ?",
                 (status, duration_s, run_id))
    conn.commit()


def insert_results(conn: sqlite3.Connection, rows: list[tuple]) -> None:
    # rows: (run_id, sample_id, expected, predicted, correct, score, latency_ms, raw_json)
    # WHY executemany + one commit: per-row commits are ~100x slower on SQLite.
    conn.executemany(
        "INSERT INTO results (run_id, sample_id, expected, predicted, correct, score, "
        "latency_ms, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def upsert_metric(conn: sqlite3.Connection, run_id: str, name: str, value: float) -> None:
    conn.execute("INSERT OR REPLACE INTO metrics (run_id, name, value) VALUES (?, ?, ?)",
                 (run_id, name, float(value)))
    conn.commit()


def get_run(conn: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()


def find_runs(conn: sqlite3.Connection, run_id_prefix: str, limit: int = 2) -> list[sqlite3.Row]:
    """Prefix lookup so users can paste the truncated ids `runs list` displays.
    Returns up to `limit` matches; the caller decides how to treat ambiguity."""
    return conn.execute(
        "SELECT * FROM runs WHERE id LIKE ? || '%' ORDER BY created_at DESC LIMIT ?",
        (run_id_prefix, limit)).fetchall()


def get_metrics(conn: sqlite3.Connection, run_id: str) -> dict[str, float]:
    return {r["name"]: r["value"] for r in
            conn.execute("SELECT name, value FROM metrics WHERE run_id = ?", (run_id,))}


def list_runs(conn: sqlite3.Connection, suite: str | None = None,
              limit: int = 20) -> list[sqlite3.Row]:
    sql = "SELECT * FROM runs" + (" WHERE suite = ?" if suite else "") + \
          " ORDER BY created_at DESC LIMIT ?"
    params = (suite, limit) if suite else (limit,)
    return conn.execute(sql, params).fetchall()


def latest_run(conn: sqlite3.Connection, suite: str,
               status: str = "completed") -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM runs WHERE suite = ? AND status = ? ORDER BY created_at DESC LIMIT 1",
        (suite, status)).fetchone()


# --- Phase 3: baselines, gate decisions, history, events, report readers ---


def set_baseline(conn: sqlite3.Connection, *, suite: str, model_id: str, run_id: str,
                 checksum: str | None = None) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO baselines (suite, model_id, run_id, promoted_at, checksum) "
        "VALUES (?, ?, ?, ?, ?)", (suite, model_id, run_id, utcnow(), checksum))
    conn.commit()


def get_baseline(conn: sqlite3.Connection, suite: str, model_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM baselines WHERE suite = ? AND model_id = ?",
                        (suite, model_id)).fetchone()


def add_baseline_history(conn: sqlite3.Connection, *, suite: str, model_id: str, run_id: str,
                         action: str) -> str:
    hid = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO baseline_history (id, suite, model_id, run_id, action, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)", (hid, suite, model_id, run_id, action, utcnow()))
    conn.commit()
    return hid


def baseline_history(conn: sqlite3.Connection, suite: str, model_id: str,
                     limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM baseline_history WHERE suite = ? AND model_id = ? "
        "ORDER BY created_at DESC, rowid DESC LIMIT ?",   # rowid: ties within one second
        (suite, model_id, limit)).fetchall()


def insert_gate_decision(conn: sqlite3.Connection, *, suite: str, candidate_run: str,
                         baseline_run: str | None, passed: bool,
                         policy_json: str, report_json: str) -> str:
    gid = uuid.uuid4().hex
    conn.execute(
        "INSERT INTO gate_decisions (id, created_at, suite, candidate_run, baseline_run, "
        "passed, policy_json, report_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (gid, utcnow(), suite, candidate_run, baseline_run, int(passed),
         policy_json, report_json))
    conn.commit()
    return gid


def latest_gate_decision(conn: sqlite3.Connection, candidate_run: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM gate_decisions WHERE candidate_run = ? "
        "ORDER BY created_at DESC LIMIT 1", (candidate_run,)).fetchone()


def get_correct_map(conn: sqlite3.Connection, run_id: str) -> dict[str, int]:
    return {r["sample_id"]: r["correct"] for r in conn.execute(
        "SELECT sample_id, correct FROM results WHERE run_id = ? "
        "AND correct IS NOT NULL", (run_id,))}


def get_scores(conn: sqlite3.Connection, run_id: str) -> list[float]:
    return [r[0] for r in conn.execute(
        "SELECT score FROM results WHERE run_id = ? AND score IS NOT NULL", (run_id,))]


def get_latencies(conn: sqlite3.Connection, run_id: str) -> list[float]:
    # latency_ms > 0: cache-hit rows are stored with exactly 0.0 (no model call
    # happened) and must not enter latency distributions — a warm rerun would
    # otherwise compare cache-hit-rate mixtures instead of model latency.
    return [r[0] for r in conn.execute(
        "SELECT latency_ms FROM results WHERE run_id = ? AND latency_ms > 0 "
        "AND correct IS NOT NULL", (run_id,))]


def get_results_for_export(conn: sqlite3.Connection, run_id: str) -> list[dict]:
    # raw_json deliberately dropped: audit detail, not needed for gating — keeps the
    # committed golden file small and diff-able.
    return [{"sample_id": r["sample_id"], "expected": r["expected"],
             "predicted": r["predicted"], "correct": r["correct"],
             "score": r["score"], "latency_ms": r["latency_ms"]}
            for r in conn.execute(
                "SELECT sample_id, expected, predicted, correct, score, latency_ms "
                "FROM results WHERE run_id = ? ORDER BY sample_id", (run_id,))]


def worst_samples(conn: sqlite3.Connection, run_id: str, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM results WHERE run_id = ? AND (correct IS NULL OR correct = 0) "
        "ORDER BY (correct IS NULL) DESC, score ASC LIMIT ?", (run_id, limit)).fetchall()


def runs_for_trend(conn: sqlite3.Connection, suite: str, last_n: int = 30) -> list[sqlite3.Row]:
    newest = conn.execute(
        "SELECT id, created_at, git_sha FROM runs WHERE suite = ? AND status = "
        "'completed' ORDER BY created_at DESC LIMIT ?", (suite, last_n)).fetchall()
    return list(reversed(newest))          # oldest -> newest of the newest N


def insert_event(conn: sqlite3.Connection, *, run_id: str | None, level: str, event: str,
                 payload_json: str) -> None:
    conn.execute(
        "INSERT INTO run_events (ts, run_id, level, event, payload_json) "
        "VALUES (?, ?, ?, ?, ?)", (utcnow(), run_id, level, event, payload_json))
    conn.commit()


def list_events(conn: sqlite3.Connection, run_id: str | None = None,
                limit: int = 50) -> list[sqlite3.Row]:
    sql = "SELECT * FROM run_events" + (" WHERE run_id = ?" if run_id else "") + \
          " ORDER BY id DESC LIMIT ?"
    params = (run_id, limit) if run_id else (limit,)
    return conn.execute(sql, params).fetchall()
