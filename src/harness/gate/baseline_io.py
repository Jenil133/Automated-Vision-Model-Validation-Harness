"""Baseline lifecycle IO: checksummed export/import + rollback.
The committed baseline JSON is a golden file; the sha256 checksum (computed over the
canonical payload minus the checksum field) rejects hand-edits and corruption at
import, so tampered references never enter the DB."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

from .. import db
from ..errors import HarnessError

SCHEMA_VERSION = 2


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def compute_checksum(payload: dict) -> str:
    body = {k: v for k, v in payload.items() if k != "checksum"}
    return hashlib.sha256(_canonical(body).encode()).hexdigest()


def export_baseline(conn: sqlite3.Connection, suite: str, model_id: str,
                    out_path: Path) -> Path:
    row = db.get_baseline(conn, suite, model_id)
    if row is None:
        raise HarnessError(f"no promoted baseline for {suite!r} / {model_id!r}")
    run = db.get_run(conn, row["run_id"])
    if run is None:
        raise HarnessError(f"baseline run {row['run_id']!r} no longer exists")
    payload: dict = {"schema_version": SCHEMA_VERSION, "suite": suite,
                     "model_id": model_id, "run": dict(run),
                     "metrics": db.get_metrics(conn, run["id"]),
                     "results": db.get_results_for_export(conn, run["id"])}
    payload["checksum"] = compute_checksum(payload)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Checksum-only UPDATE after a successful file write: export is not an
    # activation event, so it must not touch promoted_at (set_baseline would).
    conn.execute("UPDATE baselines SET checksum = ? WHERE suite = ? AND model_id = ?",
                 (payload["checksum"], suite, model_id))
    conn.commit()
    return out_path


def verify_file(path: Path) -> str:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HarnessError(f"cannot read baseline file {path}: {exc}") from exc
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise HarnessError(f"unsupported baseline schema_version in {path}")
    expected = payload.get("checksum")
    actual = compute_checksum(payload)
    if expected != actual:
        raise HarnessError(f"baseline checksum mismatch in {path}: file is corrupted "
                           f"or was hand-edited (expected {expected!r})")
    return actual


def import_baseline(conn: sqlite3.Connection, path: Path) -> str:
    verify_file(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    run = payload["run"]
    # ONE transaction, raw SQL only (the db helpers self-commit, which would
    # persist a partial import if a later statement failed). All-or-nothing.
    try:
        # Original run id preserved -> idempotent re-imports, intact provenance.
        conn.execute(
            "INSERT OR IGNORE INTO runs (id, created_at, suite, model_id, git_sha, "
            "status, duration_s, config_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run["id"], run["created_at"], run["suite"], run["model_id"],
             run["git_sha"], run["status"], run["duration_s"], run["config_json"]))
        # INSERT OR IGNORE, not REPLACE: re-importing over the run that produced
        # the export must not rewrite existing rows with raw_json = NULL (the
        # golden file drops the audit column on purpose).
        conn.executemany(
            "INSERT OR IGNORE INTO results (run_id, sample_id, expected, predicted, "
            "correct, score, latency_ms, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
            [(run["id"], r["sample_id"], r["expected"], r["predicted"], r["correct"],
              r["score"], r["latency_ms"]) for r in payload["results"]])
        conn.executemany(
            "INSERT OR REPLACE INTO metrics (run_id, name, value) VALUES (?, ?, ?)",
            [(run["id"], name, float(value))
             for name, value in payload["metrics"].items()])
        conn.execute(
            "INSERT OR REPLACE INTO baselines (suite, model_id, run_id, promoted_at, "
            "checksum) VALUES (?, ?, ?, ?, ?)",
            (payload["suite"], payload["model_id"], run["id"], db.utcnow(),
             payload["checksum"]))
        conn.execute(
            "INSERT INTO baseline_history (id, suite, model_id, run_id, action, "
            "created_at) VALUES (?, ?, ?, ?, 'import', ?)",
            (uuid.uuid4().hex, payload["suite"], payload["model_id"], run["id"],
             db.utcnow()))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return run["id"]


def rollback_baseline(conn: sqlite3.Connection, suite: str, model_id: str) -> str:
    cur = db.get_baseline(conn, suite, model_id)
    if cur is None:
        raise HarnessError(f"no baseline to roll back for {suite!r} / {model_id!r}")
    # History, not vibes: activate the most recent entry whose run differs from the
    # current baseline — promote A, promote B, rollback must land on A.
    for row in db.baseline_history(conn, suite, model_id, limit=50):
        if row["run_id"] != cur["run_id"]:
            db.set_baseline(conn, suite=suite, model_id=model_id, run_id=row["run_id"])
            db.add_baseline_history(conn, suite=suite, model_id=model_id,
                                    run_id=row["run_id"], action="rollback")
            return row["run_id"]
    raise HarnessError("no previous baseline in history to roll back to")
