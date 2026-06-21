"""Numbered, forward-only migration engine.
Migration 0001 is the Phase 1 SCHEMA verbatim (all idempotent DDL), so a database
created by Phase 1's init-db adopts the engine with a no-op apply."""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .core import utcnow


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]


_BASELINE = (
    """CREATE TABLE IF NOT EXISTS runs (
    id          TEXT PRIMARY KEY,                 -- uuid4 hex
    created_at  TEXT NOT NULL,                    -- UTC ISO-8601
    suite       TEXT NOT NULL,                    -- e.g. 'vision_smoke'
    model_id    TEXT NOT NULL,                    -- e.g. 'dummy_color_v1'
    git_sha     TEXT,                             -- optional, set by CI in Phase 3
    status      TEXT NOT NULL DEFAULT 'running',  -- running|completed|failed
    duration_s  REAL,
    config_json TEXT NOT NULL                     -- resolved suite-config snapshot (audit)
)""",
    """CREATE TABLE IF NOT EXISTS results (
    run_id     TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    sample_id  TEXT NOT NULL,
    expected   TEXT,
    predicted  TEXT,
    correct    INTEGER,       -- 1 correct, 0 wrong, NULL = sample errored
    score      REAL,          -- model confidence (vision) / grade score (llm)
    latency_ms REAL,
    raw_json   TEXT,          -- full adapter output for auditability
    PRIMARY KEY (run_id, sample_id)
)""",
    """CREATE TABLE IF NOT EXISTS metrics (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    name   TEXT NOT NULL,
    value  REAL NOT NULL,
    PRIMARY KEY (run_id, name)
)""",
    "CREATE INDEX IF NOT EXISTS idx_runs_suite_created ON runs (suite, created_at)",
)

_TRANSCRIPTS = (
    """CREATE TABLE IF NOT EXISTS transcripts (
    id           TEXT PRIMARY KEY,      -- sha1("<source_file>:<line_no>") -> idempotent
    source_file  TEXT NOT NULL,
    line_no      INTEGER NOT NULL,
    ts           TEXT,                  -- event timestamp from the line (ISO-8601)
    session_id   TEXT,
    role         TEXT,                  -- user | assistant
    model_id     TEXT,
    latency_ms   REAL,
    total_tokens INTEGER,
    content_len  INTEGER,
    parsed_at    TEXT NOT NULL,
    raw_json     TEXT NOT NULL
)""",
    "CREATE INDEX IF NOT EXISTS idx_transcripts_source ON transcripts (source_file)",
    "CREATE INDEX IF NOT EXISTS idx_transcripts_ts ON transcripts (ts)",
)

_INGEST_MANIFEST = (
    """CREATE TABLE IF NOT EXISTS ingest_manifest (
    source_file        TEXT PRIMARY KEY,
    file_sha256        TEXT NOT NULL,
    size_bytes         INTEGER NOT NULL,
    lines_total        INTEGER NOT NULL,
    lines_ok           INTEGER NOT NULL,
    lines_quarantined  INTEGER NOT NULL,
    status             TEXT NOT NULL,   -- running | completed | failed
    started_at         TEXT NOT NULL,
    finished_at        TEXT
)""",
)

_QUARANTINE = (
    """CREATE TABLE IF NOT EXISTS transcript_quarantine (
    id             TEXT PRIMARY KEY,    -- sha1("<source_file>:<line_no>")
    source_file    TEXT NOT NULL,
    line_no        INTEGER NOT NULL,
    reason         TEXT NOT NULL,       -- invalid_json | missing_field:<f> | bad_type:<f>
    raw_line       TEXT NOT NULL,
    quarantined_at TEXT NOT NULL
)""",
    "CREATE INDEX IF NOT EXISTS idx_quarantine_reason ON transcript_quarantine (reason)",
)

_LLM_CACHE = (
    """CREATE TABLE IF NOT EXISTS llm_cache (
    key           TEXT PRIMARY KEY,     -- sha256 of canonical request JSON (see cache.py)
    model_id      TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    response_json TEXT NOT NULL         -- {"text": ..., "total_tokens": ..., "raw": {...}}
)""",
)

_BASELINES = (
    """CREATE TABLE IF NOT EXISTS baselines (
    suite       TEXT NOT NULL,
    model_id    TEXT NOT NULL,
    run_id      TEXT NOT NULL REFERENCES runs(id),
    promoted_at TEXT NOT NULL,
    checksum    TEXT,                      -- filled on export/import; NULL after bare promote
    PRIMARY KEY (suite, model_id)         -- one LIVE baseline per (suite, model)
)""",
)

_GATE_DECISIONS = (
    """CREATE TABLE IF NOT EXISTS gate_decisions (
    id            TEXT PRIMARY KEY,        -- uuid4 hex
    created_at    TEXT NOT NULL,
    suite         TEXT NOT NULL,
    candidate_run TEXT NOT NULL REFERENCES runs(id),
    baseline_run  TEXT REFERENCES runs(id),   -- NULL: gated without a baseline
    passed        INTEGER NOT NULL,           -- 1 pass, 0 fail
    policy_json   TEXT NOT NULL,              -- the policy that was evaluated (audit)
    report_json   TEXT NOT NULL               -- full GateReport serialization
)""",
    "CREATE INDEX IF NOT EXISTS idx_gate_candidate ON gate_decisions "
    "(candidate_run, created_at)",
)

_BASELINE_HISTORY = (
    """CREATE TABLE IF NOT EXISTS baseline_history (
    id         TEXT PRIMARY KEY,           -- uuid4 hex
    suite      TEXT NOT NULL,
    model_id   TEXT NOT NULL,
    run_id     TEXT NOT NULL,
    action     TEXT NOT NULL,              -- promote | rollback | import
    created_at TEXT NOT NULL
)""",
    "CREATE INDEX IF NOT EXISTS idx_bhist ON baseline_history (suite, model_id, created_at)",
)

_RUN_EVENTS = (
    """CREATE TABLE IF NOT EXISTS run_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,
    run_id       TEXT,                     -- NULL for non-run events (e.g. ingest)
    level        TEXT NOT NULL,            -- debug | info | warning | error
    event        TEXT NOT NULL,            -- run_started | run_finished | file_ingested |
                                           -- gate_decided | span
    payload_json TEXT NOT NULL
)""",
    "CREATE INDEX IF NOT EXISTS idx_events_run ON run_events (run_id, id)",
)

# Append-only.
MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "baseline_schema", _BASELINE),
    Migration(2, "transcripts", _TRANSCRIPTS),
    Migration(3, "ingest_manifest", _INGEST_MANIFEST),
    Migration(4, "transcript_quarantine", _QUARANTINE),
    Migration(5, "llm_cache", _LLM_CACHE),
    Migration(6, "baselines", _BASELINES),
    Migration(7, "gate_decisions", _GATE_DECISIONS),
    Migration(8, "baseline_history", _BASELINE_HISTORY),
    Migration(9, "run_events", _RUN_EVENTS),
)


def _ensure_tracking(conn: sqlite3.Connection) -> None:
    conn.execute("""CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)""")


def migrate(conn: sqlite3.Connection) -> list[int]:
    _ensure_tracking(conn)
    applied = {r[0] for r in conn.execute("SELECT version FROM schema_migrations")}
    done: list[int] = []
    for m in MIGRATIONS:
        if m.version in applied:
            continue
        for stmt in m.statements:
            conn.execute(stmt)
        conn.execute("INSERT INTO schema_migrations VALUES (?, ?, ?)",
                     (m.version, m.name, utcnow()))
        done.append(m.version)
    conn.commit()
    return done


def status(conn: sqlite3.Connection) -> list[dict]:
    _ensure_tracking(conn)
    applied = {r["version"]: r["applied_at"]
               for r in conn.execute("SELECT * FROM schema_migrations")}
    return [{"version": m.version, "name": m.name, "applied_at": applied.get(m.version)}
            for m in MIGRATIONS]
