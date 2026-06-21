import sqlite3

from harness import db
from harness.db.migrations import _BASELINE, MIGRATIONS

ALL_VERSIONS = [m.version for m in MIGRATIONS]
TABLES = ("runs", "results", "metrics", "transcripts", "ingest_manifest",
          "transcript_quarantine", "llm_cache", "schema_migrations",
          "baselines", "gate_decisions", "baseline_history", "run_events")


def _tables(conn):
    return {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}


def test_fresh_db_applies_all(tmp_path):
    conn = db.connect(tmp_path / "fresh.db")
    assert db.migrate(conn) == ALL_VERSIONS == list(range(1, 10))
    assert set(TABLES) <= _tables(conn)
    conn.close()


def test_phase1_db_adopts_without_touching_rows(tmp_path):
    path = tmp_path / "phase1.db"
    conn = sqlite3.connect(path)
    for stmt in _BASELINE:                     # a real Phase 1 DB: schema, no tracking
        conn.execute(stmt)
    conn.execute("INSERT INTO runs (id, created_at, suite, model_id, config_json) "
                 "VALUES ('r1', '2026-01-01T00:00:00+00:00', 'vision_smoke', "
                 "'dummy_color_v1', '{}')")
    conn.commit()
    conn.close()

    conn = db.connect(path)
    assert db.migrate(conn) == ALL_VERSIONS      # 0001 is idempotent -> adopt is a no-op
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1
    assert db.migrate(conn) == []                # re-run is a no-op
    conn.close()


def test_status_reports_applied_and_pending(tmp_path):
    conn = db.connect(tmp_path / "s.db")
    rows = db.status(conn)
    assert [r["version"] for r in rows] == ALL_VERSIONS
    assert all(r["applied_at"] is None for r in rows)
    db.migrate(conn)
    rows = db.status(conn)
    assert all(r["applied_at"] is not None for r in rows)
    conn.close()


def test_init_db_accepts_connection_and_path(tmp_path):
    conn = db.connect(tmp_path / "a.db")
    assert db.init_db(conn) == ALL_VERSIONS      # Phase 1 signature: open connection
    conn.close()
    assert db.init_db(tmp_path / "b.db") == ALL_VERSIONS   # path convenience
