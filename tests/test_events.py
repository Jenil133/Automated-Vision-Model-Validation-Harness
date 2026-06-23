import json

from harness import db
from harness.obs.events import emit, span


def _conn(tmp_path):
    conn = db.connect(tmp_path / "e.db")
    db.migrate(conn)
    return conn


def test_emit_list_roundtrip(tmp_path):
    conn = _conn(tmp_path)
    emit(conn, "run_started", run_id="r1", suite="vision_smoke", n_samples=60)
    emit(conn, "run_finished", run_id="r1", status="completed")
    rows = db.list_events(conn, "r1")
    assert [r["event"] for r in rows] == ["run_finished", "run_started"]   # newest first
    payload = json.loads(rows[1]["payload_json"])
    assert payload == {"suite": "vision_smoke", "n_samples": 60}
    assert db.list_events(conn, "other") == []
    conn.close()


def test_span_records_duration(tmp_path):
    conn = _conn(tmp_path)
    with span(conn, "parse", run_id="r2"):
        sum(range(1000))
    row = db.list_events(conn, "r2")[0]
    assert row["event"] == "span" and row["level"] == "debug"
    payload = json.loads(row["payload_json"])
    assert payload["name"] == "parse" and payload["seconds"] >= 0.0
    conn.close()


def test_runner_emits_events(project):
    from harness.config import load_harness_config, load_suite
    from harness.runners.vision_runner import run_vision_suite

    cfg = load_harness_config()
    run_id = run_vision_suite(cfg, load_suite(cfg, "vision_smoke"))
    conn = db.connect(cfg.db_path)
    events = [r["event"] for r in db.list_events(conn, run_id)]
    conn.close()
    assert events == ["run_finished", "run_started"]
