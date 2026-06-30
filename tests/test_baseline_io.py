import pytest

from harness import db
from harness.errors import HarnessError
from harness.gate.baseline_io import (
    export_baseline,
    import_baseline,
    rollback_baseline,
    verify_file,
)
from tests.test_gate_engine import make_run


def _conn(path):
    conn = db.connect(path)
    db.migrate(conn)
    return conn


def _promote(conn, run_id):
    r = db.get_run(conn, run_id)
    db.set_baseline(conn, suite=r["suite"], model_id=r["model_id"], run_id=run_id)
    db.add_baseline_history(conn, suite=r["suite"], model_id=r["model_id"],
                            run_id=run_id, action="promote")


def test_export_import_roundtrip(tmp_path):
    conn = _conn(tmp_path / "a.db")
    run = make_run(conn, "vision_smoke", [1] * 57 + [0] * 3)
    _promote(conn, run)
    path = export_baseline(conn, "vision_smoke", "dummy_color_v1", tmp_path / "b.json")
    assert verify_file(path)
    source_map = db.get_correct_map(conn, run)
    conn.close()

    fresh = _conn(tmp_path / "fresh.db")
    imported = import_baseline(fresh, path)
    assert imported == run                               # original id preserved
    assert db.get_correct_map(fresh, imported) == source_map
    assert db.get_baseline(fresh, "vision_smoke", "dummy_color_v1")["run_id"] == run

    n_before = fresh.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    import_baseline(fresh, path)                         # idempotent re-import
    assert fresh.execute("SELECT COUNT(*) FROM results").fetchone()[0] == n_before
    fresh.close()


def test_reimport_preserves_raw_json(tmp_path):
    """Importing the golden file back into the DB that produced it must not
    rewrite existing result rows with raw_json = NULL."""
    conn = _conn(tmp_path / "a.db")
    run = make_run(conn, "vision_smoke", [1] * 60)
    conn.execute("UPDATE results SET raw_json = '{\"audit\": 1}' WHERE run_id = ?",
                 (run,))
    conn.commit()
    _promote(conn, run)
    path = export_baseline(conn, "vision_smoke", "dummy_color_v1", tmp_path / "b.json")
    import_baseline(conn, path)
    kept = conn.execute("SELECT COUNT(*) FROM results WHERE run_id = ? "
                        "AND raw_json IS NOT NULL", (run,)).fetchone()[0]
    assert kept == 60
    conn.close()


def test_export_does_not_touch_promoted_at(tmp_path):
    conn = _conn(tmp_path / "a.db")
    run = make_run(conn, "vision_smoke", [1] * 60)
    _promote(conn, run)
    conn.execute("UPDATE baselines SET promoted_at = '2026-01-01T00:00:00+00:00'")
    conn.commit()
    export_baseline(conn, "vision_smoke", "dummy_color_v1", tmp_path / "b.json")
    row = db.get_baseline(conn, "vision_smoke", "dummy_color_v1")
    assert row["promoted_at"] == "2026-01-01T00:00:00+00:00"   # export != activation
    assert row["checksum"] is not None
    conn.close()


def test_partial_import_rolls_back(tmp_path):
    """A failure mid-import must leave NOTHING committed — no half-imported run."""
    import hashlib as _hashlib
    import json as _json

    conn = _conn(tmp_path / "a.db")
    run = make_run(conn, "vision_smoke", [1] * 60)
    _promote(conn, run)
    path = export_baseline(conn, "vision_smoke", "dummy_color_v1", tmp_path / "b.json")
    conn.close()

    # Corrupt one metric to a non-float and recompute a self-consistent checksum,
    # so verify_file passes and the failure happens mid-import.
    payload = _json.loads(path.read_text())
    payload["metrics"]["accuracy"] = "not-a-number"
    body = {k: v for k, v in payload.items() if k != "checksum"}
    payload["checksum"] = _hashlib.sha256(
        _json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path.write_text(_json.dumps(payload))

    fresh = _conn(tmp_path / "fresh.db")
    with pytest.raises(ValueError):
        import_baseline(fresh, path)
    for table in ("runs", "results", "metrics", "baselines", "baseline_history"):
        assert fresh.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    fresh.close()


def test_tamper_detection(tmp_path):
    conn = _conn(tmp_path / "a.db")
    run = make_run(conn, "vision_smoke", [1] * 60)
    _promote(conn, run)
    path = export_baseline(conn, "vision_smoke", "dummy_color_v1", tmp_path / "b.json")
    conn.close()

    text = path.read_text()
    path.write_text(text.replace('"accuracy": 1.0', '"accuracy": 0.9', 1))
    fresh = _conn(tmp_path / "fresh.db")
    with pytest.raises(HarnessError, match="checksum mismatch"):
        import_baseline(fresh, path)
    fresh.close()


def test_wrong_schema_version(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text('{"schema_version": 1, "checksum": "x"}')
    with pytest.raises(HarnessError, match="schema_version"):
        verify_file(p)


def test_rollback(tmp_path):
    conn = _conn(tmp_path / "a.db")
    run_a = make_run(conn, "vision_smoke", [1] * 60)
    run_b = make_run(conn, "vision_smoke", [1] * 59 + [0])
    _promote(conn, run_a)
    _promote(conn, run_b)
    assert db.get_baseline(conn, "vision_smoke", "dummy_color_v1")["run_id"] == run_b

    restored = rollback_baseline(conn, "vision_smoke", "dummy_color_v1")
    assert restored == run_a
    assert db.get_baseline(conn, "vision_smoke", "dummy_color_v1")["run_id"] == run_a
    actions = [h["action"] for h in
               db.baseline_history(conn, "vision_smoke", "dummy_color_v1")]
    assert actions[0] == "rollback" and set(actions) == {"promote", "rollback"}

    with pytest.raises(HarnessError, match="no baseline to roll back"):
        rollback_baseline(conn, "vision_smoke", "other_model")
    conn.close()
