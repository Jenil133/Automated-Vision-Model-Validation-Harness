import pytest

from harness import db
from harness.config import load_harness_config, load_suite
from harness.errors import ConfigError
from harness.runners.vision_runner import run_vision_suite


def test_full_vision_run(project):
    cfg = load_harness_config()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    conn.close()

    suite = load_suite(cfg, "vision_smoke")
    run_id = run_vision_suite(cfg, suite)

    conn = db.connect(cfg.db_path)
    run = db.get_run(conn, run_id)
    metrics = db.get_metrics(conn, run_id)
    n_rows = conn.execute("SELECT COUNT(*) FROM results WHERE run_id = ?",
                          (run_id,)).fetchone()[0]
    conn.close()

    assert run["status"] == "completed"
    assert metrics["n_samples"] == 12
    assert metrics["accuracy"] == 1.0       # no mislabels; dummy model exact on clean data
    assert metrics["n_errors"] == 0
    assert n_rows == 12


def test_run_without_init_db_succeeds(project):
    """`harness run` before `harness init-db` must auto-create the schema, not crash."""
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    run_id = run_vision_suite(cfg, suite)
    conn = db.connect(cfg.db_path)
    assert db.get_run(conn, run_id)["status"] == "completed"
    conn.close()


def test_run_prefix_lookup(project):
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    run_id = run_vision_suite(cfg, suite)
    conn = db.connect(cfg.db_path)
    matches = db.find_runs(conn, run_id[:12])   # the truncated id `runs list` displays
    conn.close()
    assert len(matches) == 1
    assert matches[0]["id"] == run_id


def test_limit_below_one_raises(project):
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    with pytest.raises(ConfigError):
        run_vision_suite(cfg, suite, limit=0)
    with pytest.raises(ConfigError):
        run_vision_suite(cfg, suite, limit=-1)
