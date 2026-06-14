import math

import yaml

from harness import db
from harness.config import load_harness_config, load_suite
from harness.metrics.consistency import modal_agreement, normalized_entropy
from harness.runners.vision_runner import run_vision_suite


def test_one_outlier():
    groups = {"q": ["x", "x", "y"]}
    assert math.isclose(modal_agreement(groups), 2 / 3)
    assert math.isclose(normalized_entropy(groups), 0.579, abs_tol=0.001)


def test_all_identical():
    groups = {"a": ["same", "same", "same"], "b": ["Same ", "  same"]}   # normalized
    assert modal_agreement(groups) == 1.0
    assert normalized_entropy(groups) == 0.0


def test_all_distinct():
    groups = {"q": ["a", "b", "c", "d"]}
    assert modal_agreement(groups) == 0.25
    assert normalized_entropy(groups) == 1.0


def test_empty_and_singleton_groups():
    assert modal_agreement({}) == 0.0
    assert normalized_entropy({}) == 0.0
    assert modal_agreement({"q": ["only"]}) == 1.0
    assert normalized_entropy({"q": ["only"]}) == 0.0


def test_vision_repeats_report_perfect_consistency(project):
    """DoD: deterministic vision model + repeats: 2 -> consistency 1.0 / entropy 0.0,
    and p95_latency_ms present on the run."""
    suite_path = project / "configs" / "suites" / "vision_smoke.yaml"
    data = yaml.safe_load(suite_path.read_text())
    data["repeats"] = 2
    suite_path.write_text(yaml.safe_dump(data))

    cfg = load_harness_config()
    run_id = run_vision_suite(cfg, load_suite(cfg, "vision_smoke"))
    conn = db.connect(cfg.db_path)
    m = db.get_metrics(conn, run_id)
    n_rows = conn.execute("SELECT COUNT(*) FROM results WHERE run_id = ?",
                          (run_id,)).fetchone()[0]
    conn.close()
    assert m["consistency_rate"] == 1.0
    assert m["consistency_entropy"] == 0.0
    assert "p95_latency_ms" in m
    assert n_rows == 12                        # repeat passes are votes, not rows
