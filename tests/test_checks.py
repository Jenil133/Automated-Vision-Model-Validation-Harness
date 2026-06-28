import pytest

from harness import db
from harness.config import Thresholds
from harness.gate.checks import CHECKS, GateContext
from harness.registry import RegistryError
from tests.test_gate_engine import make_run


def _ctx(conn, cand, base=None, **thresholds):
    return GateContext(conn, "vision_smoke", Thresholds(**thresholds), cand, base)


def _conn(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.migrate(conn)
    return conn


def test_names_and_unknown():
    assert CHECKS.names() == ["accuracy_regression", "bootstrap_ci",
                              "latency_regression", "max_accuracy_drop",
                              "min_accuracy", "min_consistency", "score_psi"]
    with pytest.raises(RegistryError, match="unknown gate check"):
        CHECKS.get("nope")


def test_min_accuracy_paths(tmp_path):
    conn = _conn(tmp_path)
    good = make_run(conn, "vision_smoke", [1] * 58 + [0] * 2)
    bad = make_run(conn, "vision_smoke", [1] * 30 + [0] * 30)
    check = CHECKS.get("min_accuracy")
    assert check(_ctx(conn, good), {}).passed
    assert not check(_ctx(conn, bad), {}).passed
    assert check(_ctx(conn, bad), {"floor": 0.4}).passed is not False  # override passes
    empty = db.create_run(conn, suite="vision_smoke", model_id="m", config_json="{}")
    c = check(_ctx(conn, empty), {})
    assert not c.passed and "no accuracy metric" in c.detail
    conn.close()


def test_min_consistency_paths(tmp_path):
    conn = _conn(tmp_path)
    run = make_run(conn, "vision_smoke", [1] * 60)
    check = CHECKS.get("min_consistency")
    c = check(_ctx(conn, run), {})
    assert c.informational and "no min_consistency threshold" in c.detail
    c = check(_ctx(conn, run, min_consistency=0.8), {})
    assert c.informational and "no consistency_rate metric" in c.detail
    db.upsert_metric(conn, run, "consistency_rate", 0.9)
    assert check(_ctx(conn, run, min_consistency=0.8), {}).passed
    assert not check(_ctx(conn, run, min_consistency=0.95), {}).passed
    conn.close()


def test_score_psi_skip_and_fail(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 60,
                    scores=[0.6 + (i % 10) * 0.01 for i in range(60)])
    shifted = make_run(conn, "vision_smoke", [1] * 60,
                       scores=[0.9 + (i % 10) * 0.005 for i in range(60)])
    tiny = make_run(conn, "vision_smoke", [1] * 5, scores=[0.7] * 5)
    check = CHECKS.get("score_psi")
    assert not check(_ctx(conn, shifted, base), {}).passed
    c = check(_ctx(conn, tiny, base), {})
    assert c.informational and "skipped" in c.detail
    conn.close()


def test_get_latencies_excludes_cache_hit_zeros(tmp_path):
    """Cache-hit rows carry latency_ms = 0.0 (no model call); latency
    distributions for the gate and reports must not include them."""
    conn = _conn(tmp_path)
    run = make_run(conn, "vision_smoke", [1] * 40,
                   lats=[0.0] * 30 + [100.0] * 10)   # 30 warm rows, 10 real calls
    lats = db.get_latencies(conn, run)
    assert len(lats) == 10 and all(v > 0 for v in lats)
    conn.close()


def test_bootstrap_ci_informational(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 55 + [0] * 5)
    cand = make_run(conn, "vision_smoke", [1] * 50 + [0] * 10)
    c = CHECKS.get("bootstrap_ci")(_ctx(conn, cand, base), {})
    assert c.informational and "95% CI" in c.detail
    conn.close()
