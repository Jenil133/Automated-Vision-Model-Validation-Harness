import pytest

from harness.config import Thresholds
from harness.errors import ConfigError
from harness.gate.policy import default_policy, load_policy
from tests.test_gate_engine import make_suite


def test_synthesis_without_consistency():
    pol = default_policy(Thresholds())
    names = [c.name for c in pol.checks]
    assert names == ["min_accuracy", "accuracy_regression", "max_accuracy_drop",
                     "score_psi", "latency_regression", "bootstrap_ci"]
    assert pol.checks[-1].informational


def test_synthesis_with_consistency():
    pol = default_policy(Thresholds(min_consistency=0.8))
    assert "min_consistency" in [c.name for c in pol.checks]


def test_explicit_policy_roundtrip():
    suite = make_suite()
    suite = suite.model_copy(update={"gate": {"checks": [
        {"name": "min_accuracy", "params": {"floor": 0.85}},
        {"name": "latency_regression", "informational": True},
    ]}})
    pol = load_policy(suite)
    assert [c.name for c in pol.checks] == ["min_accuracy", "latency_regression"]
    assert pol.checks[0].params == {"floor": 0.85}
    assert pol.checks[1].informational


def test_unknown_check_name():
    suite = make_suite().model_copy(update={"gate": {"checks": [{"name": "wat"}]}})
    with pytest.raises(ConfigError, match="unknown gate check 'wat'.*accuracy_regression"):
        load_policy(suite)


def test_empty_checks_rejected():
    suite = make_suite().model_copy(update={"gate": {"checks": []}})
    with pytest.raises(ConfigError, match="invalid gate policy"):
        load_policy(suite)


def test_informational_demotion_honored_by_engine(tmp_path):
    from harness import db
    from harness.gate.engine import evaluate_gate
    from tests.test_gate_engine import make_run

    conn = db.connect(tmp_path / "p.db")
    db.migrate(conn)
    cand = make_run(conn, "vision_smoke", [0] * 60)      # fails min_accuracy hard
    suite = make_suite().model_copy(update={"gate": {"checks": [
        {"name": "min_accuracy", "informational": True}]}})
    rep = evaluate_gate(conn, suite_cfg=suite, candidate_run=cand, baseline_run=None)
    assert rep.checks[0].informational
    assert "demoted to informational" in rep.checks[0].detail
    assert rep.passed                                     # demoted check cannot fail the gate
    conn.close()
