"""Gate engine scenarios over synthetic runs (shared make_run helper)."""
import json

import numpy as np

from harness import db
from harness.config import DatasetConfig, ModelConfig, SuiteConfig, Thresholds
from harness.gate.checks import GateCheck
from harness.gate.engine import GateReport, apply_benjamini_hochberg, evaluate_gate


def make_suite(name="vision_smoke", **thresholds) -> SuiteConfig:
    return SuiteConfig(
        name=name, kind="vision",
        model=ModelConfig(adapter="dummy_color", model_id="dummy_color_v1"),
        dataset=DatasetConfig(images_dir="data/samples/images",
                              labels_csv="data/samples/labels.csv"),
        thresholds=Thresholds(**thresholds))


def make_run(conn, suite, correct, *, scores=None, lats=None, ids=None,
             model_id="dummy_color_v1"):
    run_id = db.create_run(conn, suite=suite, model_id=model_id, config_json="{}")
    n = len(correct)
    ids = ids or [f"s{i:04d}" for i in range(n)]
    scores = scores or [0.7] * n
    lats = lats or [2.0] * n
    rows = [(run_id, ids[i], "red", "red" if correct[i] else "blue", correct[i],
             scores[i], lats[i], "{}") for i in range(n)]
    db.insert_results(conn, rows)
    db.upsert_metric(conn, run_id, "accuracy", sum(correct) / n if n else 0.0)
    db.upsert_metric(conn, run_id, "n_samples", float(n))
    db.finish_run(conn, run_id, "completed", 1.0)
    return run_id


def _conn(tmp_path):
    conn = db.connect(tmp_path / "g.db")
    db.migrate(conn)
    return conn


def _check(rep: GateReport, name: str) -> GateCheck:
    return next(c for c in rep.checks if c.name == name)


def test_identical_runs_pass(tmp_path):
    conn = _conn(tmp_path)
    correct = [1] * 57 + [0] * 3
    base = make_run(conn, "vision_smoke", correct)
    cand = make_run(conn, "vision_smoke", correct)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=base)
    assert rep.passed
    for name in ("min_accuracy", "accuracy_regression", "max_accuracy_drop",
                 "score_psi", "latency_regression"):
        assert _check(rep, name).passed, name
    conn.close()


def test_significant_regression_fails(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 60)
    cand = make_run(conn, "vision_smoke", [0] * 15 + [1] * 45)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=base)
    reg = _check(rep, "accuracy_regression")
    assert not reg.passed and reg.value < 0.05
    assert "mcnemar_exact(b=15, c=0)" in reg.detail
    assert not _check(rep, "max_accuracy_drop").passed
    assert not rep.passed
    conn.close()


def test_practical_only_drop(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 60)
    cand = make_run(conn, "vision_smoke", [0] * 2 + [1] * 58)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=base)
    assert _check(rep, "accuracy_regression").passed        # p = 0.5 > 0.05
    assert not _check(rep, "max_accuracy_drop").passed      # 0.0333 > 0.02
    conn.close()


def test_unpaired_fallback(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 60)
    cand = make_run(conn, "vision_smoke", [1] * 60,
                    ids=[f"t{i:04d}" for i in range(60)])
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=base)
    assert "two_prop_z" in _check(rep, "accuracy_regression").detail
    conn.close()


def test_no_baseline_absolute_only(tmp_path):
    conn = _conn(tmp_path)
    cand = make_run(conn, "vision_smoke", [1] * 57 + [0] * 3)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=None)
    assert _check(rep, "min_accuracy").passed
    for name in ("accuracy_regression", "max_accuracy_drop", "score_psi",
                 "latency_regression", "bootstrap_ci"):
        c = _check(rep, name)
        assert c.informational and "skipped" in c.detail, name
    assert rep.passed
    conn.close()


def test_latency_regression(tmp_path):
    conn = _conn(tmp_path)
    rng = np.random.default_rng(7)
    correct = [1] * 60
    base = make_run(conn, "vision_smoke", correct,
                    lats=list(rng.normal(100, 5, 60)))
    bad = make_run(conn, "vision_smoke", correct,
                   lats=list(rng.normal(160, 5, 60)))
    ok = make_run(conn, "vision_smoke", correct,
                  lats=list(rng.normal(104, 5, 60)))
    rep_bad = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=bad,
                            baseline_run=base)
    assert not _check(rep_bad, "latency_regression").passed
    rep_ok = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=ok,
                           baseline_run=base)
    assert _check(rep_ok, "latency_regression").passed      # significant but < +25%
    conn.close()


def _fake_report(p, drop):
    rep = GateReport(suite="s", candidate_run="c", baseline_run="b")
    rep.checks.append(GateCheck("accuracy_regression", True, p, 0.05, "raw",
                                extra={"raw_p": p, "drop": drop, "alpha": 0.05}))
    return rep


def test_bh_multi_suite():
    reps = [_fake_report(0.001, 0.1), _fake_report(0.03, 0.1), _fake_report(0.20, 0.1)]
    apply_benjamini_hochberg(reps, 0.05)
    assert [not r.checks[0].passed for r in reps] == [True, True, False]
    assert all(r.bh_applied for r in reps)
    assert "BH-adjusted across 3 suites" in reps[0].checks[0].detail


def test_bh_never_fails_improving_suite():
    reps = [_fake_report(0.001, -0.05), _fake_report(0.001, 0.1)]
    apply_benjamini_hochberg(reps, 0.05)
    assert reps[0].checks[0].passed          # drop <= 0: BH rejection alone can't fail it
    assert not reps[1].checks[0].passed


def test_bh_single_report_noop():
    rep = _fake_report(0.001, 0.1)
    apply_benjamini_hochberg([rep], 0.05)
    assert rep.checks[0].passed and not rep.bh_applied


def test_bh_ignores_informational_checks():
    """A policy-demoted regression check must not join the family: its p-value
    would change m and silently decide OTHER suites' verdicts."""
    deciding = _fake_report(0.03, 0.05)
    demoted = _fake_report(0.90, 0.0)
    demoted.checks[0] = GateCheck(
        demoted.checks[0].name, True, 0.90, 0.05, "demoted",
        informational=True, extra=demoted.checks[0].extra)
    apply_benjamini_hochberg([deciding, demoted], 0.05)
    # Family has < 2 deciding members -> BH is a no-op; the deciding suite keeps
    # its raw verdict (p=0.03 < 0.05, drop > 0 -> already failed pre-BH? no:
    # _fake_report constructs passed=True, so it must simply stay untouched).
    assert not deciding.bh_applied and not demoted.bh_applied


def test_report_json_shape(tmp_path):
    conn = _conn(tmp_path)
    base = make_run(conn, "vision_smoke", [1] * 60)
    cand = make_run(conn, "vision_smoke", [1] * 60)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=cand,
                        baseline_run=base)
    data = json.loads(rep.to_json())
    assert set(data) == {"suite", "candidate_run", "baseline_run", "passed",
                         "created_at", "bh_applied", "checks"}
    assert {"name", "passed", "value", "threshold", "detail", "informational",
            "extra"} <= set(data["checks"][0])
    conn.close()
