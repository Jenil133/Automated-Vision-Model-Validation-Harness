import numpy as np

from harness import db
from harness.metrics.drift import (MIN_N, chi2_pvalue, ks_pvalue, psi,
                                   transcript_latency_drift)

rng = np.random.default_rng(42)


def test_psi_same_distribution_is_small():
    a = rng.normal(0, 1, 2000)
    b = rng.normal(0, 1, 2000)
    assert psi(a, b) < 0.05


def test_psi_shifted_distribution_is_large():
    a = rng.normal(0, 1, 2000)
    b = rng.normal(1, 1, 2000)
    assert psi(a, b) > 0.25


def test_ks_pvalue_detects_shift():
    a = rng.normal(0, 1, 2000)
    b = rng.normal(1, 1, 2000)
    assert ks_pvalue(a, b) < 1e-10
    assert ks_pvalue(a, a) == 1.0


def test_constant_reference_gives_zero_psi():
    assert psi(np.full(100, 5.0), rng.normal(0, 1, 100)) == 0.0


def test_chi2_label_mix():
    assert chi2_pvalue(["a"] * 90 + ["b"] * 10, ["a"] * 10 + ["b"] * 90) < 0.05
    assert chi2_pvalue(["a"] * 90 + ["b"] * 10, ["a"] * 90 + ["b"] * 10) > 0.9
    assert chi2_pvalue(["a"] * 50, ["a"] * 50) == 1.0     # <2 categories


def test_transcript_latency_drift(tmp_path):
    conn = db.connect(tmp_path / "t.db")
    db.migrate(conn)
    rows = []
    for i, lat in enumerate(rng.lognormal(4.5, 0.6, 500)):
        rows.append((f"a{i}", "f", i, f"2026-01-01T00:{i % 60:02d}:00+00:00",
                     None, "assistant", "model-a", float(lat), 100, 10, "now", "{}"))
    for i, lat in enumerate(rng.lognormal(4.9, 0.6, 500)):
        rows.append((f"b{i}", "f", 1000 + i, f"2026-02-01T00:{i % 60:02d}:00+00:00",
                     None, "assistant", "model-a", float(lat), 100, 10, "now", "{}"))
    conn.executemany("INSERT INTO transcripts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()

    out = transcript_latency_drift(conn, "2026-01-15T00:00:00+00:00")
    assert out["drift_psi_latency"] > 0.1
    assert out["drift_ks_pvalue_latency"] < 1e-6

    # MIN_N guard: split leaving nothing on one side -> {}
    assert transcript_latency_drift(conn, "2030-01-01T00:00:00+00:00") == {}
    conn.close()


def test_min_n_is_importable():
    assert MIN_N == 20
