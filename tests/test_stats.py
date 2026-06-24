import math

from hypothesis import given
from hypothesis import strategies as st

from harness.gate.stats import (
    benjamini_hochberg,
    bootstrap_delta_ci,
    mann_whitney_p,
    mcnemar_exact_p,
    two_proportion_z_p,
)


def test_mcnemar_exact_values():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(15, 0) < 1e-3
    assert mcnemar_exact_p(1, 1) == 1.0


def test_two_proportion_z_symmetric():
    assert math.isclose(two_proportion_z_p(50, 60, 40, 60),
                        two_proportion_z_p(40, 60, 50, 60))
    assert two_proportion_z_p(0, 0, 5, 10) == 1.0
    assert two_proportion_z_p(30, 60, 30, 60) == 1.0    # se path: identical proportions


def test_mann_whitney_guards():
    assert mann_whitney_p([1.0], [2.0]) == 1.0          # < 2 per side
    assert mann_whitney_p(list(range(50)), [x + 100 for x in range(50)]) < 1e-6


def test_bootstrap_deterministic():
    cand = [1] * 50 + [0] * 10
    base = [1] * 55 + [0] * 5
    assert bootstrap_delta_ci(cand, base) == bootstrap_delta_ci(cand, base)
    lo, hi = bootstrap_delta_ci(cand, base)
    assert lo <= hi


def test_bh_edges():
    assert benjamini_hochberg([], 0.05) == []
    assert benjamini_hochberg([1.0, 1.0, 1.0], 0.05) == [False, False, False]
    assert benjamini_hochberg([0.0, 0.0], 0.05) == [True, True]


def test_bh_textbook_vector():
    # Classic example: m=5, alpha=0.05 -> thresholds 0.01, 0.02, 0.03, 0.04, 0.05.
    # Sorted ps 0.005, 0.011, 0.02, 0.04, 0.5: largest rank with p<=thr is rank 4.
    ps = [0.04, 0.005, 0.5, 0.011, 0.02]
    assert benjamini_hochberg(ps, 0.05) == [True, True, False, True, True]


@given(st.integers(0, 200), st.integers(0, 200))
def test_mcnemar_symmetric_and_bounded(b, c):
    p = mcnemar_exact_p(b, c)
    assert 0.0 <= p <= 1.0
    assert p == mcnemar_exact_p(c, b)


@given(st.integers(0, 50), st.integers(1, 50), st.integers(0, 50), st.integers(1, 50))
def test_z_bounded(k1, n1, k2, n2):
    p = two_proportion_z_p(min(k1, n1), n1, min(k2, n2), n2)
    assert 0.0 <= p <= 1.0


@given(st.lists(st.floats(0.0, 1.0), max_size=20),
       st.floats(0.01, 0.2), st.floats(0.0, 0.5))
def test_bh_monotone_in_alpha(ps, alpha, bump):
    lo = benjamini_hochberg(ps, alpha)
    hi = benjamini_hochberg(ps, min(alpha + bump, 1.0))
    assert len(lo) == len(ps) == len(hi)
    for a, b in zip(lo, hi, strict=True):
        assert (not a) or b            # rejected at alpha => rejected at bigger alpha
