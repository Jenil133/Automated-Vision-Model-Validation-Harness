"""Pure statistics for the release gate. Design notes (so nobody re-derives them wrong):

- PAIRED case (identical sample_id sets — the normal case for seeded suites): exact
  McNemar on discordant pairs. b = baseline-correct & candidate-wrong; c = reverse.
  Two-sided exact p = binomtest(min(b, c), b + c, 0.5). Pairing removes dataset
  variance -> far more power at n≈60 than comparing two proportions.
- UNPAIRED fallback (sets differ, e.g. --limit): pooled two-proportion z, two-sided.
- LATENCY: Mann-Whitney U (rank test; latency is heavy-tailed, not normal).
- BOOTSTRAP: percentile CI on the accuracy delta, fixed seed 1234, 10k resamples,
  vectorized. Informational only — reproducible context, never a decision input.
- BH: Benjamini–Hochberg step-up over a family of p-values; returns rejection flags.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0                    # zero discordant pairs: identical behavior
    return float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)


def two_proportion_z_p(k1: int, n1: int, k2: int, n2: int) -> float:
    if min(n1, n2) == 0:
        return 1.0
    p1, p2, p = k1 / n1, k2 / n2, (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    return float(2 * stats.norm.sf(abs((p1 - p2) / se)))


def mann_whitney_p(a: list[float], b: list[float]) -> float:
    if min(len(a), len(b)) < 2:
        return 1.0
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def bootstrap_delta_ci(cand: list[int], base: list[int], *, n_boot: int = 10_000,
                       seed: int = 1234, level: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)          # fixed seed: gate output is reproducible
    c = np.asarray(cand, float)
    b = np.asarray(base, float)
    cm = c[rng.integers(0, len(c), (n_boot, len(c)))].mean(axis=1)
    bm = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(axis=1)
    lo, hi = np.quantile(cm - bm, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def benjamini_hochberg(pvals: list[float], alpha: float) -> list[bool]:
    """Step-up FDR control. Returns per-input rejection flags (True = significant)."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    k = 0
    for rank, i in enumerate(order, 1):
        if pvals[i] <= alpha * rank / m:
            k = rank
    rejected = [False] * m
    for rank, i in enumerate(order, 1):
        if rank <= k:
            rejected[i] = True
    return rejected
