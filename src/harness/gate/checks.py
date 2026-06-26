"""CHECKS registry + GateContext + the seven built-in checks.
Checks are pure functions of (ctx, params); the context owns all DB reads so each
dataset is fetched once. Informational checks are shown but never decide."""
from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from .. import db
from ..config import Thresholds
from ..metrics.drift import MIN_N, psi
from ..registry import Registry
from . import stats


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    value: float | None
    threshold: float | None
    detail: str
    informational: bool = False           # True => shown, never affects the verdict
    extra: dict[str, Any] = field(default_factory=dict)   # machine-readable (BH uses this)


class GateContext:
    """Lazy, cached access to everything checks need."""

    def __init__(self, conn: sqlite3.Connection, suite: str, thresholds: Thresholds,
                 candidate_run: str, baseline_run: str | None):
        self.conn, self.suite, self.thresholds = conn, suite, thresholds
        self.candidate_run, self.baseline_run = candidate_run, baseline_run

    @cached_property
    def candidate_metrics(self) -> dict[str, float]:
        return db.get_metrics(self.conn, self.candidate_run)

    @cached_property
    def candidate_correct(self) -> dict[str, int]:
        return db.get_correct_map(self.conn, self.candidate_run)

    @cached_property
    def baseline_correct(self) -> dict[str, int]:
        return db.get_correct_map(self.conn, self.baseline_run) if self.baseline_run else {}

    @cached_property
    def candidate_scores(self) -> list[float]:
        return db.get_scores(self.conn, self.candidate_run)

    @cached_property
    def baseline_scores(self) -> list[float]:
        return db.get_scores(self.conn, self.baseline_run) if self.baseline_run else []

    @cached_property
    def candidate_latencies(self) -> list[float]:
        return db.get_latencies(self.conn, self.candidate_run)

    @cached_property
    def baseline_latencies(self) -> list[float]:
        return db.get_latencies(self.conn, self.baseline_run) if self.baseline_run else []

    @property
    def paired(self) -> bool:
        return bool(self.candidate_correct) and \
            set(self.candidate_correct) == set(self.baseline_correct)

    @property
    def accuracy_pair(self) -> tuple[float, float]:
        acc_c = self.candidate_metrics.get("accuracy", 0.0)
        bm = self.baseline_correct
        acc_b = (sum(bm.values()) / len(bm)) if bm else 0.0
        return acc_c, acc_b


CheckFn = Callable[[GateContext, dict], GateCheck]
CHECKS: Registry[CheckFn] = Registry("gate check")     # third reuse of Registry


def _skip(name: str, why: str) -> GateCheck:
    return GateCheck(name, True, None, None, f"skipped: {why}", informational=True)


@CHECKS.register("min_accuracy")
def _min_accuracy(ctx: GateContext, params: dict) -> GateCheck:
    floor = float(params.get("floor", ctx.thresholds.min_accuracy))
    acc = ctx.candidate_metrics.get("accuracy")
    if acc is None:
        return GateCheck("min_accuracy", False, None, floor,
                         "candidate run has no accuracy metric")
    return GateCheck("min_accuracy", acc >= floor, acc, floor,
                     f"candidate accuracy {acc:.4f} vs floor {floor:.4f}")


@CHECKS.register("accuracy_regression")
def _accuracy_regression(ctx: GateContext, params: dict) -> GateCheck:
    if ctx.baseline_run is None:
        return _skip("accuracy_regression", "no promoted baseline")
    alpha = float(params.get("alpha", ctx.thresholds.alpha))
    acc_c, acc_b = ctx.accuracy_pair
    drop = acc_b - acc_c
    if ctx.paired:
        cand, base = ctx.candidate_correct, ctx.baseline_correct
        b = sum(1 for s in base if base[s] == 1 and cand[s] == 0)
        c = sum(1 for s in base if base[s] == 0 and cand[s] == 1)
        p, method = stats.mcnemar_exact_p(b, c), f"mcnemar_exact(b={b}, c={c})"
    else:
        p = stats.two_proportion_z_p(sum(ctx.candidate_correct.values()),
                                     len(ctx.candidate_correct),
                                     sum(ctx.baseline_correct.values()),
                                     len(ctx.baseline_correct))
        method = (f"two_prop_z(n_cand={len(ctx.candidate_correct)}, "
                  f"n_base={len(ctx.baseline_correct)})")
    caution = "; caution: n<30, low power" \
        if min(len(ctx.candidate_correct), len(ctx.baseline_correct)) < 30 else ""
    # DUAL criterion: fail only when the drop is real (>0) AND significant.
    return GateCheck("accuracy_regression", not (drop > 0 and p < alpha), p, alpha,
                     f"{method}; baseline acc {acc_b:.4f}, drop {drop:+.4f}, "
                     f"p={p:.4f}{caution}",
                     extra={"drop": drop, "raw_p": p, "alpha": alpha})


@CHECKS.register("max_accuracy_drop")
def _max_drop(ctx: GateContext, params: dict) -> GateCheck:
    if ctx.baseline_run is None:
        return _skip("max_accuracy_drop", "no promoted baseline")
    limit = float(params.get("limit", ctx.thresholds.max_accuracy_drop))
    acc_c, acc_b = ctx.accuracy_pair
    drop = acc_b - acc_c
    return GateCheck("max_accuracy_drop", drop <= limit, drop, limit,
                     f"practical drop {drop:+.4f}")


@CHECKS.register("score_psi")
def _score_psi(ctx: GateContext, params: dict) -> GateCheck:
    if ctx.baseline_run is None:
        return _skip("score_psi", "no promoted baseline")
    limit = float(params.get("max_psi", ctx.thresholds.max_psi))
    if min(len(ctx.candidate_scores), len(ctx.baseline_scores)) < MIN_N:
        return _skip("score_psi", f"fewer than {MIN_N} scores per side")
    v = psi(ctx.baseline_scores, ctx.candidate_scores)   # reference = BASELINE
    return GateCheck("score_psi", v <= limit, v, limit,
                     f"PSI(baseline scores -> candidate scores) = {v:.4f}")


@CHECKS.register("min_consistency")
def _min_consistency(ctx: GateContext, params: dict) -> GateCheck:
    floor = params.get("floor", ctx.thresholds.min_consistency)
    if floor is None:
        return _skip("min_consistency", "no min_consistency threshold configured")
    v = ctx.candidate_metrics.get("consistency_rate")
    if v is None:
        return _skip("min_consistency", "run has no consistency_rate metric")
    return GateCheck("min_consistency", v >= float(floor), v, float(floor),
                     f"consistency_rate {v:.4f} vs floor {float(floor):.4f}")


@CHECKS.register("latency_regression")
def _latency_regression(ctx: GateContext, params: dict) -> GateCheck:
    if ctx.baseline_run is None:
        return _skip("latency_regression", "no promoted baseline")
    alpha = float(params.get("alpha", ctx.thresholds.alpha))
    max_inc = float(params.get("max_p95_increase_pct", 25.0))
    min_p95 = float(params.get("min_p95_ms", 5.0))
    a, b = ctx.candidate_latencies, ctx.baseline_latencies
    if min(len(a), len(b)) < MIN_N:
        return _skip("latency_regression", f"fewer than {MIN_N} latencies per side")
    p95_c, p95_b = float(np.percentile(a, 95)), float(np.percentile(b, 95))
    if max(p95_c, p95_b) < min_p95:
        # Sub-noise scale: a "+75%" jump from 0.4 to 0.7 ms is cache jitter, not a
        # regression — the relative criterion only means something above min_p95_ms.
        return _skip("latency_regression",
                     f"both p95s under {min_p95:.0f} ms ({p95_b:.2f} -> {p95_c:.2f}); "
                     f"relative change is not meaningful at this scale")
    # A degenerate zero baseline is an UNBOUNDED increase, not "+0.0%" — mapping it
    # to zero would make the check unable to fail from a zero baseline.
    inc_pct = float("inf") if p95_b == 0 else (p95_c - p95_b) / p95_b * 100.0
    p = stats.mann_whitney_p(a, b)
    # DUAL criterion: statistically significant AND practically worse -> fail.
    failed = (p < alpha) and (inc_pct > max_inc)
    return GateCheck("latency_regression", not failed, p, alpha,
                     f"mann_whitney p={p:.4f}; p95 {p95_b:.1f} -> {p95_c:.1f} ms "
                     f"({inc_pct:+.1f}%, limit +{max_inc:.0f}%)")


@CHECKS.register("bootstrap_ci")
def _bootstrap_ci(ctx: GateContext, params: dict) -> GateCheck:
    if ctx.baseline_run is None or not ctx.candidate_correct or not ctx.baseline_correct:
        return _skip("bootstrap_ci", "needs candidate and baseline samples")
    lo, hi = stats.bootstrap_delta_ci(list(ctx.candidate_correct.values()),
                                      list(ctx.baseline_correct.values()))
    return GateCheck("bootstrap_ci", True, None, None,
                     f"accuracy delta 95% CI [{lo:+.4f}, {hi:+.4f}]",
                     informational=True)
