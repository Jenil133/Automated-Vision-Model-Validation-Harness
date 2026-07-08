"""Drift analytics: PSI + KS on continuous columns, chi-square on label mixes,
and a temporal split over transcript latencies. Families with fewer than MIN_N
usable values on either side are SKIPPED, never reported as a misleading number."""
from __future__ import annotations

import sqlite3

import numpy as np
from scipy import stats as sps

MIN_N = 20      # importable — the Phase 3 gate reuses it
PSI_BINS = 10


def psi(reference: list[float] | np.ndarray, current: list[float] | np.ndarray,
        bins: int = PSI_BINS, eps: float = 1e-6) -> float:
    """Population Stability Index. Quantile bins FROM THE REFERENCE; edges
    np.unique-collapsed; <3 distinct edges -> 0.0 (near-constant reference: not
    enough variation to bin). Proportions clipped to eps to avoid log blowups.
    Rule of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 major shift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if edges.size < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_prop = np.histogram(ref, edges)[0] / ref.size
    cur_prop = np.histogram(cur, edges)[0] / cur.size
    r = np.clip(ref_prop, eps, None)
    c = np.clip(cur_prop, eps, None)
    return float(np.sum((r - c) * np.log(r / c)))


def ks_pvalue(reference: list[float] | np.ndarray,
              current: list[float] | np.ndarray) -> float:
    return float(sps.ks_2samp(reference, current).pvalue)


def chi2_pvalue(ref_labels: list[str], cur_labels: list[str]) -> float:
    """Chi-square over the UNION of categories (each column total >= 1, so expected
    frequencies are positive); <2 categories -> 1.0 (no mix to shift)."""
    cats = sorted(set(ref_labels) | set(cur_labels))
    if len(cats) < 2:
        return 1.0
    table = np.array([[ref_labels.count(c) for c in cats],
                      [cur_labels.count(c) for c in cats]])
    return float(sps.chi2_contingency(table).pvalue)


def _column(conn: sqlite3.Connection, run_id: str, col: str) -> list[float]:
    return [r[0] for r in conn.execute(
        f"SELECT {col} FROM results WHERE run_id = ? AND {col} IS NOT NULL", (run_id,))]


def _labels(conn: sqlite3.Connection, run_id: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT predicted FROM results WHERE run_id = ? AND predicted IS NOT NULL "
        "AND predicted != '__error__'", (run_id,))]


def drift_between_runs(conn: sqlite3.Connection, reference_run: str,
                       current_run: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for col, suffix in (("score", "score"), ("latency_ms", "latency")):
        ref = _column(conn, reference_run, col)
        cur = _column(conn, current_run, col)
        if len(ref) >= MIN_N and len(cur) >= MIN_N:
            out[f"drift_psi_{suffix}"] = psi(ref, cur)
            out[f"drift_ks_pvalue_{suffix}"] = ks_pvalue(ref, cur)
    ref_labels = _labels(conn, reference_run)
    cur_labels = _labels(conn, current_run)
    if len(ref_labels) >= MIN_N and len(cur_labels) >= MIN_N:
        out["drift_chi2_pvalue_labels"] = chi2_pvalue(ref_labels, cur_labels)
    return out


def transcript_latency_drift(conn: sqlite3.Connection, split_ts: str) -> dict[str, float]:
    before = [r[0] for r in conn.execute(
        "SELECT latency_ms FROM transcripts WHERE latency_ms IS NOT NULL "
        "AND ts IS NOT NULL AND ts < ?", (split_ts,))]
    after = [r[0] for r in conn.execute(
        "SELECT latency_ms FROM transcripts WHERE latency_ms IS NOT NULL "
        "AND ts IS NOT NULL AND ts >= ?", (split_ts,))]
    if len(before) < MIN_N or len(after) < MIN_N:
        return {}
    return {"drift_psi_latency": psi(before, after),
            "drift_ks_pvalue_latency": ks_pvalue(before, after)}
