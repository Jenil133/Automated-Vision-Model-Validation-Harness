"""Stable facade over the db package: every Phase 1 call site keeps working unchanged,
and Phase 2+ callers get the migration engine through the same import path."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .core import (
    add_baseline_history,
    baseline_history,
    connect,
    create_run,
    find_runs,
    finish_run,
    get_baseline,
    get_correct_map,
    get_latencies,
    get_metrics,
    get_results_for_export,
    get_run,
    get_scores,
    insert_event,
    insert_gate_decision,
    insert_results,
    latest_gate_decision,
    latest_run,
    list_events,
    list_runs,
    runs_for_trend,
    set_baseline,
    upsert_metric,
    utcnow,
    worst_samples,
)
from .migrations import MIGRATIONS, migrate, status


def init_db(target: sqlite3.Connection | Path | str) -> list[int]:
    """Phase 1 name preserved; now = migrate. Accepts the open connection Phase 1
    call sites pass, or a db path for convenience."""
    if isinstance(target, sqlite3.Connection):
        return migrate(target)
    conn = connect(target)
    try:
        return migrate(conn)
    finally:
        conn.close()
