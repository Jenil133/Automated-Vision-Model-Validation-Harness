"""Stable facade over the db package: every Phase 1 call site keeps working unchanged,
and Phase 2+ callers get the migration engine through the same import path."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from .core import (connect, create_run, find_runs, finish_run, get_metrics, get_run,
                   insert_results, latest_run, list_runs, upsert_metric, utcnow)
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
