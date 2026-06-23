"""Structured observability: emit() writes a run_events row AND logs it.
emit failures propagate — observability must not silently rot. Never log secrets."""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .. import db

log = logging.getLogger("harness")


def emit(conn: sqlite3.Connection, event: str, *, run_id: str | None = None,
         level: str = "info", **payload: Any) -> None:
    db.insert_event(conn, run_id=run_id, level=level, event=event,
                    payload_json=json.dumps(payload, default=str))
    log.log(getattr(logging, level.upper(), logging.INFO), "%s %s", event, payload)


@contextmanager
def span(conn: sqlite3.Connection, name: str, *,
         run_id: str | None = None) -> Iterator[None]:
    t0 = time.perf_counter()
    try:
        yield
    finally:
        emit(conn, "span", run_id=run_id, level="debug",
             name=name, seconds=round(time.perf_counter() - t0, 4))
