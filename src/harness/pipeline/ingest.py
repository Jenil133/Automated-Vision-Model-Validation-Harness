"""Manifest-driven incremental transcript ingest.
Workers are PURE (parse only); the parent is the only process that touches SQLite.
Per file: sha-skip unchanged completed files, else reparse and atomically replace
that file's transcript + quarantine rows in one transaction."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .. import db
from ..errors import HarnessError
from ..obs.events import emit
from .schema import parse_batch, read_jsonl_lines


@dataclass(frozen=True)
class IngestStats:
    files_processed: int
    files_skipped: int
    rows: int
    quarantined: int
    seconds: float
    workers: int


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _chunks(lines: list[str], chunk: int = 2000) -> Iterator[tuple[int, list[str]]]:
    for i in range(0, len(lines), chunk):
        yield i + 1, lines[i:i + chunk]


def ingest_files(db_path: Path | str, paths: Iterable[Path | str], *,
                 workers: int = 0, force: bool = False) -> IngestStats:
    w = workers or os.cpu_count() or 1
    conn = db.connect(db_path)
    db.init_db(conn)   # idempotent; ingest before init-db must not crash
    t0 = perf_counter()
    processed = skipped = rows_total = quar_total = 0
    pool: ProcessPoolExecutor | None = None   # ONE pool across all files: spawn is costly
    try:
        for p in paths:
            path = Path(p)
            if not path.exists():
                raise HarnessError(f"input file not found: {path}")
            src = str(path)
            sha = _sha256(path)
            row = conn.execute("SELECT * FROM ingest_manifest WHERE source_file = ?",
                               (src,)).fetchone()
            if (row is not None and row["status"] == "completed"
                    and row["file_sha256"] == sha and not force):
                skipped += 1
                continue
            conn.execute(
                "INSERT OR REPLACE INTO ingest_manifest (source_file, file_sha256, "
                "size_bytes, lines_total, lines_ok, lines_quarantined, status, "
                "started_at, finished_at) VALUES (?, ?, ?, 0, 0, 0, 'running', ?, NULL)",
                (src, sha, path.stat().st_size, db.utcnow()))
            conn.commit()
            try:
                lines = read_jsonl_lines(path)
                batches = [(src, start, chunk) for start, chunk in _chunks(lines)]
                if w <= 1:
                    results = [parse_batch(b) for b in batches]   # true serial path
                else:
                    if pool is None:
                        pool = ProcessPoolExecutor(max_workers=w)
                    results = list(pool.map(parse_batch, batches))
                ok_rows = [r for res in results for r in res[0]]
                bad_rows = [r for res in results for r in res[1]]
                # One transaction: atomic replacement of this file's rows + manifest.
                conn.execute("DELETE FROM transcripts WHERE source_file = ?", (src,))
                conn.execute("DELETE FROM transcript_quarantine WHERE source_file = ?",
                             (src,))
                conn.executemany(
                    "INSERT OR REPLACE INTO transcripts VALUES "
                    "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", ok_rows)
                conn.executemany(
                    "INSERT OR REPLACE INTO transcript_quarantine VALUES "
                    "(?, ?, ?, ?, ?, ?)", bad_rows)
                conn.execute(
                    "UPDATE ingest_manifest SET lines_total = ?, lines_ok = ?, "
                    "lines_quarantined = ?, status = 'completed', finished_at = ? "
                    "WHERE source_file = ?",
                    (len(lines), len(ok_rows), len(bad_rows), db.utcnow(), src))
                conn.commit()
            except Exception as exc:
                conn.rollback()
                conn.execute("UPDATE ingest_manifest SET status = 'failed', "
                             "finished_at = ? WHERE source_file = ?", (db.utcnow(), src))
                conn.commit()
                raise HarnessError(f"ingest failed for {src}: {exc}") from exc
            emit(conn, "file_ingested", source_file=src, rows=len(ok_rows),
                 quarantined=len(bad_rows))
            processed += 1
            rows_total += len(ok_rows)
            quar_total += len(bad_rows)
    finally:
        if pool is not None:
            pool.shutdown()
        conn.close()
    return IngestStats(processed, skipped, rows_total, quar_total,
                       perf_counter() - t0, w)
