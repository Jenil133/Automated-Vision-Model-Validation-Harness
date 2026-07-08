"""Serial-vs-parallel parse benchmark. Parse-only (no DB) so numbers measure the
parallelized work, not disk or SQLite. WHY warmup+median: the first pass pays
page-cache/import costs; medians resist noise."""
from __future__ import annotations

import os
import statistics
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from ..errors import HarnessError
from .schema import parse_batch, read_jsonl_lines


def _load_batches(paths: Iterable[Path | str],
                  chunk: int = 2000) -> tuple[list[tuple[str, int, list[str]]], int]:
    batches, total_lines = [], 0
    for p in paths:
        path = Path(p)
        if not path.exists():
            raise HarnessError(f"input file not found: {path}")
        lines = read_jsonl_lines(path)
        total_lines += len(lines)
        for i in range(0, len(lines), chunk):
            batches.append((str(path), i + 1, lines[i:i + chunk]))
    return batches, total_lines


def benchmark(paths: Iterable[Path | str], *, workers: int = 0,
              repetitions: int = 3, warmup: int = 1) -> dict:
    w = workers or os.cpu_count() or 1
    batches, total_lines = _load_batches(paths)

    def serial_pass() -> list:
        return [parse_batch(b) for b in batches]

    # ONE executor for every parallel pass: pool spawn + per-worker module import are
    # one-time costs the warmup absorbs; timing them per-pass would measure process
    # startup, not parsing (the same reason the serial side gets a page-cache warmup).
    with ProcessPoolExecutor(max_workers=w) as ex:
        def parallel_pass() -> list:
            return list(ex.map(parse_batch, batches))

        results = serial_pass()          # counts + page-cache warmup (always run once)
        malformed = sum(len(res[1]) for res in results)
        for _ in range(warmup):
            parallel_pass()              # unrecorded: spawns workers, imports modules
            # --warmup 0 is honored: pool spawn then lands in the first recorded
            # parallel sample, which is exactly what a cold measurement asks for.

        serial_samples, parallel_samples = [], []
        for _ in range(repetitions):
            t0 = perf_counter()
            serial_pass()
            serial_samples.append(perf_counter() - t0)
        for _ in range(repetitions):
            t0 = perf_counter()
            parallel_pass()
            parallel_samples.append(perf_counter() - t0)

    serial_med = statistics.median(serial_samples)
    parallel_med = statistics.median(parallel_samples)
    speedup = (1.0 - parallel_med / serial_med) * 100.0 if serial_med > 0 else 0.0
    return {"serial_s": serial_med, "parallel_s": parallel_med, "workers": w,
            "speedup_pct": speedup, "lines_parsed": total_lines, "malformed": malformed,
            "serial_samples": serial_samples, "parallel_samples": parallel_samples}
