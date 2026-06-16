"""Deterministic synthetic transcript-log generator (offline fodder for the ETL).
~1% of lines are intentionally malformed, rotating among three defect types so
quarantine reason codes vary."""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

_MODELS = ("model-a", "model-b")
_WORDS = ("the", "model", "replied", "with", "a", "short", "answer", "about", "the",
          "query", "context", "tokens", "stream", "latency", "cache", "result",
          "summary", "detail", "input", "output")

_BASE_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)
_DRIFT_TS = datetime(2026, 2, 1, tzinfo=timezone.utc)


def _malformed(kind: int, ts: str) -> str:
    if kind == 0:      # truncated JSON
        return '{"ts": "' + ts + '", "role": "user", TRUNC'
    if kind == 1:      # valid JSON, missing required 'model'
        return json.dumps({"ts": ts, "session_id": "sess-0000", "role": "user",
                           "content": "orphan line"})
    # latency_ms present but not coercible to float
    return json.dumps({"ts": ts, "session_id": "sess-0000", "role": "assistant",
                       "model": "model-a", "content": "slow line",
                       "latency_ms": "not-a-number"})


def _write_file(path: Path, rng: random.Random, lines: int, malformed_rate: float,
                start_ts: datetime, mu: float, malformed_kind_offset: int) -> int:
    malformed = 0
    with path.open("w", encoding="utf-8") as fh:
        for i in range(lines):
            ts = (start_ts + timedelta(seconds=3 * i)).isoformat()
            if rng.random() < malformed_rate:
                fh.write(_malformed((malformed_kind_offset + malformed) % 3, ts) + "\n")
                malformed += 1
                continue
            line = {
                "ts": ts,
                "session_id": f"sess-{rng.randint(0, 999):04d}",
                "role": "user" if i % 2 == 0 else "assistant",
                "model": rng.choice(_MODELS),
                "content": " ".join(rng.choices(_WORDS, k=rng.randint(4, 14))),
                "latency_ms": round(rng.lognormvariate(mu, 0.6), 2),
                "usage": {"total_tokens": rng.randint(20, 800)},
            }
            fh.write(json.dumps(line) + "\n")
    return malformed


def generate_logs(out_dir: Path, *, files: int = 3, lines: int = 20000,
                  malformed_rate: float = 0.01, seed: int = 42,
                  drift_file: bool = False) -> tuple[int, int]:
    """Write transcripts_1..N.jsonl (+ transcripts_drifted.jsonl when asked).
    The drifted file shifts latency lognormal(4.5 -> 4.9) and starts 2026-02-01 —
    fodder for the temporal-drift demo. Returns (total_lines, malformed_count)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    total = malformed = 0
    for f in range(1, files + 1):
        start = _BASE_TS + timedelta(seconds=3 * lines * (f - 1))
        malformed += _write_file(out_dir / f"transcripts_{f}.jsonl", rng, lines,
                                 malformed_rate, start, 4.5, f)
        total += lines
    if drift_file:
        malformed += _write_file(out_dir / "transcripts_drifted.jsonl", rng, lines,
                                 malformed_rate, _DRIFT_TS, 4.9, 0)
        total += lines
    return total, malformed
