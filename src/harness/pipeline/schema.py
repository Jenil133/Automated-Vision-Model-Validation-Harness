"""Transcript line parsing — pure, picklable, import-side-effect free.
ProcessPoolExecutor pickles `parse_batch` and (on macOS/Windows `spawn`)
re-imports this module in every worker, so it must not import db or anything
with import-time side effects; _utcnow is deliberately duplicated here."""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

REQUIRED = ("ts", "role", "model", "content")


def read_jsonl_lines(path: Path) -> list[str]:
    """Split on '\\n' ONLY — str.splitlines() also splits on U+2028/U+2029/NEL,
    which are legal raw inside JSON strings (real JSONL writers emit them via
    ensure_ascii=False); splitting there destroys valid records and shifts every
    subsequent line_no. Trailing '\\r' is stripped later by line.strip()."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()                    # file ends with a newline, not an empty record
    return lines


def _utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _line_id(source_file: str, line_no: int) -> str:
    return hashlib.sha1(f"{source_file}:{line_no}".encode()).hexdigest()


def parse_line(line: str, source_file: str, line_no: int) -> tuple[str, object]:
    """-> ("ok", row_tuple) | ("bad", reason). Row tuple matches transcripts columns."""
    try:
        obj = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return ("bad", "invalid_json")
    if not isinstance(obj, dict):
        return ("bad", "invalid_json")
    for field in REQUIRED:
        if field not in obj:
            return ("bad", f"missing_field:{field}")
    latency = obj.get("latency_ms")
    if latency is not None:
        try:
            latency = float(latency)
        except (TypeError, ValueError):
            return ("bad", "bad_type:latency_ms")
    usage = obj.get("usage")
    tokens = None
    if usage is not None:
        if not isinstance(usage, dict):
            return ("bad", "bad_type:total_tokens")
        tokens = usage.get("total_tokens")
        if tokens is not None:
            try:
                tokens = int(tokens)
            except (TypeError, ValueError):
                return ("bad", "bad_type:total_tokens")
    content = obj.get("content")
    row = (_line_id(source_file, line_no), source_file, line_no,
           obj.get("ts"), obj.get("session_id"), obj.get("role"), obj.get("model"),
           latency, tokens, len(content) if isinstance(content, str) else None,
           _utcnow(), line)
    return ("ok", row)


def parse_batch(args: tuple[str, int, list[str]]) -> tuple[list, list]:
    """MODULE-LEVEL worker: args = (source_file, start_line_no, lines).
    Returns (ok_rows, bad_rows); bad rows carry the quarantine tuple. Empty lines
    are skipped silently."""
    source_file, start_line_no, lines = args
    ok_rows, bad_rows = [], []
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line:
            continue
        line_no = start_line_no + i
        status, payload = parse_line(line, source_file, line_no)
        if status == "ok":
            ok_rows.append(payload)
        else:
            bad_rows.append((_line_id(source_file, line_no), source_file, line_no,
                             payload, line, _utcnow()))
    return ok_rows, bad_rows
