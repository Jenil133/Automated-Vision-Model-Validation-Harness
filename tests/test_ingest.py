import json

from harness import db
from harness.pipeline.ingest import ingest_files
from harness.pipeline.synthetic import generate_logs


def _setup(tmp_path):
    logs = tmp_path / "logs"
    generate_logs(logs, files=2, lines=300, malformed_rate=0.02, seed=7)
    return tmp_path / "harness.db", sorted(logs.glob("*.jsonl"))


def _counts(db_path):
    conn = db.connect(db_path)
    rows = conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
    quar = conn.execute("SELECT COUNT(*) FROM transcript_quarantine").fetchone()[0]
    reasons = {r[0] for r in conn.execute(
        "SELECT DISTINCT reason FROM transcript_quarantine")}
    manifest = {r["source_file"]: r["status"] for r in
                conn.execute("SELECT * FROM ingest_manifest")}
    conn.close()
    return rows, quar, reasons, manifest


def test_serial_equals_parallel(tmp_path):
    db_path, paths = _setup(tmp_path)
    s = ingest_files(db_path, paths, workers=1)
    serial = _counts(db_path)

    db_path2 = tmp_path / "harness2.db"
    p = ingest_files(db_path2, paths, workers=4)
    parallel = _counts(db_path2)

    assert (s.rows, s.quarantined) == (p.rows, p.quarantined)
    assert serial[0] == parallel[0] and serial[1] == parallel[1]
    assert s.quarantined > 0


def test_quarantine_covers_all_three_reasons(tmp_path):
    db_path, paths = _setup(tmp_path)
    ingest_files(db_path, paths, workers=1)
    _, _, reasons, _ = _counts(db_path)
    assert {"invalid_json", "missing_field:model", "bad_type:latency_ms"} <= reasons


def test_reingest_skips_unchanged(tmp_path):
    db_path, paths = _setup(tmp_path)
    first = ingest_files(db_path, paths, workers=1)
    before = _counts(db_path)

    again = ingest_files(db_path, paths, workers=1)
    assert again.files_skipped == 2 and again.files_processed == 0
    assert _counts(db_path)[:2] == before[:2]        # counts unchanged

    forced = ingest_files(db_path, paths, workers=1, force=True)
    assert forced.files_processed == 2
    assert (forced.rows, forced.quarantined) == (first.rows, first.quarantined)
    assert _counts(db_path)[:2] == before[:2]        # atomic reprocess, identical counts


def test_unicode_line_separators_do_not_split_records(tmp_path):
    """U+2028/U+2029 are legal raw inside JSON strings; record boundaries are
    '\\n' only. str.splitlines() would shred the first record into quarantine
    fragments and shift every later line_no."""
    logs = tmp_path / "logs"
    logs.mkdir()
    f = logs / "t.jsonl"
    rec1 = {"ts": "2026-01-01T00:00:00+00:00", "session_id": "s", "role": "user",
            "model": "model-a", "content": "line one still line one",
            "latency_ms": 10.0, "usage": {"total_tokens": 5}}
    rec2 = {"ts": "2026-01-01T00:00:03+00:00", "session_id": "s", "role": "assistant",
            "model": "model-b", "content": "second", "latency_ms": 12.0,
            "usage": {"total_tokens": 7}}
    f.write_text(json.dumps(rec1, ensure_ascii=False) + "\n" +
                 json.dumps(rec2, ensure_ascii=False) + "\n", encoding="utf-8")

    db_path = tmp_path / "harness.db"
    stats = ingest_files(db_path, [f], workers=1)
    assert (stats.rows, stats.quarantined) == (2, 0)
    conn = db.connect(db_path)
    line_nos = [r[0] for r in conn.execute(
        "SELECT line_no FROM transcripts ORDER BY line_no")]
    conn.close()
    assert line_nos == [1, 2]


def test_changed_file_reprocessed_and_quarantine_shrinks(tmp_path):
    db_path, paths = _setup(tmp_path)
    ingest_files(db_path, paths, workers=1)
    rows_before, quar_before, _, _ = _counts(db_path)

    # Fix ONE quarantined line in ONE file to be valid.
    conn = db.connect(db_path)
    bad = conn.execute("SELECT source_file, line_no FROM transcript_quarantine "
                       "ORDER BY source_file, line_no LIMIT 1").fetchone()
    conn.close()
    target, line_no = bad["source_file"], bad["line_no"]
    from pathlib import Path
    lines = Path(target).read_text().splitlines()
    lines[line_no - 1] = json.dumps({
        "ts": "2026-01-01T00:00:00+00:00", "session_id": "sess-0001",
        "role": "user", "model": "model-a", "content": "fixed line",
        "latency_ms": 88.0, "usage": {"total_tokens": 42}})
    Path(target).write_text("\n".join(lines) + "\n")

    stats = ingest_files(db_path, paths, workers=1)
    assert stats.files_processed == 1 and stats.files_skipped == 1   # only the changed file
    rows_after, quar_after, _, manifest = _counts(db_path)
    assert quar_after == quar_before - 1
    assert rows_after == rows_before + 1
    assert set(manifest.values()) == {"completed"}
