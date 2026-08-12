"""Failure-injection tests: hostile conditions the happy-path suites never hit —
corrupt inputs, transport faults, crashes mid-pipeline, and dead DB handles."""
from __future__ import annotations

import json

import httpx
import pytest

from harness import db
from harness.config import DatasetConfig, HarnessConfig, ModelConfig, SuiteConfig
from harness.errors import HarnessError
from harness.models.llm.cache import ResponseCache, cache_key
from harness.pipeline import ingest as ingest_mod
from harness.pipeline.synthetic import generate_logs
from harness.runners.llm_runner import run_llm_suite
from harness.runners.vision_runner import run_vision_suite
from tests.test_llm_runner import _fixture


def test_corrupt_image_becomes_error_row_not_crash(project):
    from harness.config import load_harness_config, load_suite
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    images = sorted((project / "data" / "samples" / "images").glob("*.png"))
    images[0].write_bytes(b"this is not a png")

    run_id = run_vision_suite(cfg, suite)

    conn = db.connect(cfg.db_path)
    run = db.get_run(conn, run_id)
    m = db.get_metrics(conn, run_id)
    bad = conn.execute("SELECT predicted, correct FROM results WHERE run_id = ? "
                       "AND sample_id = 's0000'", (run_id,)).fetchone()
    conn.close()
    assert run["status"] == "completed"        # one bad file must not void the run
    assert m["n_errors"] == 1
    assert m["n_samples"] == 12
    assert m["accuracy"] == 1.0                # errored sample excluded from denominator
    assert bad["predicted"] == "__error__" and bad["correct"] is None


def test_corrupt_image_repeat_pass_degrades_gracefully(project):
    import yaml

    from harness.config import load_harness_config, load_suite
    suite_path = project / "configs" / "suites" / "vision_smoke.yaml"
    data = yaml.safe_load(suite_path.read_text())
    data["repeats"] = 2
    suite_path.write_text(yaml.safe_dump(data))
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    images = sorted((project / "data" / "samples" / "images").glob("*.png"))
    images[0].write_bytes(b"garbage")

    run_id = run_vision_suite(cfg, suite)
    conn = db.connect(cfg.db_path)
    m = db.get_metrics(conn, run_id)
    conn.close()
    # The always-failing sample contributes no votes; the 11 good samples are
    # perfectly consistent — the failure must not fake extra (dis)agreement.
    assert m["consistency_rate"] == 1.0
    assert m["consistency_entropy"] == 0.0


def _timeout_transport() -> tuple[httpx.MockTransport, dict]:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ConnectTimeout("simulated timeout")

    return httpx.MockTransport(handler), calls


def test_llm_timeouts_are_retried_then_recorded_per_row(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    suite = suite.model_copy(update={"repeats": 1})
    transport, calls = _timeout_transport()

    run_id = run_llm_suite(hcfg, suite, transport=transport)

    conn = db.connect(hcfg.db_path)
    run = db.get_run(conn, run_id)
    m = db.get_metrics(conn, run_id)
    rows = conn.execute("SELECT predicted, raw_json FROM results WHERE run_id = ?",
                        (run_id,)).fetchall()
    conn.close()
    assert run["status"] == "completed"        # network death != harness death
    assert m["n_errors"] == 2.0 and m["accuracy"] == 0.0
    assert calls["n"] == 6                     # 2 prompts x MAX_ATTEMPTS(3) retries
    for r in rows:
        assert r["predicted"] == "__error__"
        assert "request error" in json.loads(r["raw_json"])["error"]


def test_llm_non_json_body_is_error_row(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    suite = suite.model_copy(update={"repeats": 1})
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, text="<html>gateway smiled wrong</html>"))

    run_id = run_llm_suite(hcfg, suite, transport=transport)
    conn = db.connect(hcfg.db_path)
    m = db.get_metrics(conn, run_id)
    conn.close()
    assert m["n_errors"] == 2.0                # unexpected shape -> per-row error


def test_ingest_crash_marks_manifest_failed_then_recovers(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    generate_logs(logs, files=1, lines=100, malformed_rate=0.0, seed=3)
    db_path = tmp_path / "harness.db"
    path = logs / "transcripts_1.jsonl"

    real = ingest_mod.parse_batch

    def exploding(args):
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr(ingest_mod, "parse_batch", exploding)
    with pytest.raises(HarnessError, match="ingest failed"):
        ingest_mod.ingest_files(db_path, [path], workers=1)

    conn = db.connect(db_path)
    row = conn.execute("SELECT status, finished_at FROM ingest_manifest "
                       "WHERE source_file = ?", (str(path),)).fetchone()
    n_rows = conn.execute("SELECT COUNT(*) FROM transcripts").fetchone()[0]
    conn.close()
    assert row["status"] == "failed" and row["finished_at"] is not None
    assert n_rows == 0                         # no partial rows leaked

    monkeypatch.setattr(ingest_mod, "parse_batch", real)
    stats = ingest_mod.ingest_files(db_path, [path], workers=1)
    # A failed file is never sha-skipped: the next ingest reprocesses it fully.
    assert stats.files_processed == 1 and stats.files_skipped == 0
    assert stats.rows == 100 and stats.quarantined == 0


def test_cache_on_dead_connection_raises_harness_error(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    db.migrate(conn)
    cache = ResponseCache(conn)
    key = cache_key(model_id="m", base_url="http://x/v1", temperature=0.0,
                    max_tokens=64, prompt="p", repeat=1)
    conn.close()
    with pytest.raises(HarnessError, match="cache read failed"):
        cache.get(key)
    with pytest.raises(HarnessError, match="cache write failed"):
        cache.put(key, "m", {"text": "t", "total_tokens": 1, "raw": {}})


def test_prompts_file_missing_fails_before_any_api_call(tmp_path):
    hcfg = HarnessConfig(db_path=tmp_path / "h.db", artifacts_dir=tmp_path / "a",
                         suites_dir=tmp_path / "s")
    suite = SuiteConfig(
        name="llm_smoke", kind="llm",
        model=ModelConfig(adapter="openai_compat", model_id="m", base_url="http://x/v1"),
        dataset=DatasetConfig(prompts_jsonl=tmp_path / "missing.jsonl"))
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={})

    from harness.errors import DatasetError
    with pytest.raises(DatasetError, match="not found"):
        run_llm_suite(hcfg, suite, transport=httpx.MockTransport(handler))
    assert calls["n"] == 0


def test_export_with_dangling_baseline_run_errors_cleanly(tmp_path):
    """Foreign keys normally prevent this; simulate external DB corruption (FKs
    off) and assert export fails with a message instead of a TypeError."""
    from harness.gate.baseline_io import export_baseline
    conn = db.connect(tmp_path / "h.db")
    db.migrate(conn)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("INSERT INTO baselines (suite, model_id, run_id, promoted_at) "
                 "VALUES ('vision_smoke', 'm', 'ghost', '2026-01-01')")
    conn.commit()
    with pytest.raises(HarnessError, match="no longer exists"):
        export_baseline(conn, "vision_smoke", "m", tmp_path / "b.json")
    conn.close()
