"""Targeted tests for the branches the main suites never reach: bench and
aggregate internals, adapter guard paths, drift edges, loader validation,
parse_line defect taxonomy, log formatting, and config kind validation."""
from __future__ import annotations

import json
import logging

import pytest

from harness import db
from harness.config import (
    DatasetConfig,
    ModelConfig,
    SuiteConfig,
    interpolate_env,
    load_harness_config,
)
from harness.datasets import load_image_dataset, load_prompt_dataset
from harness.errors import ConfigError, DatasetError, HarnessError, ModelError
from harness.metrics.drift import chi2_pvalue, drift_between_runs, transcript_latency_drift
from harness.models.onnx_vision import OnnxVisionModel
from harness.obs.logging_setup import _JsonFormatter, setup
from harness.pipeline.aggregate import quarantine_summary, transcript_stats
from harness.pipeline.bench import benchmark
from harness.pipeline.ingest import ingest_files
from harness.pipeline.schema import parse_line
from harness.pipeline.synthetic import generate_logs
from tests.test_gate_engine import make_run

# --- pipeline.bench ---


def test_benchmark_counts_and_medians(tmp_path):
    logs = tmp_path / "logs"
    generate_logs(logs, files=2, lines=200, malformed_rate=0.05, seed=11)
    paths = sorted(logs.glob("*.jsonl"))

    result = benchmark(paths, workers=2, repetitions=2, warmup=1)

    assert result["lines_parsed"] == 400
    assert result["malformed"] > 0
    assert result["workers"] == 2
    assert len(result["serial_samples"]) == 2
    assert len(result["parallel_samples"]) == 2
    assert result["serial_s"] > 0 and result["parallel_s"] > 0
    # Counts must match what a real ingest of the same corpus produces.
    stats = ingest_files(tmp_path / "h.db", paths, workers=1)
    assert stats.quarantined == result["malformed"]


def test_benchmark_missing_file_raises(tmp_path):
    with pytest.raises(HarnessError, match="not found"):
        benchmark([tmp_path / "nope.jsonl"])


# --- pipeline.aggregate ---


@pytest.fixture()
def ingested(tmp_path):
    logs = tmp_path / "logs"
    generate_logs(logs, files=1, lines=300, malformed_rate=0.03, seed=5)
    db_path = tmp_path / "h.db"
    ingest_files(db_path, sorted(logs.glob("*.jsonl")), workers=1)
    conn = db.connect(db_path)
    yield conn
    conn.close()


def test_transcript_stats_per_model(ingested):
    rows = transcript_stats(ingested)
    assert {r["model_id"] for r in rows} == {"model-a", "model-b"}
    for r in rows:
        assert r["n"] > 0
        assert 0 < r["p50_latency_ms"] <= r["p95_latency_ms"]
        assert r["total_tokens_sum"] > 0


def test_transcript_stats_since_filter(ingested):
    none_left = transcript_stats(ingested, since="2027-01-01T00:00:00+00:00")
    assert none_left == []
    all_rows = transcript_stats(ingested, since="2020-01-01T00:00:00+00:00")
    assert len(all_rows) == 2


def test_quarantine_summary_reasons(ingested):
    summary = quarantine_summary(ingested)
    assert summary, "3% malformed corpus must quarantine something"
    reasons = {s["reason"] for s in summary}
    assert reasons <= {"invalid_json", "missing_field:model", "bad_type:latency_ms"}
    assert all(s["count"] > 0 for s in summary)


# --- ONNX adapter guard paths ---


def test_onnx_missing_model_path_raises(tmp_path):
    mc = ModelConfig(adapter="onnx", model_id="m", onnx_path=tmp_path / "no.onnx",
                     labels_path=tmp_path / "labels.txt")
    with pytest.raises(ModelError, match="onnx_path"):
        OnnxVisionModel(mc)


def test_onnx_missing_labels_raises(tmp_path):
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"not a real model")
    mc = ModelConfig(adapter="onnx", model_id="m", onnx_path=model_file,
                     labels_path=tmp_path / "no_labels.txt")
    with pytest.raises(ModelError, match="labels_path"):
        OnnxVisionModel(mc)


# --- drift edges ---


def test_chi2_single_category_returns_one():
    assert chi2_pvalue(["a"] * 30, ["a"] * 30) == 1.0


def test_drift_between_runs_skips_small_families(tmp_path):
    conn = db.connect(tmp_path / "h.db")
    db.migrate(conn)
    a = make_run(conn, "s", [1] * 5)               # 5 samples < MIN_N everywhere
    b = make_run(conn, "s", [1] * 5)
    assert drift_between_runs(conn, a, b) == {}
    conn.close()


def test_transcript_latency_drift_under_min_n(tmp_path):
    conn = db.connect(tmp_path / "h.db")
    db.migrate(conn)
    assert transcript_latency_drift(conn, "2026-01-15T00:00:00+00:00") == {}
    conn.close()


# --- dataset loaders ---


def test_image_dataset_missing_csv(tmp_path):
    ds = DatasetConfig(images_dir=tmp_path, labels_csv=tmp_path / "no.csv")
    with pytest.raises(DatasetError, match="not found"):
        load_image_dataset(ds)


def test_image_dataset_wrong_header(tmp_path):
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("a,b\n1,2\n")
    ds = DatasetConfig(images_dir=tmp_path, labels_csv=csv_path)
    with pytest.raises(DatasetError, match="columns"):
        load_image_dataset(ds)

def test_image_dataset_missing_image(tmp_path):
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("sample_id,filename,label\ns0,ghost.png,red\n")
    ds = DatasetConfig(images_dir=tmp_path, labels_csv=csv_path)
    with pytest.raises(DatasetError, match="image not found"):
        load_image_dataset(ds)


def test_prompt_dataset_validation_paths(tmp_path):
    p = tmp_path / "p.jsonl"

    def expect(content: str, pattern: str) -> None:
        p.write_text(content)
        with pytest.raises(DatasetError, match=pattern):
            load_prompt_dataset(DatasetConfig(prompts_jsonl=p))

    expect("not json\n", "invalid JSON")
    expect('["a", "list"]\n', "JSON object")
    expect('{"id": "q1", "prompt": "p", "expected": "e"}\n', "match")
    expect('{"id": "q1", "prompt": "p", "expected": "e", "match": "fuzzy"}\n',
           "unknown match mode")
    expect('{"id": "q1", "prompt": "p", "expected": "(", "match": "regex"}\n',
           "invalid regex")
    expect('{"id": "q1", "prompt": "p", "expected": "abc", "match": "numeric"}\n',
           "parse")
    line = '{"id": "q1", "prompt": "p", "expected": "e", "match": "exact"}\n'
    expect(line + line, "duplicate id")
    expect("", "No prompts")
    # Blank lines are skipped, valid lines load.
    p.write_text("\n" + line + "\n")
    assert len(load_prompt_dataset(DatasetConfig(prompts_jsonl=p))) == 1


# --- pipeline.schema parse_line taxonomy ---


@pytest.mark.parametrize("line,reason", [
    ("[1, 2, 3]", "invalid_json"),
    ('{"ts": "t", "role": "user", "content": "c"}', "missing_field:model"),
    ('{"ts": "t", "role": "user", "model": "m", "content": "c", '
     '"latency_ms": "soon"}', "bad_type:latency_ms"),
    ('{"ts": "t", "role": "user", "model": "m", "content": "c", '
     '"usage": "lots"}', "bad_type:total_tokens"),
    ('{"ts": "t", "role": "user", "model": "m", "content": "c", '
     '"usage": {"total_tokens": "many"}}', "bad_type:total_tokens"),
])
def test_parse_line_reasons(line, reason):
    status, payload = parse_line(line, "f.jsonl", 1)
    assert (status, payload) == ("bad", reason)


def test_parse_line_ok_row_shape():
    line = json.dumps({"ts": "2026-01-01T00:00:00+00:00", "session_id": "s",
                       "role": "user", "model": "model-a", "content": "hello",
                       "latency_ms": 12.5, "usage": {"total_tokens": 42}})
    status, row = parse_line(line, "f.jsonl", 7)
    assert status == "ok"
    assert row[1:3] == ("f.jsonl", 7)
    assert row[7] == 12.5 and row[8] == 42 and row[9] == len("hello")


# --- obs.logging_setup ---


def test_json_formatter_emits_valid_json():
    record = logging.LogRecord("harness", logging.INFO, "x.py", 1,
                               "gate %s", ("passed",), None)
    parsed = json.loads(_JsonFormatter().format(record))
    assert parsed["level"] == "INFO"
    assert parsed["message"] == "gate passed"


def test_setup_levels():
    setup(verbose=True, json_logs=True)
    assert logging.getLogger().level == logging.DEBUG
    setup(verbose=False, json_logs=False)
    assert logging.getLogger().level == logging.INFO


# --- config kind validation ---


def _mc(**kw) -> dict:
    return {"adapter": kw.pop("adapter", "dummy_color"), "model_id": "m", **kw}


@pytest.mark.parametrize("kwargs,pattern", [
    (dict(kind="vision", model=_mc(), dataset={}), "images_dir"),
    (dict(kind="vision", model=_mc(adapter="nope"),
          dataset={"images_dir": "x", "labels_csv": "y"}), "unknown vision adapter"),
    (dict(kind="llm", model=_mc(adapter="openai_compat"), dataset={}), "prompts_jsonl"),
    (dict(kind="llm", model=_mc(),
          dataset={"prompts_jsonl": "p.jsonl"}), "openai_compat"),
])
def test_suite_kind_validation(kwargs, pattern):
    with pytest.raises(ValueError, match=pattern):
        SuiteConfig(name="s", **kwargs)


def test_interpolation_inside_harness_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_DB_DIR", str(tmp_path))
    cfg_file = tmp_path / "default.yaml"
    cfg_file.write_text("db_path: ${HARNESS_DB_DIR}/h.db\n")
    cfg = load_harness_config(cfg_file)
    assert str(cfg.db_path) == f"{tmp_path}/h.db"
    assert interpolate_env("plain") == "plain"


def test_harness_config_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_harness_config(__import__("pathlib").Path("no/such/config.yaml"))


# --- baseline_io / ingest small edges ---


def test_rollback_with_only_one_promotion(tmp_path):
    from harness.gate.baseline_io import rollback_baseline
    conn = db.connect(tmp_path / "h.db")
    db.migrate(conn)
    run_id = make_run(conn, "s", [1] * 3)
    db.set_baseline(conn, suite="s", model_id="dummy_color_v1", run_id=run_id)
    db.add_baseline_history(conn, suite="s", model_id="dummy_color_v1",
                            run_id=run_id, action="promote")
    with pytest.raises(HarnessError, match="no previous baseline"):
        rollback_baseline(conn, "s", "dummy_color_v1")
    conn.close()


def test_baseline_verify_unreadable_file(tmp_path):
    from harness.gate.baseline_io import verify_file
    bad = tmp_path / "b.json"
    bad.write_text("{ not json")
    with pytest.raises(HarnessError, match="cannot read"):
        verify_file(bad)


def test_ingest_missing_file_raises(tmp_path):
    with pytest.raises(HarnessError, match="not found"):
        ingest_files(tmp_path / "h.db", [tmp_path / "ghost.jsonl"], workers=1)
