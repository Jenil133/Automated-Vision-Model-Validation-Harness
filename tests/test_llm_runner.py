"""LLM runner scenarios — fully offline via httpx.MockTransport (sync handlers
work with AsyncClient); a call counter proves when the network was (not) hit."""
import json

import httpx
import pytest

from harness import db
from harness.config import DatasetConfig, HarnessConfig, ModelConfig, SuiteConfig
from harness.runners.llm_runner import run_llm_suite


def _fixture(tmp_path, prompts=None):
    prompts = prompts or [
        {"id": "q1", "prompt": "What is 7 + 5?", "expected": "12", "match": "exact"},
        {"id": "q2", "prompt": "Say something.", "expected": "xyz", "match": "exact"},
    ]
    pfile = tmp_path / "prompts.jsonl"
    pfile.write_text("\n".join(json.dumps(p) for p in prompts) + "\n")
    hcfg = HarnessConfig(db_path=tmp_path / "harness.db",
                         artifacts_dir=tmp_path / "artifacts",
                         suites_dir=tmp_path / "suites")
    suite = SuiteConfig(
        name="llm_smoke", kind="llm",
        model=ModelConfig(adapter="openai_compat", model_id="test-model",
                          base_url="http://mock.local/v1"),
        dataset=DatasetConfig(prompts_jsonl=pfile),
        repeats=3, concurrency=4, cache=True)
    return hcfg, suite


def _canned_transport(text="12"):
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={
            "choices": [{"message": {"content": text}}],
            "usage": {"total_tokens": 7}, "model": "test-model"})

    return httpx.MockTransport(handler), calls


def _metrics(hcfg, run_id):
    conn = db.connect(hcfg.db_path)
    run = db.get_run(conn, run_id)
    m = db.get_metrics(conn, run_id)
    rows = conn.execute("SELECT sample_id, predicted, raw_json FROM results "
                        "WHERE run_id = ? ORDER BY sample_id", (run_id,)).fetchall()
    conn.close()
    return run, m, rows


def test_success_path(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    transport, calls = _canned_transport()
    run_id = run_llm_suite(hcfg, suite, transport=transport)
    run, m, rows = _metrics(hcfg, run_id)
    assert run["status"] == "completed"
    assert m["n_samples"] == 6                       # 2 prompts x 3 repeats
    assert m["accuracy"] == 0.5                      # q1 right, q2 wrong
    assert m["consistency_rate"] == 1.0
    assert m["consistency_entropy"] == 0.0
    assert m["cache_hit_rate"] == 0.0
    assert calls["n"] == 6
    assert [r["sample_id"] for r in rows] == \
        ["q1#r1", "q1#r2", "q1#r3", "q2#r1", "q2#r2", "q2#r3"]


def test_cache_hits_on_rerun(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    transport, calls = _canned_transport()
    run_llm_suite(hcfg, suite, transport=transport)
    assert calls["n"] == 6

    run_id2 = run_llm_suite(hcfg, suite, transport=transport)
    _, m2, _ = _metrics(hcfg, run_id2)
    assert m2["cache_hit_rate"] == 1.0
    assert calls["n"] == 6                           # ZERO new HTTP calls
    # Cached rows are excluded from latency metrics: a fully cached rerun has no
    # model calls to measure, so the metrics fall back to 0.0 rather than
    # reporting sqlite-lookup time as model latency.
    assert m2["mean_latency_ms"] == 0.0
    assert m2["p95_latency_ms"] == 0.0

    run_llm_suite(hcfg, suite, transport=transport, use_cache=False)
    assert calls["n"] == 12                          # --no-cache goes to the wire


def test_suite_cache_false_is_honored_by_default(tmp_path):
    """use_cache=None (the CLI default without --no-cache) must fall back to the
    suite's own `cache:` setting — a cache:false suite never reads or writes."""
    hcfg, suite = _fixture(tmp_path)
    suite = suite.model_copy(update={"cache": False})
    transport, calls = _canned_transport()
    run_llm_suite(hcfg, suite, transport=transport, use_cache=None)
    run_id2 = run_llm_suite(hcfg, suite, transport=transport, use_cache=None)
    assert calls["n"] == 12                          # both runs hit the wire
    _, m2, _ = _metrics(hcfg, run_id2)
    assert m2["cache_hit_rate"] == 0.0
    conn = db.connect(hcfg.db_path)
    n_cached = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
    conn.close()
    assert n_cached == 0


def test_prompt_id_with_repeat_delimiter_rejected(tmp_path):
    import pytest as _pytest

    from harness.datasets import load_prompt_dataset
    from harness.errors import DatasetError

    pfile = tmp_path / "p.jsonl"
    pfile.write_text(json.dumps({"id": "a#r2", "prompt": "x", "expected": "y",
                                 "match": "exact"}) + "\n")
    with _pytest.raises(DatasetError, match="#r"):
        load_prompt_dataset(DatasetConfig(prompts_jsonl=pfile))


def test_all_errors_still_completes(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    transport = httpx.MockTransport(lambda req: httpx.Response(500, text="boom"))
    run_id = run_llm_suite(hcfg, suite, transport=transport)
    run, m, rows = _metrics(hcfg, run_id)
    assert run["status"] == "completed"
    assert m["n_errors"] == 6
    assert all(r["predicted"] == "__error__" for r in rows)


def test_bad_response_shape(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"oops": 1}))
    run_id = run_llm_suite(hcfg, suite, transport=transport)
    run, m, rows = _metrics(hcfg, run_id)
    assert run["status"] == "completed"
    assert m["n_errors"] == 6
    assert all("unexpected LLM response shape" in r["raw_json"] for r in rows)


def test_rate_limited_run_completes(tmp_path):
    hcfg, suite = _fixture(tmp_path)
    suite = suite.model_copy(update={"rate_limit_rps": 50.0})
    transport, calls = _canned_transport()
    run_id = run_llm_suite(hcfg, suite, transport=transport)
    run, m, _ = _metrics(hcfg, run_id)
    assert run["status"] == "completed"
    assert m["n_samples"] == 6
    assert calls["n"] == 6


def test_non_retryable_4xx_skips_retries(tmp_path):
    """A 401 is not retried: exactly one HTTP call per task (vs 3 for a 500),
    and the failure is visible in rows + n_errors."""
    hcfg, suite = _fixture(tmp_path)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, text="bad key")

    run_id = run_llm_suite(hcfg, suite, transport=httpx.MockTransport(handler))
    run, m, rows = _metrics(hcfg, run_id)
    assert run["status"] == "completed"
    assert m["n_errors"] == 6
    assert calls["n"] == 6                           # no retry storm on auth errors
    assert all("LLM HTTP 401" in r["raw_json"] for r in rows)
