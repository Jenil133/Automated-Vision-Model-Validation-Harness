"""LLM suite runner: sync entry, async core. Owns the asyncio event loop —
fan out prompts × repeats bounded by a Semaphore and paced by a TokenBucket,
consult the SQLite response cache BEFORE burning rate budget, grade via the
GRADERS registry, store per-repeat rows (sample_id 'qNNN#rK')."""
from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from time import perf_counter

import httpx
import numpy as np

from .. import db
from ..config import HarnessConfig, SuiteConfig
from ..datasets import PromptSample, load_prompt_dataset
from ..errors import ConfigError, ModelError
from ..grading import grade
from ..metrics.accuracy import accuracy
from ..metrics.consistency import modal_agreement, normalized_entropy
from ..models.llm.cache import ResponseCache, cache_key
from ..models.llm.client import AsyncLLMClient
from ..models.llm.rate_limiter import NullLimiter, TokenBucket
from ..obs.events import emit


def run_llm_suite(hcfg: HarnessConfig, suite: SuiteConfig, *,
                  limit: int | None = None, git_sha: str | None = None,
                  transport: httpx.AsyncBaseTransport | None = None,
                  use_cache: bool | None = None) -> str:
    if limit is not None and limit < 1:
        raise ConfigError(f"limit must be >= 1, got {limit}")
    return asyncio.run(_run(hcfg, suite, limit=limit, git_sha=git_sha,
                            transport=transport,
                            use_cache=suite.cache if use_cache is None else use_cache))


async def _run(hcfg: HarnessConfig, suite: SuiteConfig, *, limit: int | None,
               git_sha: str | None, transport: httpx.AsyncBaseTransport | None,
               use_cache: bool) -> str:
    prompts = load_prompt_dataset(suite.dataset)[: limit or None]
    client = AsyncLLMClient(suite.model, transport=transport)
    conn = db.connect(hcfg.db_path)
    db.init_db(conn)   # idempotent; the cache table must exist before first lookup
    cache = ResponseCache(conn)
    limiter = TokenBucket(suite.rate_limit_rps) if suite.rate_limit_rps else NullLimiter()
    sem = asyncio.Semaphore(suite.concurrency)
    run_id = db.create_run(conn, suite=suite.name, model_id=suite.model.model_id,
                           config_json=suite.model_dump_json(), git_sha=git_sha)
    emit(conn, "run_started", run_id=run_id, suite=suite.name, kind="llm",
         n_prompts=len(prompts), repeats=suite.repeats)
    hits = 0
    cached_sids: set[str] = set()   # excluded from latency metrics: no model call happened

    async def one(p: PromptSample, rep: int) -> tuple:
        nonlocal hits
        sid = f"{p.id}#r{rep}"
        key = cache_key(model_id=suite.model.model_id, base_url=client.base_url,
                        temperature=suite.model.temperature,
                        max_tokens=suite.model.max_tokens, prompt=p.prompt, repeat=rep)
        # Cache lookup happens BEFORE the semaphore/limiter, so cached reruns
        # don't burn rate budget.
        cached = cache.get(key) if use_cache else None
        if cached is not None:
            hits += 1
            cached_sids.add(sid)
            text, tokens, raw = cached["text"], cached["total_tokens"], cached["raw"]
            lat = 0.0
        else:
            try:
                async with sem:
                    await limiter.acquire()
                    # Clock starts AFTER the semaphore/limiter: latency_ms must
                    # measure the model call (incl. its retries), not queue depth.
                    t0 = perf_counter()
                    resp = await client.complete(p.prompt)
                    lat = (perf_counter() - t0) * 1000.0
            except ModelError as exc:
                return (run_id, sid, p.expected, "__error__", None, None,
                        (perf_counter() - t0) * 1000.0,
                        json.dumps({"error": str(exc)}))
            text, tokens, raw = resp.text, resp.total_tokens, resp.raw
            if use_cache:
                cache.put(key, suite.model.model_id,
                          {"text": text, "total_tokens": tokens, "raw": raw})
        ok = grade(p.expected, text, p.match)
        return (run_id, sid, p.expected, text, int(ok), float(ok), lat,
                json.dumps({"match": p.match, "cached": cached is not None, **raw}))

    t0 = perf_counter()
    try:
        rows = await asyncio.gather(*(one(p, r) for p in prompts
                                      for r in range(1, suite.repeats + 1)))
        rows = sorted(rows, key=lambda r: r[1])          # deterministic order
        db.insert_results(conn, rows)
        ok_rows = [r for r in rows if r[4] is not None]
        groups = defaultdict(list)
        for r in ok_rows:
            # rsplit: only the runner-appended '#rK' suffix is a delimiter, never
            # a '#r' that happens to appear inside a prompt id.
            groups[r[1].rsplit("#r", 1)[0]].append(r[3])
        lats = [r[6] for r in ok_rows if r[1] not in cached_sids]
        n = len(rows)
        for name, value in {
            "accuracy": accuracy([r[4] for r in rows]),
            "consistency_rate": modal_agreement(groups),
            "consistency_entropy": normalized_entropy(groups),
            "cache_hit_rate": hits / n if n else 0.0,
            "n_samples": float(n),
            "n_errors": float(n - len(ok_rows)),
            "mean_latency_ms": float(np.mean(lats)) if lats else 0.0,
            "p95_latency_ms": float(np.percentile(lats, 95)) if lats else 0.0,
        }.items():
            db.upsert_metric(conn, run_id, name, value)
        db.finish_run(conn, run_id, "completed", perf_counter() - t0)
        emit(conn, "run_finished", run_id=run_id, status="completed",
             duration_s=round(perf_counter() - t0, 3))
    except Exception:
        db.finish_run(conn, run_id, "failed", perf_counter() - t0)
        emit(conn, "run_finished", run_id=run_id, level="error", status="failed",
             duration_s=round(perf_counter() - t0, 3))
        raise
    finally:
        await client.aclose()
        conn.close()
    return run_id
