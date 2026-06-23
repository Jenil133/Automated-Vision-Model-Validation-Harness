from __future__ import annotations

import json
from collections import defaultdict
from time import perf_counter
from typing import Any

import numpy as np

from .. import db
from ..config import HarnessConfig, ModelConfig, SuiteConfig
from ..datasets import load_image_dataset
from ..errors import ConfigError
from ..metrics.accuracy import accuracy
from ..metrics.consistency import modal_agreement, normalized_entropy
from ..models import VISION_ADAPTERS
from ..obs.events import emit


def build_vision_model(mc: ModelConfig) -> Any:
    return VISION_ADAPTERS.get(mc.adapter)(mc)


def run_vision_suite(hcfg: HarnessConfig, suite: SuiteConfig, *,
                     limit: int | None = None, git_sha: str | None = None) -> str:
    if limit is not None and limit < 1:
        # limit=0 would fake a 'completed' run with accuracy 0.0 (poisoning the
        # Phase 3 baseline); negative slices silently drop trailing samples.
        raise ConfigError(f"limit must be >= 1, got {limit}")
    conn = db.connect(hcfg.db_path)
    db.init_db(conn)   # idempotent: `run` before `init-db` must not crash with raw SQL errors
    model = build_vision_model(suite.model)
    samples = load_image_dataset(suite.dataset)
    if limit is not None:
        samples = samples[:limit]
    run_id = db.create_run(conn, suite=suite.name, model_id=model.model_id,
                           config_json=suite.model_dump_json(), git_sha=git_sha)
    emit(conn, "run_started", run_id=run_id, suite=suite.name, kind="vision",
         n_samples=len(samples))
    rows: list[tuple] = []
    t0, n_errors = perf_counter(), 0
    # Repeat passes exist to DETECT nondeterminism; they vote into consistency_*
    # but are never stored in results (PK is (run_id, sample_id)) — unlike LLM
    # repeats, which are the artifact itself.
    votes: dict[str, list[str]] = defaultdict(list)
    try:
        for s in samples:
            t = perf_counter()
            try:
                pred = model.predict(s.path)
                lat = (perf_counter() - t) * 1000.0
                rows.append((run_id, s.sample_id, s.label, pred.label,
                             int(pred.label == s.label), pred.score, lat,
                             json.dumps(pred.raw)))
                votes[s.sample_id].append(pred.label)
            except Exception as exc:                     # noqa: BLE001
                # WHY: one corrupt image must not void a 10k-sample run; record & continue.
                n_errors += 1
                rows.append((run_id, s.sample_id, s.label, "__error__",
                             None, None, (perf_counter() - t) * 1000.0,
                             json.dumps({"error": str(exc)})))
        if suite.repeats > 1:
            for _ in range(suite.repeats - 1):
                for s in samples:
                    try:
                        label = model.predict(s.path).label
                    except Exception:                    # noqa: BLE001
                        continue   # failed repeat = missing vote, never a crash — and no
                                   # empty votes[] entry, which would fake 0.0 entropy
                    votes[s.sample_id].append(label)
        db.insert_results(conn, rows)
        lats = [r[6] for r in rows if r[4] is not None]
        db.upsert_metric(conn, run_id, "accuracy", accuracy([r[4] for r in rows]))
        db.upsert_metric(conn, run_id, "n_samples", float(len(rows)))
        db.upsert_metric(conn, run_id, "n_errors", float(n_errors))
        db.upsert_metric(conn, run_id, "mean_latency_ms",
                         sum(lats) / len(lats) if lats else 0.0)
        db.upsert_metric(conn, run_id, "p95_latency_ms",
                         float(np.percentile(lats, 95)) if lats else 0.0)
        if suite.repeats > 1:
            db.upsert_metric(conn, run_id, "consistency_rate", modal_agreement(votes))
            db.upsert_metric(conn, run_id, "consistency_entropy", normalized_entropy(votes))
        db.finish_run(conn, run_id, "completed", perf_counter() - t0)
        emit(conn, "run_finished", run_id=run_id, status="completed",
             duration_s=round(perf_counter() - t0, 3))
    except Exception:
        db.finish_run(conn, run_id, "failed", perf_counter() - t0)
        emit(conn, "run_finished", run_id=run_id, level="error", status="failed",
             duration_s=round(perf_counter() - t0, 3))
        raise
    finally:
        conn.close()
    return run_id
