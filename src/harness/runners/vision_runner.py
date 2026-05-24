from __future__ import annotations

import json
from time import perf_counter

from .. import db
from ..config import HarnessConfig, ModelConfig, SuiteConfig
from ..datasets import load_image_dataset
from ..errors import ConfigError
from ..metrics.accuracy import accuracy
from ..models.dummy_color import DummyColorModel
from ..models.onnx_vision import OnnxVisionModel


def build_vision_model(mc: ModelConfig):
    if mc.adapter == "dummy_color":
        return DummyColorModel()
    if mc.adapter == "onnx":
        return OnnxVisionModel(mc)
    raise ConfigError(f"Unknown vision adapter: {mc.adapter}")   # unreachable via Pydantic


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
    t0, rows, n_errors = perf_counter(), [], 0
    try:
        for s in samples:
            t = perf_counter()
            try:
                pred = model.predict(s.path)
                lat = (perf_counter() - t) * 1000.0
                rows.append((run_id, s.sample_id, s.label, pred.label,
                             int(pred.label == s.label), pred.score, lat,
                             json.dumps(pred.raw)))
            except Exception as exc:                     # noqa: BLE001
                # WHY: one corrupt image must not void a 10k-sample run; record & continue.
                n_errors += 1
                rows.append((run_id, s.sample_id, s.label, "__error__",
                             None, None, (perf_counter() - t) * 1000.0,
                             json.dumps({"error": str(exc)})))
        db.insert_results(conn, rows)
        lats = [r[6] for r in rows if r[6] is not None]
        db.upsert_metric(conn, run_id, "accuracy", accuracy([r[4] for r in rows]))
        db.upsert_metric(conn, run_id, "n_samples", float(len(rows)))
        db.upsert_metric(conn, run_id, "n_errors", float(n_errors))
        db.upsert_metric(conn, run_id, "mean_latency_ms",
                         sum(lats) / len(lats) if lats else 0.0)
        db.finish_run(conn, run_id, "completed", perf_counter() - t0)
    except Exception:
        db.finish_run(conn, run_id, "failed", perf_counter() - t0)
        raise
    finally:
        conn.close()
    return run_id
