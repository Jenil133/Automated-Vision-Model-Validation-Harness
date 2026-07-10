# Changelog

## 1.0.0 — 2026-07-10

Phase 3: the gate, the lifecycle, the polish.

- Statistical release gate as a declarative policy engine over a `CHECKS` registry:
  `min_accuracy`, `accuracy_regression` (exact McNemar paired / two-proportion z
  unpaired), `max_accuracy_drop`, `score_psi`, `min_consistency`,
  `latency_regression` (Mann-Whitney, dual statistical + practical criterion), and an
  informational `bootstrap_ci` (fixed-seed percentile bootstrap).
- Benjamini–Hochberg FDR correction across suites for multi-suite gating
  (`gate --all` / repeated `--suite`); exit code 1 blocks merges in CI.
- Baseline lifecycle: `promote`, `show --history`, `rollback`, and tamper-evident
  `export` / `import` / `verify` with sha256 checksums over canonical JSON —
  stateless CI runners gate against a committed golden file.
- Migrations 0006–0009: `baselines`, `gate_decisions`, `baseline_history`,
  `run_events`.
- Structured observability: `run_events` table, `emit()`/`span()`, `harness events`,
  global `--verbose` / `--log-json`.
- HTML reports with dependency-free SVG charts: `report run` (metrics, gate outcome,
  latency histogram, worst samples) and `report trend` (accuracy + p95 lines with
  gate-colored markers); Jinja2 autoescaped.
- GitHub Actions `eval-gate` workflow: lint + types + tests on 3.11/3.12, then the
  offline vision_smoke gate with artifact upload.
- Hardening: ruff clean, mypy strict (`disallow_untyped_defs`), hypothesis property
  tests for the statistics, `py.typed` marker.

## 0.2.0 — 2026-06-18

Phase 2: the evaluation engine.

- Generic `Registry`; self-registering vision adapters and five graders.
- Migration-versioned SQLite (0001–0005) behind a stable `db` facade.
- Async LLM evaluation: OpenAI-compatible client with retries, token-bucket rate
  limiting, persistent SQLite response cache; per-repeat rows and
  consistency/entropy/cache metrics; fully offline-testable via MockTransport.
- Transcript ETL: manifest-driven incremental ingest, quarantine store with reason
  codes, ProcessPool parsing, warmup+median benchmark, per-model stats.
- Drift analytics: PSI, KS, chi-square, run-vs-run and transcript temporal split.
- Config v2: `${VAR}` / `${VAR:-default}` interpolation, `llm` suite kind.

## 0.1.0 — 2026-05-28

Phase 1: the vertical slice.

- Typer CLI (`init-db`, `init-data`, `run`, `runs list|show`), Pydantic-validated
  YAML config, SQLite runs/results/metrics store.
- Deterministic synthetic image dataset; offline `dummy_color` adapter and a
  config-driven ONNX adapter; accuracy/latency metrics; pytest suite.
