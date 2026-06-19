from __future__ import annotations

import json as _json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import db
from .config import load_harness_config, load_suite
from .errors import HarnessError
from .metrics.drift import drift_between_runs, transcript_latency_drift
from .pipeline.aggregate import quarantine_summary, transcript_stats
from .pipeline.bench import benchmark
from .pipeline.ingest import ingest_files
from .pipeline.synthetic import generate_logs
from .runners.llm_runner import run_llm_suite
from .runners.vision_runner import run_vision_suite
from .sampledata import generate_dataset

app = typer.Typer(help="Automated vision/LLM model validation harness", no_args_is_help=True)
runs_app = typer.Typer(help="Inspect past runs", no_args_is_help=True)
db_app = typer.Typer(help="Database migrations", no_args_is_help=True)
pipeline_app = typer.Typer(help="Transcript ETL pipeline", no_args_is_help=True)
drift_app = typer.Typer(help="Drift analytics", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(db_app, name="db")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(drift_app, name="drift")
console = Console()

DRIFT_RUN_METRICS = ("drift_psi_score", "drift_ks_pvalue_score", "drift_psi_latency",
                     "drift_ks_pvalue_latency", "drift_chi2_pvalue_labels")


def _cfg():
    return load_harness_config()


@app.command("init-db")
def init_db_cmd():
    """Create (or migrate) harness.db. Alias for `harness db migrate`."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    conn.close()
    console.print(f"[green]Initialized[/green] {cfg.db_path}")


@db_app.command("migrate")
def db_migrate_cmd():
    """Apply pending schema migrations."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    applied = db.migrate(conn)
    conn.close()
    if applied:
        console.print(f"[green]applied:[/green] {', '.join(map(str, applied))}")
    else:
        console.print("up to date")


@db_app.command("status")
def db_status_cmd():
    """Show applied vs pending migrations."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    rows = db.status(conn)
    conn.close()
    t = Table("version", "name", "applied_at")
    for r in rows:
        t.add_row(str(r["version"]), r["name"],
                  r["applied_at"] or "[yellow]pending[/yellow]")
    console.print(t)


@app.command("init-data")
def init_data_cmd(n: int = 60, mislabel_rate: float = 0.05,
                  brightness: float = 1.0, seed: int = 42,
                  out_dir: Path = Path("data/samples")):
    """Generate the synthetic labeled image dataset (offline, deterministic)."""
    total, mis = generate_dataset(out_dir, n=n, mislabel_rate=mislabel_rate,
                                  brightness=brightness, seed=seed)
    console.print(f"Wrote {total} images ({mis} mislabeled) to {out_dir}")


@app.command("init-logs")
def init_logs_cmd(files: int = 3, lines: int = 20000, malformed_rate: float = 0.01,
                  seed: int = 42,
                  drift_file: bool = typer.Option(False, "--drift-file/--no-drift-file"),
                  out_dir: Path = Path("data/logs")):
    """Generate synthetic transcript logs (offline fodder for the ETL pipeline)."""
    total, malformed = generate_logs(out_dir, files=files, lines=lines,
                                     malformed_rate=malformed_rate, seed=seed,
                                     drift_file=drift_file)
    n_files = files + (1 if drift_file else 0)
    console.print(f"Wrote {n_files} files, {total} lines "
                  f"({malformed} malformed) to {out_dir}")


@app.command("run")
def run_cmd(suite: str = typer.Option(..., "--suite"),
            limit: int | None = typer.Option(None, "--limit", min=1),
            git_sha: str | None = typer.Option(None, "--git-sha"),
            no_cache: bool = typer.Option(False, "--no-cache",
                                          help="LLM suites: bypass the response cache")):
    """Run an evaluation suite and store results + metrics."""
    cfg = _cfg()
    sc = load_suite(cfg, suite)
    if sc.kind == "vision":
        run_id = run_vision_suite(cfg, sc, limit=limit, git_sha=git_sha)
    else:
        # Tri-state: --no-cache forces False; otherwise None lets the runner
        # honor the suite's own `cache:` setting.
        run_id = run_llm_suite(cfg, sc, limit=limit, git_sha=git_sha,
                               use_cache=False if no_cache else None)
    conn = db.connect(cfg.db_path)
    m = db.get_metrics(conn, run_id)
    conn.close()
    line = (f"Run [bold]{run_id}[/bold] completed  "
            f"accuracy={m.get('accuracy', 0):.3f}  "
            f"n={int(m.get('n_samples', 0))}  errors={int(m.get('n_errors', 0))}")
    if "consistency_rate" in m:
        line += f"  consistency={m['consistency_rate']:.3f}"
    if sc.kind == "llm":
        line += f"  cache_hit_rate={m.get('cache_hit_rate', 0):.2f}"
    console.print(line)


@runs_app.command("list")
def runs_list(suite: str | None = None, limit: int = 20):
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    t = Table("id", "created_at", "suite", "model", "status", "accuracy")
    for r in db.list_runs(conn, suite, limit):
        acc = db.get_metrics(conn, r["id"]).get("accuracy")
        t.add_row(r["id"][:12], r["created_at"], r["suite"], r["model_id"],
                  r["status"], "-" if acc is None else f"{acc:.3f}")
    conn.close()
    console.print(t)


@runs_app.command("show")
def runs_show(run_id: str):
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    # Prefix lookup: `runs list` shows truncated ids, so accept those here too.
    matches = db.find_runs(conn, run_id)
    if not matches:
        conn.close()
        raise HarnessError(f"No such run: {run_id}")
    if len(matches) > 1:
        conn.close()
        raise HarnessError(f"Ambiguous run id prefix: {run_id} (matches multiple runs)")
    r = matches[0]
    console.print(dict(r))
    console.print(db.get_metrics(conn, r["id"]))
    conn.close()


def _default_log_paths() -> list[Path]:
    paths = sorted(Path("data/logs").glob("*.jsonl"))
    if not paths:
        raise HarnessError("no input files in data/logs (run `harness init-logs`?)")
    return paths


@pipeline_app.command("ingest")
def pipeline_ingest_cmd(paths: list[Path] = typer.Argument(None),
                        workers: int = typer.Option(0, "--workers", min=0),
                        force: bool = typer.Option(False, "--force")):
    """Incrementally ingest transcript logs (sha-skip unchanged completed files)."""
    cfg = _cfg()
    stats = ingest_files(cfg.db_path, paths or _default_log_paths(),
                         workers=workers, force=force)
    console.print(f"processed={stats.files_processed}  skipped={stats.files_skipped}  "
                  f"rows={stats.rows}  quarantined={stats.quarantined}  "
                  f"workers={stats.workers}  {stats.seconds:.2f}s")
    conn = db.connect(cfg.db_path)
    summary = quarantine_summary(conn)
    conn.close()
    if summary:
        console.print("quarantine: " +
                      ", ".join(f"{s['reason']}={s['count']}" for s in summary))


@pipeline_app.command("bench")
def pipeline_bench_cmd(paths: list[Path] = typer.Argument(None),
                       workers: int = typer.Option(0, "--workers", min=0),
                       repetitions: int = typer.Option(3, "--repetitions", min=1),
                       warmup: int = typer.Option(1, "--warmup", min=0)):
    """Benchmark serial vs parallel parsing (medians after warmup)."""
    result = benchmark(paths or _default_log_paths(), workers=workers,
                       repetitions=repetitions, warmup=warmup)
    console.print(f"lines={result['lines_parsed']}  malformed={result['malformed']}  "
                  f"workers={result['workers']}")
    console.print(f"serial median   {result['serial_s']:.3f}s")
    console.print(f"parallel median {result['parallel_s']:.3f}s")
    console.print(f"speedup         {result['speedup_pct']:.1f}%")


@pipeline_app.command("stats")
def pipeline_stats_cmd(since: str | None = typer.Option(None, "--since")):
    """Per-model aggregates over ingested transcripts."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    rows = transcript_stats(conn, since)
    conn.close()
    t = Table("model", "n", "mean_latency_ms", "p50_latency_ms", "p95_latency_ms",
              "total_tokens")
    for r in rows:
        t.add_row(r["model_id"], str(r["n"]), f"{r['mean_latency_ms']:.1f}",
                  f"{r['p50_latency_ms']:.1f}", f"{r['p95_latency_ms']:.1f}",
                  str(r["total_tokens_sum"]))
    console.print(t)


@pipeline_app.command("quarantine")
def pipeline_quarantine_cmd(limit: int = typer.Option(20, "--limit", min=1),
                            reason: str | None = typer.Option(None, "--reason")):
    """Inspect dead-letter rows (malformed transcript lines + reason codes)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    sql = "SELECT * FROM transcript_quarantine"
    params: tuple = ()
    if reason:
        sql += " WHERE reason = ?"
        params = (reason,)
    sql += " ORDER BY source_file, line_no LIMIT ?"
    rows = conn.execute(sql, (*params, limit)).fetchall()
    conn.close()
    t = Table("source_file", "line", "reason", "raw_line")
    for r in rows:
        raw = r["raw_line"]
        t.add_row(r["source_file"], str(r["line_no"]), r["reason"],
                  raw[:60] + ("…" if len(raw) > 60 else ""))
    console.print(t)


def _resolve_run(conn, suite: str, ref: str):
    if ref == "latest":
        row = db.latest_run(conn, suite)
        if row is None:
            raise HarnessError(f"no completed runs for suite {suite!r}")
        return row
    matches = db.find_runs(conn, ref)
    if not matches:
        raise HarnessError(f"No such run: {ref}")
    if len(matches) > 1:
        raise HarnessError(f"Ambiguous run id prefix: {ref} (matches multiple runs)")
    return matches[0]


@drift_app.command("runs")
def drift_runs_cmd(suite: str = typer.Option(..., "--suite"),
                   reference: str = typer.Option(..., "--reference"),
                   current: str = typer.Option(..., "--current")):
    """Compare two runs of one suite; store drift metrics on the current run."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        ref = _resolve_run(conn, suite, reference)
        cur = _resolve_run(conn, suite, current)
        for row, label in ((ref, "reference"), (cur, "current")):
            if row["suite"] != suite:
                raise HarnessError(f"{label} run {row['id'][:12]} belongs to suite "
                                   f"{row['suite']!r}, not {suite!r}")
        if ref["id"] == cur["id"]:
            raise HarnessError("reference and current must be distinct runs")
        metrics = drift_between_runs(conn, ref["id"], cur["id"])
        for name, value in metrics.items():
            db.upsert_metric(conn, cur["id"], name, value)
            console.print(f"{name} = {value:.6f}")
        skipped = [n for n in DRIFT_RUN_METRICS if n not in metrics]
        if skipped:
            console.print(f"[yellow]skipped (fewer than MIN_N usable values on one "
                          f"side):[/yellow] {', '.join(skipped)}")
    finally:
        conn.close()


@drift_app.command("transcripts")
def drift_transcripts_cmd(split: str = typer.Option(..., "--split"),
                          json_path: Path | None = typer.Option(None, "--json")):
    """Temporal telemetry drift: transcript latency before vs after --split."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    metrics = transcript_latency_drift(conn, split)
    conn.close()
    if not metrics:
        console.print(f"[yellow]skipped:[/yellow] fewer than MIN_N transcript "
                      f"latencies on one side of {split}")
    for name, value in metrics.items():
        console.print(f"{name} = {value:.6f}")
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(_json.dumps({"split": split, **metrics}, indent=2),
                             encoding="utf-8")
        console.print(f"wrote {json_path}")


def main():                                   # single choke point for clean errors
    try:
        app()
    except HarnessError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise SystemExit(2)                   # not typer.Exit: we are outside the app here


if __name__ == "__main__":
    main()
