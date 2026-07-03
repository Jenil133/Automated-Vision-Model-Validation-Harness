from __future__ import annotations

import json as _json
import sqlite3
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import db
from .config import HarnessConfig, load_harness_config, load_suite
from .errors import HarnessError
from .gate.baseline_io import export_baseline, import_baseline, rollback_baseline, verify_file
from .gate.engine import apply_benjamini_hochberg, evaluate_gate
from .gate.policy import load_policy
from .metrics.drift import drift_between_runs, transcript_latency_drift
from .obs import logging_setup
from .obs.events import emit
from .pipeline.aggregate import quarantine_summary, transcript_stats
from .pipeline.bench import benchmark
from .pipeline.ingest import ingest_files
from .pipeline.synthetic import generate_logs
from .report.html_report import render_run_report, render_trend_report
from .runners.llm_runner import run_llm_suite
from .runners.vision_runner import run_vision_suite
from .sampledata import generate_dataset

app = typer.Typer(help="Automated vision/LLM model validation harness", no_args_is_help=True)
runs_app = typer.Typer(help="Inspect past runs", no_args_is_help=True)
db_app = typer.Typer(help="Database migrations", no_args_is_help=True)
pipeline_app = typer.Typer(help="Transcript ETL pipeline", no_args_is_help=True)
drift_app = typer.Typer(help="Drift analytics", no_args_is_help=True)
baseline_app = typer.Typer(help="Baseline lifecycle", no_args_is_help=True)
report_app = typer.Typer(help="HTML reports", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(db_app, name="db")
app.add_typer(pipeline_app, name="pipeline")
app.add_typer(drift_app, name="drift")
app.add_typer(baseline_app, name="baseline")
app.add_typer(report_app, name="report")
console = Console()


@app.callback()
def _root(verbose: bool = typer.Option(False, "--verbose", "-v",
                                       help="Debug-level logging"),
          log_json: bool = typer.Option(False, "--log-json",
                                        help="One JSON object per log line")) -> None:
    logging_setup.setup(verbose=verbose, json_logs=log_json)

DRIFT_RUN_METRICS = ("drift_psi_score", "drift_ks_pvalue_score", "drift_psi_latency",
                     "drift_ks_pvalue_latency", "drift_chi2_pvalue_labels")


def _cfg() -> HarnessConfig:
    return load_harness_config()


@app.command("init-db")
def init_db_cmd() -> None:
    """Create (or migrate) harness.db. Alias for `harness db migrate`."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    conn.close()
    console.print(f"[green]Initialized[/green] {cfg.db_path}")


@db_app.command("migrate")
def db_migrate_cmd() -> None:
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
def db_status_cmd() -> None:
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
                  out_dir: Path = Path("data/samples")) -> None:
    """Generate the synthetic labeled image dataset (offline, deterministic)."""
    total, mis = generate_dataset(out_dir, n=n, mislabel_rate=mislabel_rate,
                                  brightness=brightness, seed=seed)
    console.print(f"Wrote {total} images ({mis} mislabeled) to {out_dir}")


@app.command("init-logs")
def init_logs_cmd(files: int = 3, lines: int = 20000, malformed_rate: float = 0.01,
                  seed: int = 42,
                  drift_file: bool = typer.Option(False, "--drift-file/--no-drift-file"),
                  out_dir: Path = Path("data/logs")) -> None:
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
                                          help="LLM suites: bypass the response cache")) -> None:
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
def runs_list(suite: str | None = None, limit: int = 20) -> None:
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)   # a fresh DB must render an empty table, not a traceback
        t = Table("id", "created_at", "suite", "model", "status", "accuracy")
        for r in db.list_runs(conn, suite, limit):
            acc = db.get_metrics(conn, r["id"]).get("accuracy")
            t.add_row(r["id"][:12], r["created_at"], r["suite"], r["model_id"],
                      r["status"], "-" if acc is None else f"{acc:.3f}")
        console.print(t)
    finally:
        conn.close()


@runs_app.command("show")
def runs_show(run_id: str) -> None:
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        # Prefix lookup: `runs list` shows truncated ids, so accept those here too.
        matches = db.find_runs(conn, run_id)
        if not matches:
            raise HarnessError(f"No such run: {run_id}")
        if len(matches) > 1:
            raise HarnessError(f"Ambiguous run id prefix: {run_id} (matches multiple runs)")
        r = matches[0]
        console.print(dict(r))
        console.print(db.get_metrics(conn, r["id"]))
    finally:
        conn.close()


def _default_log_paths() -> list[Path]:
    paths = sorted(Path("data/logs").glob("*.jsonl"))
    if not paths:
        raise HarnessError("no input files in data/logs (run `harness init-logs`?)")
    return paths


@pipeline_app.command("ingest")
def pipeline_ingest_cmd(paths: list[Path] = typer.Argument(None),
                        workers: int = typer.Option(0, "--workers", min=0),
                        force: bool = typer.Option(False, "--force")) -> None:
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
                       warmup: int = typer.Option(1, "--warmup", min=0)) -> None:
    """Benchmark serial vs parallel parsing (medians after warmup)."""
    result = benchmark(paths or _default_log_paths(), workers=workers,
                       repetitions=repetitions, warmup=warmup)
    console.print(f"lines={result['lines_parsed']}  malformed={result['malformed']}  "
                  f"workers={result['workers']}")
    console.print(f"serial median   {result['serial_s']:.3f}s")
    console.print(f"parallel median {result['parallel_s']:.3f}s")
    console.print(f"speedup         {result['speedup_pct']:.1f}%")


@pipeline_app.command("stats")
def pipeline_stats_cmd(since: str | None = typer.Option(None, "--since")) -> None:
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
                            reason: str | None = typer.Option(None, "--reason")) -> None:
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


def _resolve_run(conn: sqlite3.Connection, suite: str, ref: str) -> sqlite3.Row:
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
                   current: str = typer.Option(..., "--current")) -> None:
    """Compare two runs of one suite; store drift metrics on the current run."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)   # a fresh DB must raise HarnessError paths, not raw SQL errors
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
                          json_path: Path | None = typer.Option(None, "--json")) -> None:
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


def _resolve_candidate(conn: sqlite3.Connection, token: str,
                       suite: str | None) -> sqlite3.Row:
    """Resolve RUN|latest for baseline/gate commands ('latest' needs --suite)."""
    if token == "latest":
        if not suite:
            raise HarnessError("'latest' requires --suite")
        r = db.latest_run(conn, suite)
        if r is None:
            raise HarnessError(f"no completed runs for suite {suite!r}")
        return r
    matches = db.find_runs(conn, token)
    if not matches:
        raise HarnessError(f"run not found: {token}")
    if len(matches) > 1:
        raise HarnessError(f"Ambiguous run id prefix: {token} (matches multiple runs)")
    return matches[0]


def _single_baseline_model(conn: sqlite3.Connection, suite: str,
                           model_id: str | None) -> str:
    if model_id:
        return model_id
    rows = conn.execute("SELECT model_id FROM baselines WHERE suite = ?",
                        (suite,)).fetchall()
    if not rows:
        raise HarnessError(f"no baseline for suite {suite!r}")
    if len(rows) > 1:
        raise HarnessError(f"suite {suite!r} has multiple baseline models; "
                           f"pass --model-id")
    return rows[0][0]


@baseline_app.command("promote")
def baseline_promote(run: str = typer.Argument(...),
                     suite: str | None = typer.Option(None, "--suite")) -> None:
    """Promote RUN (or 'latest' with --suite) as the live baseline for its suite."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        r = _resolve_candidate(conn, run, suite)
        if suite and r["suite"] != suite:
            raise HarnessError(f"run {r['id'][:12]} belongs to suite {r['suite']!r}")
        if r["status"] != "completed":
            raise HarnessError(f"cannot promote a {r['status']!r} run")
        db.set_baseline(conn, suite=r["suite"], model_id=r["model_id"], run_id=r["id"])
        db.add_baseline_history(conn, suite=r["suite"], model_id=r["model_id"],
                                run_id=r["id"], action="promote")
        console.print(f"[green]Promoted[/green] {r['id'][:12]} as baseline for "
                      f"{r['suite']} / {r['model_id']}")
    finally:
        conn.close()


@baseline_app.command("show")
def baseline_show(suite: str = typer.Option(..., "--suite"),
                  history: bool = typer.Option(False, "--history")) -> None:
    """Show the live baseline (and optionally the audit history)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        rows = conn.execute("SELECT * FROM baselines WHERE suite = ?",
                            (suite,)).fetchall()
        if not rows:
            raise HarnessError(f"no baseline for suite {suite!r}")
        for b in rows:
            console.print(dict(b))
            console.print(db.get_metrics(conn, b["run_id"]))
            if history:
                t = Table("created_at", "action", "run_id")
                for h in db.baseline_history(conn, suite, b["model_id"]):
                    t.add_row(h["created_at"], h["action"], h["run_id"][:12])
                console.print(t)
    finally:
        conn.close()


@baseline_app.command("rollback")
def baseline_rollback(suite: str = typer.Option(..., "--suite"),
                      model_id: str | None = typer.Option(None, "--model-id")) -> None:
    """Re-activate the previous baseline from history."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        mid = _single_baseline_model(conn, suite, model_id)
        run_id = rollback_baseline(conn, suite, mid)
        console.print(f"[green]Rolled back[/green] {suite} / {mid} to {run_id[:12]}")
    finally:
        conn.close()


@baseline_app.command("export")
def baseline_export(suite: str = typer.Option(..., "--suite"),
                    model_id: str | None = typer.Option(None, "--model-id"),
                    out: Path | None = typer.Option(None, "-o", "--out")) -> None:
    """Write the checksummed golden baseline JSON (default baselines/<suite>.json)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        mid = _single_baseline_model(conn, suite, model_id)
        path = export_baseline(conn, suite, mid, out or Path("baselines") / f"{suite}.json")
        console.print(f"[green]Exported[/green] {path}")
    finally:
        conn.close()


@baseline_app.command("import")
def baseline_import(path: Path = typer.Argument(...)) -> None:
    """Import a checksummed baseline file (idempotent; tamper-checked)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        run_id = import_baseline(conn, path)
        console.print(f"[green]Imported[/green] baseline run {run_id[:12]} from {path}")
    finally:
        conn.close()


@baseline_app.command("verify")
def baseline_verify(path: Path = typer.Argument(...)) -> None:
    """Verify a baseline file's checksum without importing it."""
    checksum = verify_file(path)
    console.print(f"[green]OK[/green] {path}  sha256={checksum}")


@app.command("gate")
def gate_cmd(suite: list[str] = typer.Option([], "--suite"),
             all_suites: bool = typer.Option(False, "--all"),
             candidate: str = typer.Option("latest", "--candidate")) -> None:
    """Evaluate the release gate. Exit 0 = pass, 1 = checks failed, 2 = error."""
    cfg = _cfg()
    names = sorted(p.stem for p in cfg.suites_dir.glob("*.yaml")) if all_suites else suite
    if not names:
        raise HarnessError("pass --suite NAME (repeatable) or --all")
    if candidate != "latest" and len(names) != 1:
        raise HarnessError("--candidate requires exactly one --suite")
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        reports, alpha = [], None
        alphas: set[float] = set()
        for name in names:
            sc = load_suite(cfg, name)
            cand = _resolve_candidate(conn, candidate, name)
            if cand["suite"] != name:
                raise HarnessError(f"run {cand['id'][:12]} belongs to {cand['suite']!r}")
            if cand["status"] != "completed":
                # A crashed run's partial results must never green-light a release.
                raise HarnessError(f"cannot gate a {cand['status']!r} run "
                                   f"({cand['id'][:12]})")
            alphas.add(sc.thresholds.alpha)
            base = db.get_baseline(conn, name, cand["model_id"])
            if base is None:
                console.print(f"[yellow]warning:[/yellow] {name}: no baseline — "
                              "absolute checks only")
            rep = evaluate_gate(conn, suite_cfg=sc, candidate_run=cand["id"],
                                baseline_run=base["run_id"] if base else None)
            reports.append((sc, cand, base, rep))
            alpha = sc.thresholds.alpha if alpha is None else alpha
        if len(reports) > 1 and len(alphas) > 1:
            # BH needs ONE family alpha; silently picking one suite's would make
            # verdicts depend on the alphabetical position of unrelated configs.
            raise HarnessError(
                f"gated suites disagree on thresholds.alpha ({sorted(alphas)}); "
                f"align them before multi-suite gating")
        if len(reports) > 1 and alpha is not None:
            apply_benjamini_hochberg([r for *_, r in reports], alpha)
        any_failed = False
        cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        for sc, cand, base, rep in reports:
            db.insert_gate_decision(conn, suite=sc.name, candidate_run=cand["id"],
                                    baseline_run=base["run_id"] if base else None,
                                    passed=rep.passed,
                                    policy_json=load_policy(sc).model_dump_json(),
                                    report_json=rep.to_json())
            art = cfg.artifacts_dir / f"gate-{cand['id'][:12]}.json"
            art.write_text(rep.to_json(), encoding="utf-8")
            emit(conn, "gate_decided", run_id=cand["id"], suite=sc.name,
                 passed=rep.passed)
            t = Table("check", "verdict", "value", "threshold", "detail",
                      title=f"{sc.name} — candidate {cand['id'][:12]}")
            for c in rep.checks:
                verdict = ("[dim]INFO[/dim]" if c.informational
                           else "[green]PASS[/green]" if c.passed
                           else "[red]FAIL[/red]")
                t.add_row(c.name, verdict,
                          "-" if c.value is None else f"{c.value:.4f}",
                          "-" if c.threshold is None else f"{c.threshold:.4f}",
                          c.detail)
            console.print(t)
            console.print(f"Gate artifact: {art}")
            any_failed |= not rep.passed
    finally:
        conn.close()
    if any_failed:
        console.print("[red]GATE FAILED[/red]")
        raise typer.Exit(code=1)               # ONLY gate may exit 1
    console.print("[green]GATE PASSED[/green]")


@report_app.command("run")
def report_run(run: str = typer.Argument("latest"),
               suite: str | None = typer.Option(None, "--suite")) -> None:
    """Render the HTML run report into artifacts/."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        r = _resolve_candidate(conn, run, suite)
        path = render_run_report(conn, cfg, r["id"])
        console.print(f"[green]Wrote[/green] {path}")
    finally:
        conn.close()


@report_app.command("trend")
def report_trend(suite: str = typer.Option(..., "--suite"),
                 last: int = typer.Option(30, "--last", min=1)) -> None:
    """Render the HTML trend report (accuracy + p95, gate-colored markers)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        path = render_trend_report(conn, cfg, suite, last)
        console.print(f"[green]Wrote[/green] {path}")
    finally:
        conn.close()


@app.command("events")
def events_cmd(run: str | None = typer.Option(None, "--run"),
               limit: int = typer.Option(50, "--limit", min=1)) -> None:
    """List structured run events (newest first)."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        run_id = None
        if run is not None:
            # Resolve the truncated ids the CLI itself displays; an exact-match
            # filter would silently return an empty table for them.
            matches = db.find_runs(conn, run)
            if not matches:
                raise HarnessError(f"No such run: {run}")
            if len(matches) > 1:
                raise HarnessError(f"Ambiguous run id prefix: {run} "
                                   f"(matches multiple runs)")
            run_id = matches[0]["id"]
        t = Table("ts", "level", "event", "run", "payload")
        for e in db.list_events(conn, run_id, limit):
            t.add_row(e["ts"], e["level"], e["event"],
                      (e["run_id"] or "")[:12], e["payload_json"][:60])
        console.print(t)
    finally:
        conn.close()


def main() -> None:                           # single choke point for clean errors
    try:
        app()
    except HarnessError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise SystemExit(2) from exc          # not typer.Exit: we are outside the app here


if __name__ == "__main__":
    main()
