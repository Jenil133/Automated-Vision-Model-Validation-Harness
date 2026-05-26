from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import db
from .config import load_harness_config, load_suite
from .errors import HarnessError
from .runners.vision_runner import run_vision_suite
from .sampledata import generate_dataset

app = typer.Typer(help="Automated vision/LLM model validation harness", no_args_is_help=True)
runs_app = typer.Typer(help="Inspect past runs", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
console = Console()


def _cfg():
    return load_harness_config()


@app.command("init-db")
def init_db_cmd():
    """Create (or additively migrate) harness.db."""
    cfg = _cfg()
    conn = db.connect(cfg.db_path)
    db.init_db(conn)
    conn.close()
    console.print(f"[green]Initialized[/green] {cfg.db_path}")


@app.command("init-data")
def init_data_cmd(n: int = 60, mislabel_rate: float = 0.05,
                  brightness: float = 1.0, seed: int = 42,
                  out_dir: Path = Path("data/samples")):
    """Generate the synthetic labeled image dataset (offline, deterministic)."""
    total, mis = generate_dataset(out_dir, n=n, mislabel_rate=mislabel_rate,
                                  brightness=brightness, seed=seed)
    console.print(f"Wrote {total} images ({mis} mislabeled) to {out_dir}")


@app.command("run")
def run_cmd(suite: str = typer.Option(..., "--suite"),
            limit: int | None = typer.Option(None, "--limit", min=1),
            git_sha: str | None = typer.Option(None, "--git-sha")):
    """Run an evaluation suite and store results + metrics."""
    cfg = _cfg()
    sc = load_suite(cfg, suite)
    if sc.kind == "vision":
        run_id = run_vision_suite(cfg, sc, limit=limit, git_sha=git_sha)
    else:                                    # Phase 2 adds the 'llm' branch here
        raise HarnessError(f"Suite kind not supported yet: {sc.kind}")
    conn = db.connect(cfg.db_path)
    m = db.get_metrics(conn, run_id)
    conn.close()
    console.print(f"Run [bold]{run_id}[/bold] completed  "
                  f"accuracy={m.get('accuracy', 0):.3f}  "
                  f"n={int(m.get('n_samples', 0))}  errors={int(m.get('n_errors', 0))}")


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


def main():                                   # single choke point for clean errors
    try:
        app()
    except HarnessError as exc:
        console.print(f"[red]error:[/red] {exc}")
        raise SystemExit(2)                   # not typer.Exit: we are outside the app here


if __name__ == "__main__":
    main()
