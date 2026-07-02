"""Jinja2 rendering of run + trend reports. Autoescape stays ON for every DB-sourced
string; `| safe` is reserved for svg.py output whose text nodes are pre-escaped."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
from jinja2 import Environment, FileSystemLoader, select_autoescape

from .. import db
from ..config import HarnessConfig
from ..errors import HarnessError
from .svg import bar_chart, line_chart

_GATE_COLORS = {"pass": "#0a7a2f", "fail": "#b00020", "none": "#999999"}


def _env() -> Environment:
    # enabled_extensions must name "j2": select_autoescape matches the FINAL
    # extension, so "run_report.html.j2" is a .j2 file — ["html"] alone silently
    # disables escaping and reintroduces the XSS this exists to prevent.
    return Environment(loader=FileSystemLoader(Path(__file__).parent / "templates"),
                       autoescape=select_autoescape(enabled_extensions=("html", "j2"),
                                                    default=True))


def render_run_report(conn: sqlite3.Connection, hcfg: HarnessConfig,
                      run_id: str) -> Path:
    run = db.get_run(conn, run_id)
    if run is None:
        raise HarnessError(f"run not found: {run_id}")
    metrics = db.get_metrics(conn, run_id)
    decision = db.latest_gate_decision(conn, run_id)
    gate = json.loads(decision["report_json"]) if decision else None
    worst = db.worst_samples(conn, run_id)
    lats = db.get_latencies(conn, run_id)
    latency_svg = ""
    if lats:
        counts, edges = np.histogram(lats, bins=12)
        labels = [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(len(counts))]
        latency_svg = bar_chart(labels, [float(c) for c in counts],
                                title="Latency distribution (ms)")
    out = hcfg.artifacts_dir / f"report-{run_id[:12]}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _env().get_template("run_report.html.j2").render(
        run=dict(run), metrics=metrics, gate=gate, worst=[dict(w) for w in worst],
        latency_svg=latency_svg)
    out.write_text(html, encoding="utf-8")
    return out


def render_trend_report(conn: sqlite3.Connection, hcfg: HarnessConfig, suite: str,
                        last_n: int = 30) -> Path:
    rows = db.runs_for_trend(conn, suite, last_n)
    if not rows:
        raise HarnessError(f"no completed runs for suite {suite!r}")
    points = []
    for r in rows:
        m = db.get_metrics(conn, r["id"])
        decision = db.latest_gate_decision(conn, r["id"])
        gate = ("pass" if decision["passed"] else "fail") if decision else "none"
        points.append({"id": r["id"], "date": r["created_at"][:10],
                       "accuracy": m.get("accuracy"), "p95": m.get("p95_latency_ms"),
                       "gate": gate})
    dates = [p["date"] for p in points]
    colors = [_GATE_COLORS[p["gate"]] for p in points]
    accuracy_svg = line_chart([p["accuracy"] or 0.0 for p in points], dates,
                              title="Accuracy", point_colors=colors)
    p95_svg = line_chart([p["p95"] or 0.0 for p in points], dates,
                         title="p95 latency (ms)")
    out = hcfg.artifacts_dir / f"trend-{suite}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    html = _env().get_template("trend_report.html.j2").render(
        suite=suite, points=points, accuracy_svg=accuracy_svg, p95_svg=p95_svg)
    out.write_text(html, encoding="utf-8")
    return out
