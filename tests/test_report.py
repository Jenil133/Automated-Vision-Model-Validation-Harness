from harness import db
from harness.config import HarnessConfig
from harness.gate.engine import evaluate_gate
from harness.gate.policy import load_policy
from harness.report.html_report import render_run_report, render_trend_report
from harness.report.svg import bar_chart, line_chart
from tests.test_gate_engine import make_run, make_suite


def _setup(tmp_path):
    conn = db.connect(tmp_path / "r.db")
    db.migrate(conn)
    hcfg = HarnessConfig(db_path=tmp_path / "r.db", artifacts_dir=tmp_path / "artifacts")
    return conn, hcfg


def test_run_report_renders_and_escapes(tmp_path):
    conn, hcfg = _setup(tmp_path)
    run = make_run(conn, "vision_smoke", [1] * 58 + [0] * 2)
    conn.execute("UPDATE results SET predicted = ? WHERE run_id = ? AND correct = 0",
                 ("<script>alert(1)</script>", run))
    conn.commit()
    base = make_run(conn, "vision_smoke", [1] * 60)
    rep = evaluate_gate(conn, suite_cfg=make_suite(), candidate_run=run,
                        baseline_run=base)
    db.insert_gate_decision(conn, suite="vision_smoke", candidate_run=run,
                            baseline_run=base, passed=rep.passed,
                            policy_json=load_policy(make_suite()).model_dump_json(),
                            report_json=rep.to_json())
    path = render_run_report(conn, hcfg, run)
    html = path.read_text()
    assert run[:12] in html
    assert "<svg" in html                                # latency histogram present
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "Gate" in html
    conn.close()


def test_trend_report_three_runs(tmp_path):
    conn, hcfg = _setup(tmp_path)
    for correct in ([1] * 60, [1] * 58 + [0] * 2, [1] * 55 + [0] * 5):
        make_run(conn, "vision_smoke", correct)
    path = render_trend_report(conn, hcfg, "vision_smoke")
    html = path.read_text()
    assert html.count("<svg") == 2
    assert "Trend — vision_smoke" in html
    conn.close()


def test_svg_edge_cases():
    assert "<svg" in line_chart([], [])
    flat = line_chart([5.0, 5.0, 5.0], ["a", "b", "c"])          # no ZeroDivision
    assert "polyline" in flat
    single = line_chart([1.0], ["only"])
    assert "circle" in single
    assert "&lt;b&gt;" in line_chart([1.0], ["<b>"])             # labels escaped
    assert "rect" in bar_chart(["a"], [3.0])
