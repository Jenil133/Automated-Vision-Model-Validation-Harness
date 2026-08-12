"""CLI contract tests: invoke commands through cli.main() exactly as the console
script does, asserting the exit-code contract CI depends on — 0 success, 1 gate
failure only, 2 HarnessError/usage — plus the user-visible output."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from harness import cli, db


def invoke(*argv: str) -> int:
    """Run `harness <argv>` in-process through main() (the real entry point,
    including its HarnessError -> exit 2 mapping). Returns the exit code."""
    old_argv = sys.argv
    sys.argv = ["harness", *argv]
    try:
        cli.main()
        return 0
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 2
    finally:
        sys.argv = old_argv


@pytest.fixture()
def ran_project(project):
    """Project fixture + one completed vision run."""
    assert invoke("init-db") == 0
    assert invoke("run", "--suite", "vision_smoke") == 0
    return project


def test_init_db_and_status(project, capsys):
    assert invoke("init-db") == 0
    assert "Initialized" in capsys.readouterr().out
    assert invoke("db", "status") == 0
    assert invoke("db", "migrate") == 0
    assert "up to date" in capsys.readouterr().out


def test_runs_list_on_fresh_db_exits_zero(project):
    # Regression: used to crash with 'no such table: runs' (traceback, exit 1)
    # when invoked before any init-db.
    assert invoke("runs", "list") == 0


def test_runs_show_unknown_id_exits_two(project, capsys):
    invoke("init-db")
    assert invoke("runs", "show", "deadbeef") == 2
    assert "No such run" in capsys.readouterr().out


def test_run_and_show_by_prefix(project, capsys):
    assert invoke("init-db") == 0
    assert invoke("run", "--suite", "vision_smoke") == 0
    assert "accuracy=1.000" in capsys.readouterr().out
    conn = db.connect(Path("harness.db"))
    run_id = db.latest_run(conn, "vision_smoke")["id"]
    conn.close()
    assert invoke("runs", "show", run_id[:12]) == 0
    assert run_id in capsys.readouterr().out


def test_run_unknown_suite_exits_two(project, capsys):
    assert invoke("run", "--suite", "nope_smoke") == 2
    assert "error:" in capsys.readouterr().out


def test_run_limit_zero_is_usage_error(project):
    assert invoke("run", "--suite", "vision_smoke", "--limit", "0") == 2


def test_gate_without_baseline_passes_absolute_only(ran_project, capsys):
    assert invoke("gate", "--suite", "vision_smoke") == 0
    out = capsys.readouterr().out
    assert "no baseline" in out
    assert "GATE PASSED" in out


def test_gate_pass_fail_error_exit_codes(ran_project, capsys):
    assert invoke("baseline", "promote", "latest", "--suite", "vision_smoke") == 0
    assert invoke("run", "--suite", "vision_smoke") == 0
    assert invoke("gate", "--suite", "vision_smoke") == 0
    assert "GATE PASSED" in capsys.readouterr().out

    # Manufacture a regression: brightness 3.0 saturates channels at 255, which
    # flips the dummy model's argmax (plain darkening is scale-invariant and won't).
    assert invoke("init-data", "--brightness", "3.0", "--n", "12",
                  "--mislabel-rate", "0") == 0
    assert invoke("run", "--suite", "vision_smoke") == 0
    assert invoke("gate", "--suite", "vision_smoke") == 1          # gate MAY exit 1
    out = capsys.readouterr().out
    assert "GATE FAILED" in out

    assert invoke("gate", "--suite", "no_such_suite") == 2         # error is exit 2
    # Decisions persisted + artifact written with the documented shape.
    conn = db.connect(Path("harness.db"))
    n_dec = conn.execute("SELECT COUNT(*) FROM gate_decisions").fetchone()[0]
    conn.close()
    assert n_dec == 2                     # pass + fail persisted; the error did not
    arts = sorted(Path("artifacts").glob("gate-*.json"))
    assert arts
    payload = json.loads(arts[-1].read_text())
    assert {"suite", "candidate_run", "baseline_run", "passed", "created_at",
            "bh_applied", "checks"} <= payload.keys()


def test_gate_requires_suite_or_all(project):
    invoke("init-db")
    assert invoke("gate") == 2


def test_gate_rejects_non_completed_candidate(ran_project):
    conn = db.connect(Path("harness.db"))
    run_id = db.create_run(conn, suite="vision_smoke", model_id="dummy_color_v1",
                           config_json="{}")
    db.finish_run(conn, run_id, "failed", 0.1)
    conn.close()
    # Regression: a crashed run's partial results must never green-light a release.
    assert invoke("gate", "--suite", "vision_smoke", "--candidate", run_id[:12]) == 2


def test_baseline_promote_rejects_failed_run(ran_project):
    conn = db.connect(Path("harness.db"))
    run_id = db.create_run(conn, suite="vision_smoke", model_id="dummy_color_v1",
                           config_json="{}")
    db.finish_run(conn, run_id, "failed", 0.1)
    conn.close()
    assert invoke("baseline", "promote", run_id[:12]) == 2


def test_baseline_export_verify_tamper_import(ran_project, capsys):
    assert invoke("baseline", "promote", "latest", "--suite", "vision_smoke") == 0
    out_path = Path("baselines/vision_smoke.json")
    assert invoke("baseline", "export", "--suite", "vision_smoke",
                  "-o", str(out_path)) == 0
    assert invoke("baseline", "verify", str(out_path)) == 0

    tampered = out_path.read_text().replace('"accuracy": 1.0', '"accuracy": 0.99')
    out_path.write_text(tampered)
    assert invoke("baseline", "verify", str(out_path)) == 2
    assert invoke("baseline", "import", str(out_path)) == 2
    assert "checksum mismatch" in capsys.readouterr().out


def test_baseline_rollback_lands_on_previous(ran_project, capsys):
    assert invoke("baseline", "promote", "latest", "--suite", "vision_smoke") == 0
    conn = db.connect(Path("harness.db"))
    first = db.get_baseline(conn, "vision_smoke", "dummy_color_v1")["run_id"]
    conn.close()
    assert invoke("run", "--suite", "vision_smoke") == 0
    assert invoke("baseline", "promote", "latest", "--suite", "vision_smoke") == 0
    assert invoke("baseline", "rollback", "--suite", "vision_smoke") == 0
    conn = db.connect(Path("harness.db"))
    assert db.get_baseline(conn, "vision_smoke", "dummy_color_v1")["run_id"] == first
    conn.close()
    assert invoke("baseline", "show", "--suite", "vision_smoke", "--history") == 0
    out = capsys.readouterr().out
    assert "rollback" in out


def test_baseline_rollback_without_history_exits_two(project):
    invoke("init-db")
    assert invoke("baseline", "rollback", "--suite", "vision_smoke") == 2


def test_events_listed_and_prefix_resolved(ran_project, capsys):
    assert invoke("events") == 0
    out = capsys.readouterr().out
    assert "run_started" in out and "run_finished" in out

    conn = db.connect(Path("harness.db"))
    run_id = db.latest_run(conn, "vision_smoke")["id"]
    conn.close()
    # Regression: --run must accept the 12-char ids the CLI itself displays.
    assert invoke("events", "--run", run_id[:12]) == 0
    assert "run_started" in capsys.readouterr().out


def test_report_run_and_trend_render(ran_project):
    assert invoke("report", "run", "latest", "--suite", "vision_smoke") == 0
    assert list(Path("artifacts").glob("report-*.html"))
    assert invoke("report", "trend", "--suite", "vision_smoke") == 0
    assert (Path("artifacts") / "trend-vision_smoke.html").exists()


def test_drift_runs_usage_and_missing_run_errors(ran_project):
    assert invoke("drift", "runs", "--suite", "vision_smoke",
                  "--reference", "latest", "--current", "latest") == 2  # same run
    assert invoke("drift", "runs", "--suite", "vision_smoke",
                  "--reference", "cafecafe", "--current", "latest") == 2


def test_init_logs_pipeline_roundtrip(project, capsys):
    assert invoke("init-db") == 0
    assert invoke("init-logs", "--files", "1", "--lines", "300",
                  "--malformed-rate", "0.03", "--seed", "5") == 0
    assert "300 lines" in capsys.readouterr().out

    assert invoke("pipeline", "ingest", "--workers", "1") == 0
    out = capsys.readouterr().out
    assert "processed=1" in out and "quarantine" in out
    assert invoke("pipeline", "ingest", "--workers", "1") == 0
    assert "skipped=1" in capsys.readouterr().out          # sha-manifest skip

    assert invoke("pipeline", "stats") == 0
    assert "model-a" in capsys.readouterr().out
    assert invoke("pipeline", "quarantine", "--limit", "5") == 0
    assert invoke("pipeline", "bench", "--workers", "2", "--repetitions", "1",
                  "--warmup", "0") == 0
    assert "speedup" in capsys.readouterr().out


def test_drift_transcripts_split_with_json_artifact(project, capsys):
    assert invoke("init-db") == 0
    assert invoke("init-logs", "--files", "1", "--lines", "400",
                  "--malformed-rate", "0", "--seed", "5", "--drift-file") == 0
    assert invoke("pipeline", "ingest", "--workers", "1") == 0
    capsys.readouterr()
    out_json = Path("artifacts/drift.json")
    assert invoke("drift", "transcripts", "--split", "2026-01-15T00:00:00+00:00",
                  "--json", str(out_json)) == 0
    assert "drift_psi_latency" in capsys.readouterr().out
    assert "drift_psi_latency" in json.loads(out_json.read_text())


def test_gate_multi_suite_applies_bh(ran_project, capsys):
    # A second vision suite = a 2-suite family -> the BH-adjusted path in gate_cmd.
    src = Path("configs/suites/vision_smoke.yaml")
    twin = src.read_text().replace("name: vision_smoke", "name: vision_twin")
    (Path("configs/suites") / "vision_twin.yaml").write_text(twin)

    for suite in ("vision_smoke", "vision_twin"):
        assert invoke("run", "--suite", suite) == 0
        assert invoke("baseline", "promote", "latest", "--suite", suite) == 0
        assert invoke("run", "--suite", suite) == 0
    capsys.readouterr()
    assert invoke("gate", "--suite", "vision_smoke", "--suite", "vision_twin") == 0
    assert "GATE PASSED" in capsys.readouterr().out
    # Rich wraps table text, so assert BH on the machine-readable artifacts.
    arts = [json.loads(p.read_text()) for p in Path("artifacts").glob("gate-*.json")]
    assert len(arts) == 2
    for payload in arts:
        assert payload["bh_applied"] is True
        regression = [c for c in payload["checks"]
                      if c["name"] == "accuracy_regression"][0]
        assert "BH-adjusted across 2 suites" in regression["detail"]
