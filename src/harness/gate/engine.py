"""Gate evaluation + multi-suite Benjamini–Hochberg correction.
BH corrects ONE family only — the accuracy_regression raw p-values across suites;
folding heterogeneous tests into one family would muddy FDR semantics."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass, field

from .. import db
from ..config import SuiteConfig
from .checks import CHECKS, GateCheck, GateContext
from .policy import GatePolicy, load_policy
from .stats import benjamini_hochberg


@dataclass
class GateReport:
    suite: str
    candidate_run: str
    baseline_run: str | None
    checks: list[GateCheck] = field(default_factory=list)
    created_at: str = ""
    bh_applied: bool = False

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks if not c.informational)

    def to_json(self) -> str:
        return json.dumps({"suite": self.suite, "candidate_run": self.candidate_run,
                           "baseline_run": self.baseline_run, "passed": self.passed,
                           "created_at": self.created_at, "bh_applied": self.bh_applied,
                           "checks": [asdict(c) for c in self.checks]}, indent=2)


def evaluate_gate(conn: sqlite3.Connection, *, suite_cfg: SuiteConfig,
                  candidate_run: str, baseline_run: str | None,
                  policy: GatePolicy | None = None) -> GateReport:
    policy = policy or load_policy(suite_cfg)
    ctx = GateContext(conn, suite_cfg.name, suite_cfg.thresholds,
                      candidate_run, baseline_run)
    rep = GateReport(suite=suite_cfg.name, candidate_run=candidate_run,
                     baseline_run=baseline_run, created_at=db.utcnow())
    for spec in policy.checks:
        check = CHECKS.get(spec.name)(ctx, spec.params)
        if spec.informational and not check.informational:
            check = GateCheck(check.name, check.passed, check.value, check.threshold,
                              check.detail + " [demoted to informational by policy]",
                              informational=True, extra=check.extra)
        rep.checks.append(check)
    return rep


def apply_benjamini_hochberg(reports: list[GateReport], alpha: float) -> None:
    """A suite's regression check fails post-BH iff drop > 0 AND its p is BH-rejected.
    The drop > 0 conjunct is load-bearing: an improving suite can never fail on BH."""
    targets: list[tuple[GateReport, int]] = []
    pvals: list[float] = []
    for rep in reports:
        for i, c in enumerate(rep.checks):
            # Informational (incl. policy-demoted) checks stay OUT of the family:
            # their p-values would change m and the step-up thresholds, silently
            # deciding OTHER suites' verdicts.
            if (c.name == "accuracy_regression" and "raw_p" in c.extra
                    and not c.informational):
                targets.append((rep, i))
                pvals.append(float(c.extra["raw_p"]))
    if len(pvals) < 2:
        return                                          # nothing to correct
    rejected = benjamini_hochberg(pvals, alpha)
    for (rep, i), rej in zip(targets, rejected, strict=True):
        c = rep.checks[i]
        failed = c.extra.get("drop", 0.0) > 0 and rej
        rep.checks[i] = GateCheck(c.name, not failed, c.value, c.threshold,
                                  c.detail + f" [BH-adjusted across {len(pvals)} suites: "
                                  f"{'rejected' if rej else 'not rejected'}]",
                                  informational=c.informational, extra=c.extra)
        rep.bh_applied = True
