"""Declarative gate policies: explicit `gate:` YAML block, else synthesized from the
suite's thresholds so every committed Phase 1/2 YAML keeps gating without edits."""
from __future__ import annotations

from pydantic import BaseModel, Field, ValidationError, field_validator

from ..config import SuiteConfig, Thresholds
from ..errors import ConfigError
from .checks import CHECKS


class CheckSpec(BaseModel):
    name: str
    params: dict = Field(default_factory=dict)
    informational: bool = False           # force-demote any check to informational

    @field_validator("name")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in CHECKS.names():
            raise ValueError(f"unknown gate check {v!r}; available: {CHECKS.names()}")
        return v


class GatePolicy(BaseModel):
    checks: list[CheckSpec] = Field(min_length=1)


def default_policy(thresholds: Thresholds) -> GatePolicy:
    specs = [CheckSpec(name="min_accuracy"),
             CheckSpec(name="accuracy_regression"),
             CheckSpec(name="max_accuracy_drop"),
             CheckSpec(name="score_psi"),
             CheckSpec(name="latency_regression")]
    if thresholds.min_consistency is not None:
        specs.append(CheckSpec(name="min_consistency"))
    specs.append(CheckSpec(name="bootstrap_ci", informational=True))
    return GatePolicy(checks=specs)


def load_policy(suite: SuiteConfig) -> GatePolicy:
    if suite.gate is None:
        return default_policy(suite.thresholds)
    try:
        return GatePolicy.model_validate(suite.gate)
    except ValidationError as exc:
        raise ConfigError(f"suite {suite.name!r}: invalid gate policy: {exc}") from exc
