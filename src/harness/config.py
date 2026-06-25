"""Typed config loading. WHY: every command resolves config identically, so a bad
YAML fails fast with a readable Pydantic error instead of deep inside a run.
Phase 2 adds ${ENV_VAR} interpolation and the `llm` suite kind."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from .errors import ConfigError

_ENV_RE = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


def interpolate_env(obj: Any, path: str = "root") -> Any:
    """Recursively resolve ${VAR} and ${VAR:-default} in strings loaded from YAML.
    Missing var without default -> ConfigError naming the variable and the key path."""
    if isinstance(obj, dict):
        return {k: interpolate_env(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [interpolate_env(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, str):
        def sub(m: re.Match) -> str:
            var, default = m.group(1), m.group(2)
            val = os.environ.get(var, default)
            if val is None:
                raise ConfigError(f"{path}: environment variable {var} is not set "
                                  f"and no default given")
            return val
        return _ENV_RE.sub(sub, obj)
    return obj


class ModelConfig(BaseModel):
    adapter: str                              # validated against registries per kind below
    model_id: str
    # --- vision (onnx) ---
    onnx_path: Path | None = None
    input_size: tuple[int, int] = (224, 224)  # Pydantic v2 coerces YAML list -> tuple
    labels_path: Path | None = None
    # --- llm ---
    base_url: str | None = None               # already env-interpolated at load
    temperature: float = 0.0
    max_tokens: int = Field(default=64, ge=1)
    timeout_s: float = Field(default=30.0, gt=0)


class DatasetConfig(BaseModel):
    images_dir: Path | None = None
    labels_csv: Path | None = None
    prompts_jsonl: Path | None = None


class Thresholds(BaseModel):
    min_accuracy: float = 0.90
    max_accuracy_drop: float = 0.02
    alpha: float = 0.05
    max_psi: float = 0.25
    min_consistency: float | None = None      # consumed by the Phase 3 gate


class SuiteConfig(BaseModel):
    name: str
    kind: Literal["vision", "llm"]
    model: ModelConfig
    dataset: DatasetConfig
    repeats: int = Field(default=1, ge=1)
    concurrency: int = Field(default=8, ge=1)
    rate_limit_rps: float | None = Field(default=None, gt=0)
    cache: bool = True
    thresholds: Thresholds = Thresholds()
    gate: dict | None = None    # raw dict; parsed by gate.policy so config stays a leaf

    @model_validator(mode="after")
    def _check_kind(self) -> SuiteConfig:
        from .models import VISION_ADAPTERS  # local import: config stays a leaf
        if self.kind == "vision":
            if self.dataset.images_dir is None or self.dataset.labels_csv is None:
                raise ValueError("vision suites require dataset.images_dir and dataset.labels_csv")
            if self.model.adapter not in VISION_ADAPTERS.names():
                raise ValueError(f"unknown vision adapter {self.model.adapter!r}; "
                                 f"available: {VISION_ADAPTERS.names()}")
        else:
            if self.dataset.prompts_jsonl is None:
                raise ValueError("llm suites require dataset.prompts_jsonl")
            if self.model.adapter != "openai_compat":
                raise ValueError("llm suites require adapter 'openai_compat'")
        return self


class HarnessConfig(BaseModel):
    db_path: Path = Path("harness.db")
    artifacts_dir: Path = Path("artifacts")
    suites_dir: Path = Path("configs/suites")


def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"Top-level YAML in {path} must be a mapping, got {type(data).__name__}")
    return data


def load_harness_config(path: Path = Path("configs/default.yaml")) -> HarnessConfig:
    try:
        return HarnessConfig(**interpolate_env(_read_yaml(path), str(path)))
    except ValidationError as exc:
        raise ConfigError(f"Invalid harness config {path}:\n{exc}") from exc


def load_suite(cfg: HarnessConfig, suite_name: str) -> SuiteConfig:
    path = cfg.suites_dir / f"{suite_name}.yaml"
    try:
        return SuiteConfig(**interpolate_env(_read_yaml(path), str(path)))
    except ValidationError as exc:
        raise ConfigError(f"Invalid suite config {path}:\n{exc}") from exc
