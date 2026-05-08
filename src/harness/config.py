"""Typed config loading. WHY: every command resolves config identically, so a bad
YAML fails fast with a readable Pydantic error instead of deep inside a run."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError

from .errors import ConfigError


class ModelConfig(BaseModel):
    adapter: Literal["dummy_color", "onnx"]
    model_id: str
    onnx_path: Path | None = None
    input_size: tuple[int, int] = (224, 224)   # Pydantic v2 coerces YAML list -> tuple
    labels_path: Path | None = None


class DatasetConfig(BaseModel):
    images_dir: Path
    labels_csv: Path


class Thresholds(BaseModel):
    min_accuracy: float = 0.90
    max_accuracy_drop: float = 0.02
    alpha: float = 0.05
    max_psi: float = 0.25


class SuiteConfig(BaseModel):
    name: str
    kind: Literal["vision"]        # Phase 2 widens this to Literal["vision", "llm"]
    model: ModelConfig
    dataset: DatasetConfig
    repeats: int = Field(default=1, ge=1)
    thresholds: Thresholds = Thresholds()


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
        return HarnessConfig(**_read_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"Invalid harness config {path}:\n{exc}") from exc


def load_suite(cfg: HarnessConfig, suite_name: str) -> SuiteConfig:
    path = cfg.suites_dir / f"{suite_name}.yaml"
    try:
        return SuiteConfig(**_read_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"Invalid suite config {path}:\n{exc}") from exc
