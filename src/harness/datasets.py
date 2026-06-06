from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import DatasetConfig
from .errors import DatasetError
from .grading import GRADERS


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path
    label: str


@dataclass(frozen=True)
class PromptSample:
    id: str
    prompt: str
    expected: str
    match: str


def load_image_dataset(ds: DatasetConfig) -> list[Sample]:
    """Validate everything up front. WHY: fail before inference starts, not on sample 4000."""
    if ds.images_dir is None or ds.labels_csv is None:
        raise DatasetError("vision dataset requires images_dir and labels_csv")
    if not ds.labels_csv.exists():
        raise DatasetError(f"labels_csv not found: {ds.labels_csv} (run `harness init-data`?)")
    with ds.labels_csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"sample_id", "filename", "label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise DatasetError(f"labels_csv must have columns {sorted(required)}")
        samples, seen = [], set()
        for i, row in enumerate(reader, start=2):
            # DictReader fills missing trailing fields with None — a short row must
            # fail as a DatasetError with a line number, not an AttributeError.
            sid = (row.get("sample_id") or "").strip()
            if not sid or sid in seen:
                raise DatasetError(f"{ds.labels_csv}:{i}: empty or duplicate sample_id {sid!r}")
            seen.add(sid)
            fname = (row.get("filename") or "").strip()
            label = (row.get("label") or "").strip().lower()
            if not fname or not label:
                raise DatasetError(f"{ds.labels_csv}:{i}: missing filename or label")
            img = ds.images_dir / fname
            if not img.exists():
                raise DatasetError(f"{ds.labels_csv}:{i}: image not found: {img}")
            samples.append(Sample(sid, img, label))
    if not samples:
        raise DatasetError(f"No samples in {ds.labels_csv}")
    return samples


def load_prompt_dataset(ds: DatasetConfig) -> list[PromptSample]:
    """JSONL prompt loader, validated per line BEFORE any API call. Legal `match`
    modes come from the grader registry — a newly registered grader is
    automatically a legal mode, no loader change needed."""
    if ds.prompts_jsonl is None:
        raise DatasetError("llm dataset requires prompts_jsonl")
    path = ds.prompts_jsonl
    if not path.exists():
        raise DatasetError(f"prompts_jsonl not found: {path}")
    modes = set(GRADERS.names())
    samples: list[PromptSample] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{i}: invalid JSON: {exc}") from exc
            if not isinstance(obj, dict):
                raise DatasetError(f"{path}:{i}: line must be a JSON object")
            for key in ("id", "prompt", "expected", "match"):
                if not isinstance(obj.get(key), str) or not obj[key].strip():
                    raise DatasetError(f"{path}:{i}: missing or empty field {key!r}")
            pid, match, expected = obj["id"], obj["match"], obj["expected"]
            if pid in seen:
                raise DatasetError(f"{path}:{i}: duplicate id {pid!r}")
            if "#r" in pid:
                # The runner appends '#rK' to build per-repeat sample_ids and strips
                # it back off to group consistency votes; an id containing the
                # delimiter would silently merge distinct prompts into one group.
                raise DatasetError(f"{path}:{i}: id must not contain '#r': {pid!r}")
            seen.add(pid)
            if match not in modes:
                raise DatasetError(f"{path}:{i}: unknown match mode {match!r}; "
                                   f"available: {sorted(modes)}")
            if match == "regex":
                try:
                    re.compile(expected)
                except re.error as exc:
                    raise DatasetError(f"{path}:{i}: invalid regex: {exc}") from exc
            if match == "numeric":
                try:
                    float(expected)
                except ValueError as exc:
                    raise DatasetError(f"{path}:{i}: numeric expected must parse "
                                       f"as float: {expected!r}") from exc
            samples.append(PromptSample(pid, obj["prompt"], expected, match))
    if not samples:
        raise DatasetError(f"No prompts in {path}")
    return samples
