from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from .config import DatasetConfig
from .errors import DatasetError


@dataclass(frozen=True)
class Sample:
    sample_id: str
    path: Path
    label: str


def load_image_dataset(ds: DatasetConfig) -> list[Sample]:
    """Validate everything up front. WHY: fail before inference starts, not on sample 4000."""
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
