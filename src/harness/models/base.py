from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Prediction:
    label: str          # predicted class label, lower-case
    score: float        # confidence in [0, 1]
    raw: dict           # adapter-specific detail kept for audit (stored as raw_json)


class VisionModel(Protocol):
    model_id: str

    def predict(self, image_path: Path) -> Prediction: ...
