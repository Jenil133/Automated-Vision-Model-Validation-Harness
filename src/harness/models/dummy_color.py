from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ..config import ModelConfig
from .base import Prediction


class DummyColorModel:
    """Classify by argmax of mean RGB channel.
    WHY: a real end-to-end path with zero downloads, so tests and CI never
    depend on network access or model weights."""
    LABELS = ("red", "green", "blue")
    model_id = "dummy_color_v1"

    def predict(self, image_path: Path) -> Prediction:
        img = Image.open(image_path).convert("RGB")   # convert: PNGs may be RGBA/P
        arr = np.asarray(img, dtype=np.float64).reshape(-1, 3)
        means = arr.mean(axis=0)
        idx = int(means.argmax())
        total = float(means.sum())
        score = float(means[idx] / total) if total > 0 else 0.0   # channel share in (0,1]
        return Prediction(self.LABELS[idx], score, {"channel_means": means.tolist()})


from . import VISION_ADAPTERS  # noqa: E402  (defined before this module is imported)


@VISION_ADAPTERS.register("dummy_color")
def _build_dummy(mc: ModelConfig) -> DummyColorModel:
    return DummyColorModel()
