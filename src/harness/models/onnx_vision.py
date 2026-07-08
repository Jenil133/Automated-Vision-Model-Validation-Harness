from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from ..config import ModelConfig
from ..errors import ModelError
from .base import Prediction

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class OnnxVisionModel:
    """Generic single-input image classifier over ONNX Runtime (CPU).
    ⚠️ verify: preprocessing below assumes an ImageNet-style classifier taking
    NCHW float32 with ImageNet mean/std. Exported models vary — confirm against
    the specific .onnx you point the config at."""

    def __init__(self, cfg: ModelConfig):
        if cfg.onnx_path is None or not cfg.onnx_path.exists():
            raise ModelError(f"onnx_path missing or not found: {cfg.onnx_path}")
        if cfg.labels_path is None or not cfg.labels_path.exists():
            raise ModelError(f"labels_path missing or not found: {cfg.labels_path}")
        self.model_id = cfg.model_id
        self.input_size = cfg.input_size
        self.labels = [ln.strip().lower() for ln in
                       cfg.labels_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.session = ort.InferenceSession(str(cfg.onnx_path),
                                            providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name  # never hardcode input names

    def _preprocess(self, image_path: Path) -> np.ndarray:
        img = Image.open(image_path).convert("RGB").resize(self.input_size)
        x = np.asarray(img, dtype=np.float32) / 255.0
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
        return x.transpose(2, 0, 1)[np.newaxis, ...]          # HWC -> NCHW, add batch

    def predict(self, image_path: Path) -> Prediction:
        logits = self.session.run(None, {self.input_name: self._preprocess(image_path)})[0][0]
        e = np.exp(logits - logits.max())                     # stable softmax
        probs = e / e.sum()
        idx = int(probs.argmax())
        if idx >= len(self.labels):
            raise ModelError(f"model produced class index {idx} but labels file has "
                             f"{len(self.labels)} entries")
        return Prediction(self.labels[idx], float(probs[idx]), {"top_index": idx})


from . import VISION_ADAPTERS  # noqa: E402  (defined before this module is imported)


@VISION_ADAPTERS.register("onnx")
def _build_onnx(mc: ModelConfig) -> OnnxVisionModel:
    return OnnxVisionModel(mc)
