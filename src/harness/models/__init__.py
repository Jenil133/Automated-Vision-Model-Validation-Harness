from ..registry import Registry
from .base import Prediction, VisionModel

# Factories: (ModelConfig) -> VisionModel. Defined BEFORE the adapter imports below —
# that ordering is load-bearing (adapters import this registry at module bottom).
VISION_ADAPTERS: Registry = Registry("vision adapter")

from . import dummy_color, onnx_vision  # noqa: E402,F401  side-effect registration
