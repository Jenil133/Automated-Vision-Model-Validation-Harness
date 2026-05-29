import numpy as np
import pytest
from PIL import Image

from harness.metrics.accuracy import accuracy
from harness.models.dummy_color import DummyColorModel


def test_accuracy_basic():
    assert accuracy([1, 1, 0]) == pytest.approx(2 / 3)


def test_accuracy_excludes_errored():
    assert accuracy([1, 1, 0, None]) == pytest.approx(2 / 3)


def test_accuracy_empty_grades():
    assert accuracy([None]) == 0.0
    assert accuracy([]) == 0.0


def test_dummy_color_predicts_red(tmp_path):
    arr = np.zeros((2, 2, 3), dtype=np.uint8)
    arr[:, :, 0] = 255                       # solid red
    path = tmp_path / "red.png"
    Image.fromarray(arr, mode="RGB").save(path)
    pred = DummyColorModel().predict(path)
    assert pred.label == "red"
    assert 0.0 < pred.score <= 1.0
