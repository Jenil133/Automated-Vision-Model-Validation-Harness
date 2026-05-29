import pytest

from harness.config import DatasetConfig
from harness.datasets import load_image_dataset
from harness.errors import DatasetError


def _ds(project):
    return DatasetConfig(images_dir=project / "data" / "samples" / "images",
                         labels_csv=project / "data" / "samples" / "labels.csv")


def test_loads_all_samples(project):
    samples = load_image_dataset(_ds(project))
    assert len(samples) == 12
    assert all(s.label in {"red", "green", "blue"} for s in samples)


def test_missing_image_raises(project):
    (project / "data" / "samples" / "images" / "s0003.png").unlink()
    with pytest.raises(DatasetError):
        load_image_dataset(_ds(project))


def test_duplicate_sample_id_raises(project):
    csv_path = project / "data" / "samples" / "labels.csv"
    lines = csv_path.read_text().splitlines()
    lines.append(lines[1])          # duplicate the first data row
    csv_path.write_text("\n".join(lines) + "\n")
    with pytest.raises(DatasetError):
        load_image_dataset(_ds(project))


def test_short_row_raises_dataset_error(project):
    csv_path = project / "data" / "samples" / "labels.csv"
    csv_path.write_text(csv_path.read_text() + "s9999\n")   # row missing filename+label
    with pytest.raises(DatasetError):
        load_image_dataset(_ds(project))
