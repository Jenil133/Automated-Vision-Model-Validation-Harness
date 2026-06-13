from pathlib import Path

import pytest

from harness.sampledata import generate_dataset


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """Chdir into an empty project with configs copied in and a tiny dataset generated."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "suites").mkdir(parents=True)
    src = Path(__file__).resolve().parents[1] / "configs"
    (tmp_path / "configs" / "default.yaml").write_text((src / "default.yaml").read_text())
    (tmp_path / "configs" / "suites" / "vision_smoke.yaml").write_text(
        (src / "suites" / "vision_smoke.yaml").read_text())
    (tmp_path / "configs" / "suites" / "llm_smoke.yaml").write_text(
        (src / "suites" / "llm_smoke.yaml").read_text())
    (tmp_path / "data" / "prompts").mkdir(parents=True)
    (tmp_path / "data" / "prompts" / "llm_smoke.jsonl").write_text(
        (src.parent / "data" / "prompts" / "llm_smoke.jsonl").read_text())
    generate_dataset(tmp_path / "data" / "samples", n=12, mislabel_rate=0.0, seed=7)
    return tmp_path
