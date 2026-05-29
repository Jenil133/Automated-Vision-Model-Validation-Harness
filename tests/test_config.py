import pytest

from harness.config import load_harness_config, load_suite
from harness.errors import ConfigError


def test_load_vision_smoke(project):
    cfg = load_harness_config()
    suite = load_suite(cfg, "vision_smoke")
    assert suite.name == "vision_smoke"
    assert suite.kind == "vision"
    assert suite.model.adapter == "dummy_color"
    assert suite.model.model_id == "dummy_color_v1"


def test_missing_suite_raises(project):
    cfg = load_harness_config()
    with pytest.raises(ConfigError):
        load_suite(cfg, "nope")


def test_repeats_zero_raises(project):
    cfg = load_harness_config()
    path = project / "configs" / "suites" / "vision_smoke.yaml"
    path.write_text(path.read_text().replace("repeats: 1", "repeats: 0"))
    with pytest.raises(ConfigError):
        load_suite(cfg, "vision_smoke")


def test_non_mapping_yaml_raises(project):
    cfg = load_harness_config()
    (project / "configs" / "suites" / "broken.yaml").write_text("- just\n- a\n- list\n")
    with pytest.raises(ConfigError):
        load_suite(cfg, "broken")
