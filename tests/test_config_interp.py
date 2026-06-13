import pytest

from harness.config import interpolate_env, load_harness_config, load_suite
from harness.errors import ConfigError


def test_set_var_is_resolved(monkeypatch):
    monkeypatch.setenv("MY_VAR", "hello")
    assert interpolate_env({"k": "${MY_VAR}/x"}) == {"k": "hello/x"}


def test_default_used_when_unset(monkeypatch):
    monkeypatch.delenv("MY_VAR", raising=False)
    assert interpolate_env("${MY_VAR:-fallback}") == "fallback"


def test_set_var_beats_default(monkeypatch):
    monkeypatch.setenv("MY_VAR", "real")
    assert interpolate_env("${MY_VAR:-fallback}") == "real"


def test_missing_var_names_var_and_path(monkeypatch):
    monkeypatch.delenv("NOPE_VAR", raising=False)
    with pytest.raises(ConfigError, match=r"root\.model\.base_url.*NOPE_VAR"):
        interpolate_env({"model": {"base_url": "${NOPE_VAR}"}})


def test_lists_and_non_strings_pass_through(monkeypatch):
    monkeypatch.setenv("V", "9")
    assert interpolate_env({"a": [1, "${V}", None]}) == {"a": [1, "9", None]}


def test_llm_suite_loads_with_env(project, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1234/v1")
    cfg = load_harness_config()
    sc = load_suite(cfg, "llm_smoke")
    assert sc.kind == "llm"
    assert sc.model.base_url == "http://localhost:1234/v1"


def test_llm_suite_default_base_url(project, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    cfg = load_harness_config()
    sc = load_suite(cfg, "llm_smoke")
    assert sc.model.base_url == "https://api.openai.com/v1"
