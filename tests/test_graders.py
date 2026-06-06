import pytest

from harness.grading import GRADERS, grade
from harness.registry import RegistryError


def test_names():
    assert GRADERS.names() == ["contains", "exact", "json_subset", "numeric", "regex"]


@pytest.mark.parametrize("expected,actual,ok", [
    ("12", "12", True),
    ("12", "  12 ", True),
    ("Paris", "paris", True),
    ("paris", "Paris.", False),
    ("12", "13", False),
])
def test_exact(expected, actual, ok):
    assert grade(expected, actual, "exact") is ok


@pytest.mark.parametrize("expected,actual,ok", [
    ("jupiter", "The largest planet is Jupiter.", True),
    ("carbon dioxide", "Plants absorb Carbon  Dioxide during photosynthesis", True),
    ("saturn", "The largest planet is Jupiter.", False),
])
def test_contains(expected, actual, ok):
    assert grade(expected, actual, "contains") is ok


@pytest.mark.parametrize("expected,actual,ok", [
    ("^au$", "Au", True),
    ("^au$", " au \n", True),          # raw text is stripped before matching
    ("^au$", "gold (Au)", False),
    ("^366$", "366", True),
])
def test_regex(expected, actual, ok):
    assert grade(expected, actual, "regex") is ok


@pytest.mark.parametrize("expected,actual,ok", [
    ("30", "30.0000001", True),        # rel_tol
    ("30", "The answer is 30.", True), # first number extracted
    ("30", "31", False),
    ("30", "no numbers here", False),
    ("-4.5", "-4.5", True),
])
def test_numeric(expected, actual, ok):
    assert grade(expected, actual, "numeric") is ok


@pytest.mark.parametrize("expected,actual,ok", [
    ('{"status": "ok"}', '{"status": "ok", "code": 200}', True),
    ('{"a": {"b": 1}}', '{"a": {"b": 1, "c": 2}, "d": 3}', True),   # nested subset
    ('{"a": [1]}', '{"a": [2, 1]}', True),                          # list element subset
    ('{"status": "ok"}', '{"status": "fail"}', False),
    ('{"status": "ok"}', 'not json at all', False),
])
def test_json_subset(expected, actual, ok):
    assert grade(expected, actual, "json_subset") is ok


def test_unknown_mode_raises():
    with pytest.raises(RegistryError, match="unknown grader"):
        grade("x", "y", "fuzzy")
