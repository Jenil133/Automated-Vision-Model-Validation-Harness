"""Built-in graders. Normalization asymmetry is intentional: exact/contains grade
normalized text; regex matches raw stripped text (regexes may target punctuation
normalize() destroys); numeric extracts the FIRST number from the answer."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from . import GRADERS


def normalize(text: str) -> str:
    return " ".join(text.strip().casefold().split())


@GRADERS.register("exact")
def _exact(expected: str, actual: str) -> bool:
    return normalize(actual) == normalize(expected)


@GRADERS.register("contains")
def _contains(expected: str, actual: str) -> bool:
    return normalize(expected) in normalize(actual)


@GRADERS.register("regex")
def _regex(expected: str, actual: str) -> bool:
    return re.search(expected, actual.strip(), flags=re.IGNORECASE) is not None


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


@GRADERS.register("numeric")
def _numeric(expected: str, actual: str) -> bool:
    m = _NUM_RE.search(actual)
    if m is None:
        return False
    return math.isclose(float(m.group()), float(expected), rel_tol=1e-6, abs_tol=1e-9)


def _is_subset(exp: Any, act: Any) -> bool:
    if isinstance(exp, dict):
        return isinstance(act, dict) and all(k in act and _is_subset(v, act[k])
                                             for k, v in exp.items())
    if isinstance(exp, list):
        return isinstance(act, list) and all(any(_is_subset(e, a) for a in act) for e in exp)
    return exp == act


@GRADERS.register("json_subset")
def _json_subset(expected: str, actual: str) -> bool:
    try:
        return _is_subset(json.loads(expected), json.loads(actual.strip()))
    except (json.JSONDecodeError, ValueError):
        return False
