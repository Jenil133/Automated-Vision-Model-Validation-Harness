from __future__ import annotations

from collections.abc import Iterable


def accuracy(correct_flags: Iterable[int | None]) -> float:
    """Fraction correct over *graded* samples; None (errored) samples are excluded
    from the denominator — they are surfaced separately as n_errors."""
    graded = [c for c in correct_flags if c is not None]
    if not graded:
        return 0.0
    return sum(graded) / len(graded)
