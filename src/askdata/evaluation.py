"""Deterministic result grader for AskData Local evaluation questions."""

from __future__ import annotations

import math
from typing import Any


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _canonical_key(value: Any) -> Any:
    if value is None:
        return ("null", "")
    if isinstance(value, bool):
        return ("bool", str(value))
    if _is_number(value):
        return ("number", round(float(value), 4))
    return ("text", str(value).strip())


def _cells_equal(expected: Any, actual: Any) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if _is_number(expected) and _is_number(actual):
        return math.isclose(float(expected), float(actual), rel_tol=1e-4, abs_tol=0.02)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip() == actual.strip()
    return expected == actual


def results_equal(expected: dict[str, Any], actual: dict[str, Any], *, ordered: bool = False) -> bool:
    """Compare result rows, ignoring column aliases and optionally row order."""
    expected_rows = [list(row) for row in expected.get("rows", [])]
    actual_rows = [list(row) for row in actual.get("rows", [])]
    if len(expected_rows) != len(actual_rows):
        return False
    if any(len(row) != len(actual_rows[0]) for row in actual_rows) if actual_rows else False:
        return False
    if len(expected_rows) and len(expected_rows[0]) != len(actual_rows[0]):
        return False
    if not ordered:
        expected_rows = sorted(expected_rows, key=lambda row: tuple(_canonical_key(value) for value in row))
        actual_rows = sorted(actual_rows, key=lambda row: tuple(_canonical_key(value) for value in row))
    for expected_row, actual_row in zip(expected_rows, actual_rows, strict=True):
        if not all(_cells_equal(e, a) for e, a in zip(expected_row, actual_row, strict=True)):
            return False
    return True
