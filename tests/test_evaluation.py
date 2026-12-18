from __future__ import annotations

import pytest

from askdata.evaluation import results_equal


@pytest.mark.parametrize(
    "expected,actual,ordered,should_match",
    [
        ({"rows": [["a", 1], ["b", 2]]}, {"rows": [["b", 2.0], ["a", 1.0]]}, False, True),
        ({"rows": [["a", 1], ["b", 2]]}, {"rows": [["b", 2.0], ["a", 1.0]]}, True, False),
        ({"rows": [["x", 10.0]]}, {"rows": [["x", 10.01]]}, True, True),
        ({"rows": [["x", 10.0]]}, {"rows": [["x", 10.05]]}, True, False),
        ({"rows": [[" x ", "A"]]}, {"rows": [["x", "A"]]}, True, True),
        ({"rows": [[None, 1]]}, {"rows": [[None, 1.0]]}, True, True),
        ({"rows": [[1, 2]]}, {"rows": [[1, 2], [3, 4]]}, False, False),
        ({"rows": [[1, 2]]}, {"rows": [[1]]}, True, False),
        ({"rows": []}, {"rows": []}, True, True),
    ],
)
def test_results_equal_cases(expected, actual, ordered, should_match):
    assert results_equal(expected, actual, ordered=ordered) is should_match
