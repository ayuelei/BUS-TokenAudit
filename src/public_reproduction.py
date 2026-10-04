from __future__ import annotations

import math
from typing import Any


def numeric_fields(value: Any, path: str = "") -> dict[str, float | int | bool]:
    """Select numeric/Boolean leaves, excluding provenance strings."""
    if isinstance(value, (int, float, bool)):
        return {path: value}
    output: dict[str, float | int | bool] = {}
    if isinstance(value, dict):
        for key, child in value.items():
            output.update(numeric_fields(child, f"{path}/{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            output.update(numeric_fields(child, f"{path}/{index}"))
    return output


def compare_numeric_results(expected: Any, actual: Any, tolerance: float = 1e-10) -> dict[str, Any]:
    first, second = numeric_fields(expected), numeric_fields(actual)
    if first.keys() != second.keys():
        raise ValueError(f"numeric field mismatch: {sorted(first.keys() ^ second.keys())[:8]}")
    maximum = 0.0
    matching_nan = 0
    for path, left in first.items():
        right = second[path]
        if isinstance(left, bool) or isinstance(right, bool):
            if type(left) is not type(right) or left != right:
                raise ValueError(f"Boolean mismatch at {path}")
            continue
        # At 100% coverage there are no rejected cases; their error rate is
        # undefined in the frozen output. Match this explicitly, never to zero.
        if math.isnan(float(left)) and math.isnan(float(right)):
            matching_nan += 1
            continue
        if not math.isfinite(float(left)) or not math.isfinite(float(right)):
            raise ValueError(f"nonfinite result at {path}")
        difference = abs(float(left) - float(right))
        maximum = max(maximum, difference)
        if difference > tolerance:
            raise ValueError(f"numeric mismatch at {path}: {left} versus {right}")
    return {"fields_checked": len(first), "matching_undefined_nan_fields": matching_nan,
            "maximum_absolute_difference": maximum,
            "absolute_tolerance": tolerance, "passed": True}
