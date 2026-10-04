from __future__ import annotations

import pytest

from src.public_reproduction import compare_numeric_results


def test_numeric_comparison_ignores_only_provenance_strings() -> None:
    assert compare_numeric_results({"p": [0.1, 2], "source": "old"},
                                   {"p": [0.1, 2], "source": "new"})["fields_checked"] == 2


def test_numeric_drift_and_missing_fields_are_rejected() -> None:
    with pytest.raises(ValueError, match="numeric mismatch"):
        compare_numeric_results({"auc": 0.5}, {"auc": 0.6})
    with pytest.raises(ValueError, match="field mismatch"):
        compare_numeric_results({"auc": 0.5}, {})
    with pytest.raises(ValueError, match="Boolean mismatch"):
        compare_numeric_results({"go": True}, {"go": 1})


def test_only_matching_undefined_error_rates_are_accepted() -> None:
    result = compare_numeric_results({"rate": float("nan")}, {"rate": float("nan")})
    assert result["matching_undefined_nan_fields"] == 1
    with pytest.raises(ValueError, match="nonfinite"):
        compare_numeric_results({"rate": float("nan")}, {"rate": 0.0})
