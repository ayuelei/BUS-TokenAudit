from __future__ import annotations

import numpy as np

from src.bus_faithbench import (
    adapt_breast_row,
    binary_metrics,
    deletion_eligible,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)


def test_adapt_breast_row_preserves_paths_and_label() -> None:
    row = {
        "case_id": "case007",
        "image_path": "/tmp/image.png",
        "mask_path": "/tmp/mask.png",
        "malignancy": "1",
    }
    result = adapt_breast_row(row)
    assert result["key"] == "case007"
    assert result["patient_id"] == "BrEaST@case007"
    assert result["label"] == "1"
    assert result["image_path"] == row["image_path"]


def test_deletion_eligibility_uses_all_three_conditions() -> None:
    eligible = {
        "dilated_fraction": 0.05,
        "maximum_extent": 0.30,
        "control_placeable": True,
    }
    assert deletion_eligible(eligible)
    assert not deletion_eligible(eligible | {"dilated_fraction": 0.051})
    assert not deletion_eligible(eligible | {"maximum_extent": 0.301})
    assert not deletion_eligible(eligible | {"control_placeable": False})


def test_intervention_metrics_require_key_alignment() -> None:
    original = [
        {"key": "a", "label": 0, "probability": 0.1},
        {"key": "b", "label": 1, "probability": 0.8},
    ]
    changed = [
        {"key": "a", "label": 0, "probability": 0.3},
        {"key": "b", "label": 1, "probability": 0.4},
    ]
    result = intervention_metrics(original, changed)
    assert np.isclose(result["mean_absolute_probability_change"], 0.3)
    assert np.isclose(result["mean_signed_probability_change"], -0.1)
    assert np.isclose(result["label_flip_rate"], 0.5)


def test_binary_metrics_and_stratified_interval() -> None:
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert metrics["auroc"] == 1.0
    interval = stratified_bootstrap_mean_interval(
        np.asarray([0.1, 0.2, 0.3, 0.4]),
        np.asarray([0, 0, 1, 1]),
        resamples=100,
        seed=42,
    )
    assert interval[0] <= 0.25 <= interval[1]
