from __future__ import annotations

import numpy as np

from src.token_spatial_analysis import (
    ensemble_predictions,
    patient_cluster_interval,
    variant_summary,
)


def test_ensemble_predictions_averages_conditions() -> None:
    first = [
        {"key": "a", "patient_id": "p", "label": 0, "probabilities": {"original": 0.2}}
    ]
    second = [
        {"key": "a", "patient_id": "p", "label": 0, "probabilities": {"original": 0.4}}
    ]
    assert np.isclose(
        ensemble_predictions([first, second])[0]["probabilities"]["original"], 0.3
    )


def test_patient_bootstrap_keeps_patient_clusters() -> None:
    result = patient_cluster_interval(
        np.asarray([1.0, 1.0, 3.0]),
        np.asarray(["a", "a", "b"]),
        resamples=100,
        seed=1,
    )
    assert result["images"] == 3
    assert result["patients"] == 2
    assert result["mean"] == 5.0 / 3.0


def test_variant_summary_uses_median_of_four_controls() -> None:
    rows = []
    for index in range(4):
        rows.append(
            {
                "key": str(index),
                "patient_id": str(index),
                "label": index % 2,
                "probabilities": {
                    "original": 0.5,
                    "original_lesion": 0.9,
                    "original_background0": 0.6,
                    "original_background1": 0.7,
                    "original_background2": 0.6,
                    "original_background3": 0.5,
                },
            }
        )
    result = variant_summary(rows, "original")
    assert np.isclose(result["multi_background_gap"]["mean"], 0.3)
    assert result["pairwise_superiority"]["mean"] == 1.0
