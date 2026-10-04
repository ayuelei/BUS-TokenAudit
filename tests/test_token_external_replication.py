from __future__ import annotations

import numpy as np

from src.token_external_replication import (
    ensemble_records,
    patient_cluster_bootstrap,
)


def records(probabilities: list[float], condition: str = "original") -> list[dict]:
    labels = [0, 0, 1, 1]
    patients = ["a", "a", "b", "b"]
    return [
        {
            "key": str(index),
            "patient_id": patients[index],
            "label": labels[index],
            "probability": probability,
            "condition": condition,
        }
        for index, probability in enumerate(probabilities)
    ]


def test_ensemble_records_averages_aligned_probabilities() -> None:
    result = ensemble_records(
        [records([0.1, 0.2, 0.8, 0.9]), records([0.3, 0.4, 0.6, 0.7])]
    )
    np.testing.assert_allclose(
        [row["probability"] for row in result], [0.2, 0.3, 0.7, 0.8]
    )


def test_patient_cluster_bootstrap_preserves_whole_clusters() -> None:
    original = records([0.1, 0.2, 0.8, 0.9])
    lesion = records([0.3, 0.4, 0.6, 0.7], "lesion")
    control = records([0.11, 0.21, 0.79, 0.89], "control")
    result = patient_cluster_bootstrap(
        original, lesion, control, resamples=40, seed=11
    )
    assert result["patients"] == 2
    assert result["lesion_specificity_gap"]["bootstrap_mean"] > 0.18
    assert result["lesion_specificity_gap"]["valid_resamples"] == 40
    assert result["invalid_auroc_resamples"] > 0
