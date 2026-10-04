from __future__ import annotations

import numpy as np

from src.token_distribution_analysis import (
    donor_effect_summary,
    ensemble_distribution_predictions,
)


def rows(probability_offset: float) -> list[dict]:
    output = []
    for index in range(4):
        probabilities = {"original": 0.5 + probability_offset}
        for pair in range(4):
            probabilities[f"pair{pair}_lesion"] = 0.8 + probability_offset
            probabilities[f"pair{pair}_background"] = 0.6 + probability_offset
        output.append(
            {
                "key": str(index),
                "patient_id": str(index),
                "label": index % 2,
                "probabilities": probabilities,
                "embedding_diagnostics": {
                    "mean_relative_norm_change": 0.4,
                    "donor_relative_norm_change": 0.1,
                    "mean_cosine_distance": 0.5,
                    "donor_cosine_distance": 0.3,
                },
            }
        )
    return output


def test_donor_effect_summary_uses_paired_median() -> None:
    result = donor_effect_summary(rows(0.0))
    assert np.isclose(result["median_paired_gap"]["mean"], 0.2)
    assert result["pairwise_superiority"]["mean"] == 1.0


def test_distribution_ensemble_averages_probabilities_and_diagnostics() -> None:
    first = rows(0.0)
    second = rows(0.1)
    second[0]["embedding_diagnostics"]["donor_relative_norm_change"] = 0.3
    ensemble = ensemble_distribution_predictions([first, second])
    assert np.isclose(ensemble[0]["probabilities"]["original"], 0.55)
    assert np.isclose(
        ensemble[0]["embedding_diagnostics"]["donor_relative_norm_change"], 0.2
    )

