from __future__ import annotations

import numpy as np

from src.token_spatial_analysis import patient_cluster_interval


def ensemble_distribution_predictions(seed_predictions: list[list[dict]]) -> list[dict]:
    if not seed_predictions:
        raise ValueError("at least one seed is required")
    keys = [row["key"] for row in seed_predictions[0]]
    if any([row["key"] for row in rows] != keys for rows in seed_predictions[1:]):
        raise ValueError("seed predictions are not aligned")
    output = []
    for index, key in enumerate(keys):
        probability_names = set(seed_predictions[0][index]["probabilities"])
        diagnostic_names = set(seed_predictions[0][index]["embedding_diagnostics"])
        if any(
            set(rows[index]["probabilities"]) != probability_names
            or set(rows[index]["embedding_diagnostics"]) != diagnostic_names
            for rows in seed_predictions[1:]
        ):
            raise ValueError(f"condition mismatch across seeds for {key}")
        output.append(
            seed_predictions[0][index]
            | {
                "probabilities": {
                    name: float(
                        np.mean(
                            [rows[index]["probabilities"][name] for rows in seed_predictions]
                        )
                    )
                    for name in sorted(probability_names)
                },
                "embedding_diagnostics": {
                    name: float(
                        np.mean(
                            [
                                rows[index]["embedding_diagnostics"][name]
                                for rows in seed_predictions
                            ]
                        )
                    )
                    for name in sorted(diagnostic_names)
                },
            }
        )
    return output


def donor_effect_summary(rows: list[dict]) -> dict:
    patients = np.asarray([row["patient_id"] for row in rows])
    original = np.asarray(
        [row["probabilities"]["original"] for row in rows], dtype=float
    )
    lesion_effects = np.stack(
        [
            np.abs(
                np.asarray(
                    [row["probabilities"][f"pair{pair}_lesion"] for row in rows]
                )
                - original
            )
            for pair in range(4)
        ],
        axis=1,
    )
    background_effects = np.stack(
        [
            np.abs(
                np.asarray(
                    [row["probabilities"][f"pair{pair}_background"] for row in rows]
                )
                - original
            )
            for pair in range(4)
        ],
        axis=1,
    )
    paired_gaps = lesion_effects - background_effects
    case_gap = np.median(paired_gaps, axis=1)
    superiority = (
        (lesion_effects > background_effects).mean(axis=1)
        + 0.5 * (lesion_effects == background_effects).mean(axis=1)
    )
    return {
        "lesion_effect": patient_cluster_interval(
            np.median(lesion_effects, axis=1), patients
        ),
        "background_effect": patient_cluster_interval(
            np.median(background_effects, axis=1), patients
        ),
        "median_paired_gap": patient_cluster_interval(case_gap, patients),
        "pairwise_superiority": patient_cluster_interval(superiority, patients),
    }


def embedding_diagnostic_summary(rows: list[dict]) -> dict:
    patients = np.asarray([row["patient_id"] for row in rows])
    values = {
        name: np.asarray(
            [row["embedding_diagnostics"][name] for row in rows], dtype=float
        )
        for name in rows[0]["embedding_diagnostics"]
    }
    return {
        **{
            name: patient_cluster_interval(array, patients)
            for name, array in values.items()
        },
        "mean_minus_donor_relative_norm_change": patient_cluster_interval(
            values["mean_relative_norm_change"]
            - values["donor_relative_norm_change"],
            patients,
        ),
        "mean_minus_donor_cosine_distance": patient_cluster_interval(
            values["mean_cosine_distance"] - values["donor_cosine_distance"],
            patients,
        ),
    }

