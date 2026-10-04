from __future__ import annotations

import numpy as np


def ensemble_predictions(seed_predictions: list[list[dict]]) -> list[dict]:
    if not seed_predictions:
        raise ValueError("at least one seed is required")
    keys = [row["key"] for row in seed_predictions[0]]
    if any([row["key"] for row in rows] != keys for rows in seed_predictions[1:]):
        raise ValueError("seed predictions are not aligned")
    output = []
    for index, key in enumerate(keys):
        condition_sets = [
            set(rows[index]["probabilities"]) for rows in seed_predictions
        ]
        if any(value != condition_sets[0] for value in condition_sets[1:]):
            raise ValueError(f"condition mismatch across seeds for {key}")
        probabilities = {
            condition: float(
                np.mean(
                    [
                        rows[index]["probabilities"][condition]
                        for rows in seed_predictions
                    ]
                )
            )
            for condition in sorted(condition_sets[0])
        }
        output.append(seed_predictions[0][index] | {"probabilities": probabilities})
    return output


def patient_cluster_interval(
    values: np.ndarray,
    patients: np.ndarray,
    resamples: int = 2000,
    seed: int = 20260929,
) -> dict:
    if len(values) != len(patients) or not len(values):
        raise ValueError("values and patients must be aligned and nonempty")
    unique_patients = np.unique(patients)
    clusters = {
        patient: np.flatnonzero(patients == patient) for patient in unique_patients
    }
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        sampled = rng.choice(unique_patients, len(unique_patients), replace=True)
        indices = np.concatenate([clusters[patient] for patient in sampled])
        estimates.append(float(values[indices].mean()))
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(estimates, [0.025, 0.975])],
        "images": len(values),
        "patients": len(unique_patients),
        "resamples": resamples,
        "seed": seed,
    }


def effects_for_conditions(
    rows: list[dict], conditions: list[str]
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    selected = [
        row
        for row in rows
        if all(condition in row["probabilities"] for condition in conditions)
    ]
    if not selected:
        raise ValueError("no rows contain all requested conditions")
    original = np.asarray(
        [row["probabilities"]["original"] for row in selected], dtype=float
    )
    effects = {
        condition: np.abs(
            np.asarray(
                [row["probabilities"][condition] for row in selected], dtype=float
            )
            - original
        )
        for condition in conditions
    }
    patients = np.asarray([row["patient_id"] for row in selected])
    return patients, original, effects


def variant_summary(rows: list[dict], variant: str) -> dict:
    lesion_name = f"{variant}_lesion"
    background_names = [f"{variant}_background{index}" for index in range(4)]
    patients, _, effects = effects_for_conditions(
        rows, [lesion_name, *background_names]
    )
    lesion = effects[lesion_name]
    backgrounds = np.stack([effects[name] for name in background_names], axis=1)
    gap = lesion - np.median(backgrounds, axis=1)
    superiority = (
        (lesion[:, None] > backgrounds).mean(axis=1)
        + 0.5 * (lesion[:, None] == backgrounds).mean(axis=1)
    )
    return {
        "lesion_effect": patient_cluster_interval(lesion, patients),
        "median_background_effect": patient_cluster_interval(
            np.median(backgrounds, axis=1), patients
        ),
        "multi_background_gap": patient_cluster_interval(gap, patients),
        "pairwise_superiority": patient_cluster_interval(superiority, patients),
    }


def spatial_gradient_summary(rows: list[dict]) -> dict:
    conditions = [
        "original_lesion",
        "original_near",
        "original_far",
        "original_random0",
        "original_random1",
        "original_random2",
        "original_random3",
    ]
    patients, _, effects = effects_for_conditions(rows, conditions)
    lesion = effects["original_lesion"]
    near = effects["original_near"]
    far = effects["original_far"]
    random = np.stack(
        [effects[f"original_random{index}"] for index in range(4)], axis=1
    ).mean(axis=1)
    return {
        "lesion_minus_near": patient_cluster_interval(lesion - near, patients),
        "near_minus_far": patient_cluster_interval(near - far, patients),
        "lesion_minus_far": patient_cluster_interval(lesion - far, patients),
        "lesion_minus_random": patient_cluster_interval(lesion - random, patients),
        "near_effect": patient_cluster_interval(near, patients),
        "far_effect": patient_cluster_interval(far, patients),
        "mean_random_effect": patient_cluster_interval(random, patients),
    }

