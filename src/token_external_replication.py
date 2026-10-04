from __future__ import annotations

import numpy as np

from src.bus_faithbench import binary_metrics, intervention_metrics


def ensemble_records(seed_records: list[list[dict]]) -> list[dict]:
    if not seed_records:
        raise ValueError("at least one seed is required")
    keys = [row["key"] for row in seed_records[0]]
    for rows in seed_records[1:]:
        if [row["key"] for row in rows] != keys:
            raise ValueError("seed records are not aligned")
    return [
        dict(seed_records[0][index])
        | {
            "probability": float(
                np.mean([rows[index]["probability"] for rows in seed_records])
            )
        }
        for index in range(len(keys))
    ]


def condition_records(rows: list[dict], condition: str, eligible_only: bool) -> list[dict]:
    selected = [row for row in rows if row["eligible"]] if eligible_only else rows
    return [
        {
            "key": row["key"],
            "patient_id": row["patient_id"],
            "label": int(row["label"]),
            "probability": float(row["probabilities"][condition]),
        }
        for row in selected
    ]


def aligned_arrays(
    original: list[dict], lesion: list[dict], control: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = [row["key"] for row in original]
    if keys != [row["key"] for row in lesion] or keys != [row["key"] for row in control]:
        raise ValueError("condition records are not aligned")
    patients = np.asarray([row["patient_id"] for row in original])
    labels = np.asarray([row["label"] for row in original], dtype=int)
    probabilities = [
        np.asarray([row["probability"] for row in rows], dtype=float)
        for rows in (original, lesion, control)
    ]
    return patients, labels, probabilities[0], probabilities[1], probabilities[2]


def patient_cluster_bootstrap(
    original: list[dict],
    lesion: list[dict],
    control: list[dict],
    resamples: int = 2000,
    seed: int = 20260929,
) -> dict:
    patients, labels, first, lesion_values, control_values = aligned_arrays(
        original, lesion, control
    )
    unique_patients = np.unique(patients)
    clusters = {
        patient: np.flatnonzero(patients == patient) for patient in unique_patients
    }
    rng = np.random.default_rng(seed)
    gaps: list[float] = []
    original_aurocs: list[float] = []
    differential_aurocs: list[float] = []
    invalid_auroc = 0
    for _ in range(resamples):
        sampled_patients = rng.choice(
            unique_patients, size=len(unique_patients), replace=True
        )
        indices = np.concatenate([clusters[patient] for patient in sampled_patients])
        sampled_gap = np.abs(lesion_values[indices] - first[indices]) - np.abs(
            control_values[indices] - first[indices]
        )
        gaps.append(float(sampled_gap.mean()))
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) != 2:
            invalid_auroc += 1
            continue
        original_metrics = binary_metrics(
            sampled_labels.tolist(), first[indices].tolist()
        )
        lesion_metrics = binary_metrics(
            sampled_labels.tolist(), lesion_values[indices].tolist()
        )
        control_metrics = binary_metrics(
            sampled_labels.tolist(), control_values[indices].tolist()
        )
        original_aurocs.append(original_metrics["auroc"])
        differential_aurocs.append(
            control_metrics["auroc"] - lesion_metrics["auroc"]
        )

    def summarize(values: list[float]) -> dict:
        array = np.asarray(values, dtype=float)
        return {
            "bootstrap_mean": float(array.mean()),
            "ci95": [float(value) for value in np.quantile(array, [0.025, 0.975])],
            "valid_resamples": len(array),
        }

    return {
        "method": "patient-cluster nonparametric bootstrap",
        "patients": len(unique_patients),
        "resamples_requested": resamples,
        "seed": seed,
        "invalid_auroc_resamples": invalid_auroc,
        "lesion_specificity_gap": summarize(gaps),
        "original_auroc": summarize(original_aurocs),
        "differential_auroc_loss": summarize(differential_aurocs),
    }


def comparison_summary(
    original: list[dict],
    lesion: list[dict],
    control: list[dict],
    resamples: int = 2000,
) -> dict:
    _, labels, first, lesion_values, control_values = aligned_arrays(
        original, lesion, control
    )
    gaps = np.abs(lesion_values - first) - np.abs(control_values - first)
    original_metrics = binary_metrics(labels.tolist(), first.tolist())
    lesion_metrics = binary_metrics(labels.tolist(), lesion_values.tolist())
    control_metrics = binary_metrics(labels.tolist(), control_values.tolist())
    return {
        "lesion_intervention": intervention_metrics(original, lesion),
        "control_intervention": intervention_metrics(original, control),
        "lesion_specificity_gap": float(gaps.mean()),
        "original_metrics": original_metrics,
        "lesion_metrics": lesion_metrics,
        "control_metrics": control_metrics,
        "differential_auroc_loss": control_metrics["auroc"]
        - lesion_metrics["auroc"],
        "patient_cluster_bootstrap": patient_cluster_bootstrap(
            original, lesion, control, resamples=resamples
        ),
    }
