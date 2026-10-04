from __future__ import annotations

import numpy as np


def binary_auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if not positives or not negatives:
        return float("nan")
    order = np.argsort(probabilities, kind="mergesort")
    sorted_probabilities = probabilities[order]
    ranks = np.arange(1, len(probabilities) + 1, dtype=float)
    start = 0
    while start < len(ranks):
        end = start + 1
        while (
            end < len(ranks)
            and sorted_probabilities[end] == sorted_probabilities[start]
        ):
            end += 1
        if end - start > 1:
            ranks[start:end] = ranks[start:end].mean()
        start = end
    rank_sum_positive = float(ranks[labels[order] == 1].sum())
    return (
        rank_sum_positive - positives * (positives + 1) / 2
    ) / (positives * negatives)


def balanced_accuracy(labels: np.ndarray, probabilities: np.ndarray) -> float:
    predictions = (probabilities >= 0.5).astype(int)
    recalls = []
    for label in (0, 1):
        selected = labels == label
        if not selected.any():
            return float("nan")
        recalls.append(float((predictions[selected] == label).mean()))
    return float(np.mean(recalls))


def paired_bootstrap_difference(
    labels: list[int],
    first: list[float],
    second: list[float],
    seed: int = 20260927,
    samples: int = 10_000,
) -> dict:
    truth = np.asarray(labels, dtype=int)
    first_probs = np.asarray(first, dtype=float)
    second_probs = np.asarray(second, dtype=float)
    if not (len(truth) == len(first_probs) == len(second_probs)):
        raise ValueError("paired arrays must have equal lengths")
    rng = np.random.default_rng(seed)
    auc_differences = []
    ba_differences = []
    for _ in range(samples):
        indices = rng.integers(0, len(truth), size=len(truth))
        sampled_truth = truth[indices]
        if len(np.unique(sampled_truth)) != 2:
            continue
        auc_differences.append(
            binary_auroc(sampled_truth, first_probs[indices])
            - binary_auroc(sampled_truth, second_probs[indices])
        )
        ba_differences.append(
            balanced_accuracy(sampled_truth, first_probs[indices])
            - balanced_accuracy(sampled_truth, second_probs[indices])
        )

    def summarize(values: list[float]) -> dict:
        array = np.asarray(values)
        lower, upper = np.quantile(array, [0.025, 0.975])
        return {
            "difference": float(array.mean()),
            "bootstrap_95ci": [float(lower), float(upper)],
            "probability_first_exceeds_second": float((array > 0).mean()),
        }

    return {
        "auroc": summarize(auc_differences),
        "balanced_accuracy": summarize(ba_differences),
        "valid_bootstrap_samples": len(auc_differences),
    }


def paired_cluster_bootstrap_difference(
    labels: list[int],
    first: list[float],
    second: list[float],
    cluster_ids: list[str],
    seed: int = 20260927,
    samples: int = 10_000,
) -> dict:
    """Paired bootstrap that resamples patients and retains all their images."""
    if not (len(labels) == len(first) == len(second) == len(cluster_ids)):
        raise ValueError("paired arrays and cluster IDs must have equal lengths")
    truth = np.asarray(labels, dtype=int)
    first_probs = np.asarray(first, dtype=float)
    second_probs = np.asarray(second, dtype=float)
    clusters = np.asarray(cluster_ids)
    unique_clusters = np.unique(clusters)
    cluster_indices = {cluster: np.flatnonzero(clusters == cluster) for cluster in unique_clusters}
    rng = np.random.default_rng(seed)
    auc_differences = []
    ba_differences = []
    for _ in range(samples):
        sampled_clusters = rng.choice(unique_clusters, size=len(unique_clusters), replace=True)
        indices = np.concatenate([cluster_indices[cluster] for cluster in sampled_clusters])
        sampled_truth = truth[indices]
        if len(np.unique(sampled_truth)) != 2:
            continue
        auc_differences.append(
            binary_auroc(sampled_truth, first_probs[indices])
            - binary_auroc(sampled_truth, second_probs[indices])
        )
        ba_differences.append(
            balanced_accuracy(sampled_truth, first_probs[indices])
            - balanced_accuracy(sampled_truth, second_probs[indices])
        )

    def summarize(values: list[float], observed: float) -> dict:
        array = np.asarray(values)
        lower, upper = np.quantile(array, [0.025, 0.975])
        return {
            "difference": observed,
            "bootstrap_mean_difference": float(array.mean()),
            "bootstrap_95ci": [float(lower), float(upper)],
            "probability_first_exceeds_second": float((array > 0).mean()),
        }

    return {
        "resampling_unit": "patient",
        "patients": len(unique_clusters),
        "auroc": summarize(
            auc_differences,
            binary_auroc(truth, first_probs) - binary_auroc(truth, second_probs),
        ),
        "balanced_accuracy": summarize(
            ba_differences,
            balanced_accuracy(truth, first_probs) - balanced_accuracy(truth, second_probs),
        ),
        "valid_bootstrap_samples": len(auc_differences),
    }
