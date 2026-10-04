from __future__ import annotations

import math

import numpy as np

from src.pilot_comparison import binary_auroc


def average_tie_percentile(values: np.ndarray) -> np.ndarray:
    """Return deterministic average-tie percentile ranks in [0, 1]."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError("values must be a non-empty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("values must be finite")
    if len(array) == 1:
        return np.asarray([0.5], dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks / (len(array) - 1)


def retain_top(
    scores: np.ndarray,
    keys: list[str],
    coverage: float,
) -> np.ndarray:
    """Return a mask retaining the highest scores with canonical-key tie breaks."""
    values = np.asarray(scores, dtype=float)
    if len(values) != len(keys):
        raise ValueError("scores and keys must have equal length")
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    if len(set(keys)) != len(keys):
        raise ValueError("keys must be unique")
    retain = min(len(values), math.ceil(coverage * len(values)))
    order = sorted(range(len(values)), key=lambda index: (-values[index], keys[index]))
    mask = np.zeros(len(values), dtype=bool)
    mask[order[:retain]] = True
    return mask


def diagnostic_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    truth = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if len(truth) != len(probs) or len(truth) == 0:
        raise ValueError("labels and probabilities must be non-empty and aligned")
    if set(truth.tolist()) != {0, 1}:
        raise ValueError("diagnostic metrics require both pathology classes")
    predicted = (probs >= 0.5).astype(int)
    specificity = float((predicted[truth == 0] == 0).mean())
    sensitivity = float((predicted[truth == 1] == 1).mean())
    return {
        "n": int(len(truth)),
        "benign": int((truth == 0).sum()),
        "malignant": int((truth == 1).sum()),
        "accuracy": float((predicted == truth).mean()),
        "error_rate": float((predicted != truth).mean()),
        "balanced_accuracy": float((specificity + sensitivity) / 2),
        "specificity": specificity,
        "sensitivity": sensitivity,
        "auroc": float(binary_auroc(truth, probs)),
        "brier": float(np.mean((probs - truth) ** 2)),
        "predicted_malignant_rate": float(predicted.mean()),
    }


def correctness_auroc(
    labels: np.ndarray,
    probabilities: np.ndarray,
    reliability: np.ndarray,
) -> float:
    truth = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    scores = np.asarray(reliability, dtype=float)
    if not (len(truth) == len(probs) == len(scores)):
        raise ValueError("correctness arrays must be aligned")
    correct = ((probs >= 0.5).astype(int) == truth).astype(int)
    if len(np.unique(correct)) != 2:
        raise ValueError("correctness AUROC requires correct and incorrect cases")
    return float(binary_auroc(correct, scores))


def policy_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    reliability: np.ndarray,
    keys: list[str],
    coverage: float,
) -> dict:
    selected = retain_top(reliability, keys, coverage)
    retained = diagnostic_metrics(labels[selected], probabilities[selected])
    rejected_error_rate = float(
        ((probabilities[~selected] >= 0.5).astype(int) != labels[~selected]).mean()
    ) if (~selected).any() else float("nan")
    return {
        "requested_coverage": float(coverage),
        "realized_coverage": float(selected.mean()),
        "retained": retained,
        "rejected_n": int((~selected).sum()),
        "rejected_error_rate": rejected_error_rate,
        "rejected_keys": [key for key, keep in zip(keys, selected, strict=True) if not keep],
    }


def build_reliability_scores(
    dino_evidence: np.ndarray,
    qwen_evidence: np.ndarray,
    ensemble_probability: np.ndarray,
) -> dict[str, np.ndarray]:
    dino_rank = average_tie_percentile(dino_evidence)
    qwen_rank = average_tie_percentile(qwen_evidence)
    evidence = (dino_rank + qwen_rank) / 2
    confidence = average_tie_percentile(np.abs(ensemble_probability - 0.5))
    combined = (average_tie_percentile(evidence) + confidence) / 2
    return {
        "dino_evidence_rank": dino_rank,
        "qwen_evidence_rank": qwen_rank,
        "evidence": evidence,
        "confidence": confidence,
        "combined": combined,
    }


def risk_coverage_curve(
    labels: np.ndarray,
    probabilities: np.ndarray,
    reliability: np.ndarray,
    keys: list[str],
    coverages: tuple[float, ...] = (1.0, 0.9, 0.8, 0.7, 0.6),
) -> list[dict]:
    return [
        policy_metrics(labels, probabilities, reliability, keys, coverage)
        for coverage in coverages
    ]


def stratified_bootstrap_reliability(
    labels: np.ndarray,
    dino_probability: np.ndarray,
    qwen_probability: np.ndarray,
    dino_evidence: np.ndarray,
    qwen_evidence: np.ndarray,
    resamples: int = 2000,
    seed: int = 20260929,
    coverage: float = 0.80,
) -> dict:
    arrays = [
        np.asarray(values)
        for values in (
            labels,
            dino_probability,
            qwen_probability,
            dino_evidence,
            qwen_evidence,
        )
    ]
    if len({len(values) for values in arrays}) != 1:
        raise ValueError("bootstrap arrays must be aligned")
    truth = arrays[0].astype(int)
    groups = [np.flatnonzero(truth == label) for label in (0, 1)]
    if any(len(group) == 0 for group in groups):
        raise ValueError("stratified bootstrap requires both pathology classes")
    rng = np.random.default_rng(seed)
    estimates: dict[str, list[float]] = {
        "evidence_correctness_auroc": [],
        "evidence_balanced_accuracy_change": [],
        "evidence_sensitivity_change": [],
        "combined_minus_confidence_balanced_accuracy": [],
        "evidence_rejected_minus_retained_error_rate": [],
    }
    invalid_correctness = 0
    for bootstrap_index in range(resamples):
        indices = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        sampled_truth = truth[indices]
        dino_prob = arrays[1][indices].astype(float)
        qwen_prob = arrays[2][indices].astype(float)
        ensemble_prob = (dino_prob + qwen_prob) / 2
        scores = build_reliability_scores(
            arrays[3][indices].astype(float),
            arrays[4][indices].astype(float),
            ensemble_prob,
        )
        keys = [f"bootstrap-{bootstrap_index}-{position}" for position in range(len(indices))]
        all_metrics = diagnostic_metrics(sampled_truth, ensemble_prob)
        evidence = policy_metrics(
            sampled_truth, ensemble_prob, scores["evidence"], keys, coverage
        )
        confidence = policy_metrics(
            sampled_truth, ensemble_prob, scores["confidence"], keys, coverage
        )
        combined = policy_metrics(
            sampled_truth, ensemble_prob, scores["combined"], keys, coverage
        )
        try:
            estimates["evidence_correctness_auroc"].append(
                correctness_auroc(sampled_truth, ensemble_prob, scores["evidence"])
            )
        except (ValueError, ZeroDivisionError):
            invalid_correctness += 1
        estimates["evidence_balanced_accuracy_change"].append(
            evidence["retained"]["balanced_accuracy"]
            - all_metrics["balanced_accuracy"]
        )
        estimates["evidence_sensitivity_change"].append(
            evidence["retained"]["sensitivity"] - all_metrics["sensitivity"]
        )
        estimates["combined_minus_confidence_balanced_accuracy"].append(
            combined["retained"]["balanced_accuracy"]
            - confidence["retained"]["balanced_accuracy"]
        )
        estimates["evidence_rejected_minus_retained_error_rate"].append(
            evidence["rejected_error_rate"]
            - evidence["retained"]["error_rate"]
        )

    summaries = {}
    for name, values in estimates.items():
        array = np.asarray(values, dtype=float)
        summaries[name] = {
            "bootstrap_mean": float(array.mean()),
            "ci95": [float(value) for value in np.quantile(array, [0.025, 0.975])],
            "valid_resamples": int(len(array)),
        }
    return {
        "method": "label-stratified nonparametric bootstrap with within-resample reranking",
        "resamples_requested": int(resamples),
        "seed": int(seed),
        "invalid_correctness_resamples": int(invalid_correctness),
        "estimates": summaries,
    }
