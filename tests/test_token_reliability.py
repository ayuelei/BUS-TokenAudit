from __future__ import annotations

import numpy as np

from src.token_reliability import (
    average_tie_percentile,
    correctness_auroc,
    policy_metrics,
    retain_top,
    stratified_bootstrap_reliability,
)


def test_average_tie_percentile_assigns_equal_average_ranks() -> None:
    ranks = average_tie_percentile(np.asarray([3.0, 1.0, 3.0, 2.0]))
    np.testing.assert_allclose(ranks, [5 / 6, 0.0, 5 / 6, 1 / 3])


def test_retain_top_uses_exact_ceiling_and_key_tie_break() -> None:
    selected = retain_top(
        np.asarray([0.1, 0.8, 0.8, 0.3]),
        ["d", "b", "a", "c"],
        0.5,
    )
    assert selected.tolist() == [False, True, True, False]


def test_correctness_auroc_rewards_reliable_correct_cases() -> None:
    labels = np.asarray([0, 0, 1, 1])
    probabilities = np.asarray([0.1, 0.8, 0.9, 0.2])
    reliability = np.asarray([0.9, 0.1, 0.8, 0.2])
    assert correctness_auroc(labels, probabilities, reliability) == 1.0


def test_policy_metrics_rejects_low_reliability_errors() -> None:
    labels = np.asarray([0, 0, 1, 1, 0, 1])
    probabilities = np.asarray([0.1, 0.8, 0.9, 0.2, 0.2, 0.8])
    reliability = np.asarray([0.9, 0.1, 0.8, 0.2, 0.7, 0.6])
    result = policy_metrics(
        labels,
        probabilities,
        reliability,
        [str(index) for index in range(6)],
        4 / 6,
    )
    assert result["retained"]["balanced_accuracy"] == 1.0
    assert result["rejected_error_rate"] == 1.0


def test_stratified_bootstrap_returns_requested_intervals() -> None:
    labels = np.asarray([0, 0, 0, 1, 1, 1])
    dino_probability = np.asarray([0.1, 0.2, 0.8, 0.9, 0.7, 0.2])
    qwen_probability = np.asarray([0.2, 0.3, 0.7, 0.8, 0.9, 0.1])
    dino_evidence = np.asarray([0.8, 0.7, 0.1, 0.9, 0.6, 0.2])
    qwen_evidence = np.asarray([0.9, 0.6, 0.2, 0.8, 0.7, 0.1])
    result = stratified_bootstrap_reliability(
        labels,
        dino_probability,
        qwen_probability,
        dino_evidence,
        qwen_evidence,
        resamples=20,
        seed=7,
        coverage=2 / 3,
    )
    assert result["resamples_requested"] == 20
    assert set(result["estimates"]) == {
        "evidence_correctness_auroc",
        "evidence_balanced_accuracy_change",
        "evidence_sensitivity_change",
        "combined_minus_confidence_balanced_accuracy",
        "evidence_rejected_minus_retained_error_rate",
    }
