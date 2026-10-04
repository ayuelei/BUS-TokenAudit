from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.bus_faithbench import (
    aligned_probabilities,
    binary_metrics,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)


SEEDS = (42, 43, 44)
CONDITIONS = (
    "original",
    "lesion_mean",
    "control_mean",
    "lesion_zero",
    "control_zero",
)


def records(rows: list[dict], condition: str, eligible_only: bool) -> list[dict]:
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


def ensemble(seed_records: list[list[dict]]) -> list[dict]:
    keys = [row["key"] for row in seed_records[0]]
    for values in seed_records[1:]:
        if [row["key"] for row in values] != keys:
            raise ValueError("seed predictions are not aligned")
    return [
        dict(seed_records[0][index])
        | {
            "probability": float(
                np.mean([values[index]["probability"] for values in seed_records])
            )
        }
        for index in range(len(keys))
    ]


def comparison_summary(
    original: list[dict], lesion: list[dict], control: list[dict]
) -> dict:
    first, lesion_values, labels = aligned_probabilities(original, lesion)
    _, control_values, _ = aligned_probabilities(original, control)
    gaps = np.abs(lesion_values - first) - np.abs(control_values - first)
    original_metrics = binary_metrics(labels.tolist(), first.tolist())
    lesion_metrics = binary_metrics(labels.tolist(), lesion_values.tolist())
    control_metrics = binary_metrics(labels.tolist(), control_values.tolist())
    return {
        "lesion_intervention": intervention_metrics(original, lesion),
        "control_intervention": intervention_metrics(original, control),
        "lesion_specificity_gap": float(gaps.mean()),
        "lesion_specificity_gap_ci95": stratified_bootstrap_mean_interval(
            gaps, labels
        ),
        "original_metrics": original_metrics,
        "lesion_metrics": lesion_metrics,
        "control_metrics": control_metrics,
        "differential_auroc_loss": control_metrics["auroc"]
        - lesion_metrics["auroc"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize the frozen three-seed Qwen token replication."
    )
    parser.add_argument(
        "--seed-results",
        type=Path,
        nargs=3,
        default=[
            Path("outputs/qwen_token_gate/results.json"),
            Path("outputs/qwen_token_replication_seed43/token_gate/results.json"),
            Path("outputs/qwen_token_replication_seed44/token_gate/results.json"),
        ],
    )
    parser.add_argument(
        "--training-results",
        type=Path,
        nargs=2,
        default=[
            Path("outputs/qwen_token_replication_seed43/results.json"),
            Path("outputs/qwen_token_replication_seed44/results.json"),
        ],
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/qwen_token_replication_v1/summary.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/qwen_token_replication/results.json")
    )
    args = parser.parse_args()

    seed_reports = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.seed_results
    ]
    training_reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in args.training_results
    ]
    manifest = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    for report in seed_reports:
        if report["custom_forward_max_absolute_class_logit_difference"] > 1e-4:
            raise ValueError("a seed failed forward equivalence")
    if any(
        len(report["history"]) != 3 or report["history"][-1]["global_step"] != 192
        for report in training_reports
    ):
        raise ValueError("a replication training run did not complete three epochs")
    expected_train = manifest["train"]["path"]
    expected_validation = manifest["validation"]["path"]
    if any(
        report["arguments"]["train_manifest"] != expected_train
        or report["arguments"]["val_manifest"] != expected_validation
        for report in training_reports
    ):
        raise ValueError("replication training manifests do not match the frozen files")

    all_original_by_seed = [
        records(report["predictions"], "original", False) for report in seed_reports
    ]
    eligible_by_seed = {
        condition: [
            records(report["predictions"], condition, True)
            for report in seed_reports
        ]
        for condition in CONDITIONS
    }
    all_original = ensemble(all_original_by_seed)
    eligible_ensemble = {
        condition: ensemble(values) for condition, values in eligible_by_seed.items()
    }
    all_original_metrics = binary_metrics(
        [row["label"] for row in all_original],
        [row["probability"] for row in all_original],
    )
    comparisons = {
        replacement: comparison_summary(
            eligible_ensemble["original"],
            eligible_ensemble[f"lesion_{replacement}"],
            eligible_ensemble[f"control_{replacement}"],
        )
        for replacement in ("mean", "zero")
    }
    seed_summaries = []
    for seed, report in zip(SEEDS, seed_reports, strict=True):
        seed_summaries.append(
            {
                "seed": seed,
                "all_original_metrics": report["all_original_metrics"],
                "mean_gap": report["comparisons"]["mean"]["lesion_specificity_gap"],
                "mean_gap_ci95": report["comparisons"]["mean"][
                    "lesion_specificity_gap_ci95"
                ],
                "mean_differential_auroc_loss": report["comparisons"]["mean"][
                    "differential_auroc_loss"
                ],
                "zero_gap": report["comparisons"]["zero"]["lesion_specificity_gap"],
                "forward_difference": report[
                    "custom_forward_max_absolute_class_logit_difference"
                ],
            }
        )
    conditions = {
        "training_and_equivalence": bool(
            manifest["status"] == "PASS"
            and all(item["forward_difference"] <= 1e-4 for item in seed_summaries)
        ),
        "seed_diagnostic_signal": all(
            item["all_original_metrics"]["auroc"] >= 0.60
            and 0.10
            <= item["all_original_metrics"]["predicted_malignant_rate"]
            <= 0.90
            for item in seed_summaries
        ),
        "seed_mean_specificity": bool(
            all(item["mean_gap"] > 0 for item in seed_summaries)
            and sum(item["mean_gap"] >= 0.015 for item in seed_summaries) >= 2
        ),
        "ensemble_mean_specificity": bool(
            all_original_metrics["auroc"] >= 0.65
            and comparisons["mean"]["lesion_specificity_gap"] >= 0.02
            and comparisons["mean"]["lesion_specificity_gap_ci95"][0] > 0
            and comparisons["mean"]["differential_auroc_loss"] >= 0.03
        ),
        "zero_sensitivity": bool(
            all(item["zero_gap"] > 0 for item in seed_summaries)
            and comparisons["zero"]["lesion_specificity_gap_ci95"][0] > 0
        ),
    }
    report = {
        "gate": "Qwen token-faithfulness seed replication",
        "protocol": "docs/qwen_token_seed_replication_protocol.md",
        "manifest_summary": manifest,
        "seed_summaries": seed_summaries,
        "training_validation": {
            str(seed): {
                "epochs": len(training["history"]),
                "final_global_step": training["history"][-1]["global_step"],
                "final_validation": training["history"][-1]["val"],
                "elapsed_seconds": training["elapsed_seconds"],
            }
            for seed, training in zip((43, 44), training_reports, strict=True)
        },
        "ensemble": {
            "all_original_metrics": all_original_metrics,
            "comparisons": comparisons,
            "predictions": {
                "all_original": all_original,
                "eligible": eligible_ensemble,
            },
        },
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "arguments": {
            "seed_results": [str(path) for path in args.seed_results],
            "training_results": [str(path) for path in args.training_results],
            "manifest_summary": str(args.manifest_summary),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "conditions": conditions,
                "seed_summaries": seed_summaries,
                "ensemble": report["ensemble"] | {"predictions": "omitted"},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
