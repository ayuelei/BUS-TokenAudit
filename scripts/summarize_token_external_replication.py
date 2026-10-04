from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.bus_faithbench import binary_metrics
from src.token_external_replication import (
    comparison_summary,
    condition_records,
    ensemble_records,
    patient_cluster_bootstrap,
)


def metric_records(rows: list[dict]) -> dict:
    return binary_metrics(
        [int(row["label"]) for row in rows],
        [float(row["probability"]) for row in rows],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize the frozen BUS-UCLM cross-cohort token replication."
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_external_replication_v2/summary.json"),
    )
    parser.add_argument(
        "--dino-results",
        type=Path,
        default=Path("outputs/token_external_replication/dino/results.json"),
    )
    parser.add_argument(
        "--dino-seeds",
        nargs=3,
        type=Path,
        default=[
            Path("outputs/token_external_replication/dino/seed42.json"),
            Path("outputs/token_external_replication/dino/seed43.json"),
            Path("outputs/token_external_replication/dino/seed44.json"),
        ],
    )
    parser.add_argument(
        "--qwen-results",
        nargs=3,
        type=Path,
        default=[
            Path("outputs/token_external_replication/qwen_seed42/results.json"),
            Path("outputs/token_external_replication/qwen_seed43/results.json"),
            Path("outputs/token_external_replication/qwen_seed44/results.json"),
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/token_external_replication/results.json"),
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    args = parser.parse_args()

    manifest = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest.get("version") != "token_external_replication_v2":
        raise ValueError("only the corrected v2 geometry manifest is valid")
    dino = json.loads(args.dino_results.read_text(encoding="utf-8"))
    dino_seeds = [json.loads(path.read_text(encoding="utf-8")) for path in args.dino_seeds]
    qwen_seeds = [json.loads(path.read_text(encoding="utf-8")) for path in args.qwen_results]

    dino_all = dino["ensemble_predictions"]["all_original"]
    dino_eligible = dino["ensemble_predictions"]["eligible_original"]
    dino_interventions = dino["ensemble_predictions"]["interventions"]
    dino_comparisons = {
        replacement: comparison_summary(
            dino_eligible,
            dino_interventions[f"lesion_{replacement}"],
            dino_interventions[f"control_{replacement}"],
            resamples=args.bootstrap_resamples,
        )
        for replacement in ("mean", "zero")
    }
    dino_all_bootstrap = patient_cluster_bootstrap(
        dino_all,
        dino_all,
        dino_all,
        resamples=args.bootstrap_resamples,
    )

    qwen_all_by_seed = [
        condition_records(report["predictions"], "original", False)
        for report in qwen_seeds
    ]
    qwen_eligible_by_condition = {
        condition: [
            condition_records(report["predictions"], condition, True)
            for report in qwen_seeds
        ]
        for condition in (
            "original",
            "lesion_mean",
            "control_mean",
            "lesion_zero",
            "control_zero",
        )
    }
    qwen_all = ensemble_records(qwen_all_by_seed)
    qwen_eligible = {
        condition: ensemble_records(seed_rows)
        for condition, seed_rows in qwen_eligible_by_condition.items()
    }
    qwen_comparisons = {
        replacement: comparison_summary(
            qwen_eligible["original"],
            qwen_eligible[f"lesion_{replacement}"],
            qwen_eligible[f"control_{replacement}"],
            resamples=args.bootstrap_resamples,
        )
        for replacement in ("mean", "zero")
    }
    qwen_all_bootstrap = patient_cluster_bootstrap(
        qwen_all,
        qwen_all,
        qwen_all,
        resamples=args.bootstrap_resamples,
    )

    dino_mean_seed_gaps = [
        report["comparisons"]["mean"]["lesion_specificity_gap"]
        for report in dino_seeds
    ]
    dino_zero_seed_gaps = [
        report["comparisons"]["zero"]["lesion_specificity_gap"]
        for report in dino_seeds
    ]
    qwen_mean_seed_gaps = [
        report["comparisons"]["mean"]["lesion_specificity_gap"]
        for report in qwen_seeds
    ]
    qwen_zero_seed_gaps = [
        report["comparisons"]["zero"]["lesion_specificity_gap"]
        for report in qwen_seeds
    ]
    dino_metrics = metric_records(dino_all)
    qwen_metrics = metric_records(qwen_all)
    forward_differences = {
        "dino": [
            report["custom_forward_max_absolute_logit_difference"]
            for report in dino_seeds
        ],
        "qwen": [
            report["custom_forward_max_absolute_class_logit_difference"]
            for report in qwen_seeds
        ],
    }

    conditions = {
        "geometry_and_forward_equivalence": bool(
            manifest["status"] == "PASS"
            and manifest["dino"]["size_pass"]
            and manifest["qwen"]["size_pass"]
            and all(
                value <= 1e-4
                for values in forward_differences.values()
                for value in values
            )
        ),
        "diagnostic_signal_both_families": bool(
            dino_metrics["auroc"] >= 0.70
            and qwen_metrics["auroc"] >= 0.65
            and 0.10 <= dino_metrics["predicted_malignant_rate"] <= 0.90
            and 0.10 <= qwen_metrics["predicted_malignant_rate"] <= 0.90
        ),
        "mean_specificity_both_families": bool(
            dino_comparisons["mean"]["lesion_specificity_gap"] >= 0.02
            and qwen_comparisons["mean"]["lesion_specificity_gap"] >= 0.02
            and dino_comparisons["mean"]["patient_cluster_bootstrap"]
            ["lesion_specificity_gap"]["ci95"][0]
            > 0
            and qwen_comparisons["mean"]["patient_cluster_bootstrap"]
            ["lesion_specificity_gap"]["ci95"][0]
            > 0
            and all(value > 0 for value in dino_mean_seed_gaps)
            and all(value > 0 for value in qwen_mean_seed_gaps)
        ),
        "differential_auroc_loss_both_families": bool(
            dino_comparisons["mean"]["differential_auroc_loss"] >= 0.03
            and qwen_comparisons["mean"]["differential_auroc_loss"] >= 0.03
        ),
        "zero_sensitivity_both_families": bool(
            dino_comparisons["zero"]["patient_cluster_bootstrap"]
            ["lesion_specificity_gap"]["ci95"][0]
            > 0
            and qwen_comparisons["zero"]["patient_cluster_bootstrap"]
            ["lesion_specificity_gap"]["ci95"][0]
            > 0
            and all(value > 0 for value in dino_zero_seed_gaps)
            and all(value > 0 for value in qwen_zero_seed_gaps)
        ),
    }
    report = {
        "gate": "Cross-cohort token-faithfulness replication",
        "protocol": "docs/token_external_replication_protocol.md",
        "manifest_summary": manifest,
        "manifest_erratum": "docs/token_external_replication_manifest_erratum.md",
        "models": {
            "dino": {
                "all_original_metrics": dino_metrics,
                "all_original_patient_cluster_auroc": dino_all_bootstrap[
                    "original_auroc"
                ],
                "eligible_images": len(dino_eligible),
                "eligible_patients": len({row["patient_id"] for row in dino_eligible}),
                "seed_mean_gaps": dino_mean_seed_gaps,
                "seed_zero_gaps": dino_zero_seed_gaps,
                "comparisons": dino_comparisons,
            },
            "qwen": {
                "all_original_metrics": qwen_metrics,
                "all_original_patient_cluster_auroc": qwen_all_bootstrap[
                    "original_auroc"
                ],
                "eligible_images": len(qwen_eligible["original"]),
                "eligible_patients": len(
                    {row["patient_id"] for row in qwen_eligible["original"]}
                ),
                "seed_mean_gaps": qwen_mean_seed_gaps,
                "seed_zero_gaps": qwen_zero_seed_gaps,
                "comparisons": qwen_comparisons,
            },
        },
        "forward_differences": forward_differences,
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "arguments": {
            "manifest_summary": str(args.manifest_summary),
            "dino_results": str(args.dino_results),
            "dino_seeds": [str(path) for path in args.dino_seeds],
            "qwen_results": [str(path) for path in args.qwen_results],
            "bootstrap_resamples": args.bootstrap_resamples,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "models": report["models"],
                "conditions": conditions,
                "verdict": report["verdict"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
