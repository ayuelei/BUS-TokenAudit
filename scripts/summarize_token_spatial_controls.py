from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.bus_faithbench import binary_metrics
from src.token_spatial_analysis import (
    ensemble_predictions,
    spatial_gradient_summary,
    variant_summary,
)
from src.token_spatial_controls import BOUNDARY_VARIANTS


SEEDS = (42, 43, 44)
COMBINATIONS = (
    ("dino", "breast"),
    ("qwen", "breast"),
    ("dino", "bus_uclm"),
    ("qwen", "bus_uclm"),
)


def result_path(root: Path, model: str, cohort: str, seed: int) -> Path:
    if model == "dino":
        return root / f"dino_{cohort}" / f"seed{seed}.json"
    return root / f"qwen_{cohort}_seed{seed}" / "results.json"


def original_metrics(rows: list[dict]) -> dict:
    return binary_metrics(
        [row["label"] for row in rows],
        [row["probabilities"]["original"] for row in rows],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize the frozen token spatial-control robustness gate."
    )
    parser.add_argument(
        "--input-root", type=Path, default=Path("outputs/token_spatial_controls_v4")
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_spatial_controls_v3/summary.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/token_spatial_controls_v4/results.json")
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest["status"] != "PASS":
        raise RuntimeError("spatial-control manifest did not pass")
    combinations = {}
    for model, cohort in COMBINATIONS:
        seed_reports = [
            json.loads(result_path(args.input_root, model, cohort, seed).read_text(encoding="utf-8"))
            for seed in SEEDS
        ]
        if [report["seed"] for report in seed_reports] != list(SEEDS):
            raise ValueError("seed report mismatch")
        seed_predictions = [report["predictions"] for report in seed_reports]
        ensemble = ensemble_predictions(seed_predictions)
        variants = {
            variant: variant_summary(ensemble, variant)
            for variant in BOUNDARY_VARIANTS
            if any(
                f"{variant}_lesion" in row["probabilities"] for row in ensemble
            )
        }
        seed_gaps = {
            variant: [
                variant_summary(predictions, variant)["multi_background_gap"]["mean"]
                for predictions in seed_predictions
            ]
            for variant in variants
        }
        key = f"{model}_{cohort}"
        combinations[key] = {
            "model_family": model,
            "cohort": cohort,
            "original_metrics": original_metrics(ensemble),
            "variants": variants,
            "seed_multi_background_gaps": seed_gaps,
            "spatial_gradient": spatial_gradient_summary(ensemble),
            "forward_equivalence": [
                report.get("custom_forward_max_absolute_logit_difference")
                if model == "dino"
                else report.get("custom_forward_max_absolute_class_logit_difference")
                for report in seed_reports
            ],
            "source_files": [
                str(result_path(args.input_root, model, cohort, seed))
                for seed in SEEDS
            ],
        }

    multi_background_conditions = {
        key: bool(
            value["variants"]["original"]["multi_background_gap"]["ci95"][0] > 0
            and all(gap > 0 for gap in value["seed_multi_background_gaps"]["original"])
        )
        for key, value in combinations.items()
    }
    boundary_conditions = {
        f"{key}_{variant}": bool(
            value["variants"][variant]["multi_background_gap"]["ci95"][0] > 0
        )
        for key, value in combinations.items()
        for variant in ("original", "dilate1")
    }
    adequacy_conditions = {
        f"{key}_{variant}": bool(
            manifest["sources"][key]["variants"][variant]["adequacy_pass"]
        )
        for key in combinations
        for variant in ("original", "dilate1")
    }
    overall_conditions = {
        "multiple_background_robustness": all(multi_background_conditions.values()),
        "boundary_robustness": all(boundary_conditions.values()),
        "control_adequacy": all(adequacy_conditions.values()),
    }

    supported = all(
        value["spatial_gradient"][contrast]["ci95"][0] > 0
        for value in combinations.values()
        for contrast in ("lesion_minus_near", "near_minus_far", "lesion_minus_random")
    )
    partial = all(
        value["spatial_gradient"][contrast]["ci95"][0] > 0
        for value in combinations.values()
        for contrast in ("lesion_minus_random", "lesion_minus_far")
    )
    spatial_verdict = "SUPPORTED" if supported else "PARTIAL" if partial else "NOT SUPPORTED"
    report = {
        "gate": "token spatial-control robustness",
        "protocol": "docs/token_spatial_controls_protocol.md",
        "protocol_amendment": "docs/token_spatial_controls_protocol_amendment.md",
        "manifest_erratum": "docs/token_spatial_controls_manifest_erratum.md",
        "inference_erratum": "docs/token_spatial_controls_inference_erratum.md",
        "manifest_summary": str(args.manifest_summary),
        "manifest_version": manifest["version"],
        "combinations": combinations,
        "decision_details": {
            "multiple_background": multi_background_conditions,
            "boundary": boundary_conditions,
            "adequacy": adequacy_conditions,
        },
        "conditions": overall_conditions,
        "verdict": "GO" if all(overall_conditions.values()) else "NO-GO",
        "spatial_gradient_verdict": spatial_verdict,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "spatial_gradient_verdict": spatial_verdict,
                "conditions": overall_conditions,
                "decision_details": report["decision_details"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
