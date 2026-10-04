from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.bus_faithbench import binary_metrics
from src.token_distribution_analysis import (
    donor_effect_summary,
    embedding_diagnostic_summary,
    ensemble_distribution_predictions,
)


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize same-image token-replacement distribution diagnostic."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("outputs/token_distribution_diagnostic"),
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_distribution_diagnostic_v1/summary.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/token_distribution_diagnostic/results.json"),
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest["status"] != "PASS":
        raise RuntimeError("donor-token manifest did not pass")

    combinations = {}
    for model, cohort in COMBINATIONS:
        reports = [
            json.loads(
                result_path(args.input_root, model, cohort, seed).read_text(
                    encoding="utf-8"
                )
            )
            for seed in SEEDS
        ]
        if [report["seed"] for report in reports] != list(SEEDS):
            raise ValueError("seed report mismatch")
        seed_predictions = [report["predictions"] for report in reports]
        ensemble = ensemble_distribution_predictions(seed_predictions)
        labels = [row["label"] for row in ensemble]
        original = [row["probabilities"]["original"] for row in ensemble]
        key = f"{model}_{cohort}"
        combinations[key] = {
            "model_family": model,
            "cohort": cohort,
            "original_metrics": binary_metrics(labels, original),
            "donor_effects": donor_effect_summary(ensemble),
            "embedding_diagnostics": embedding_diagnostic_summary(ensemble),
            "seed_median_paired_gaps": [
                donor_effect_summary(predictions)["median_paired_gap"]["mean"]
                for predictions in seed_predictions
            ],
            "forward_equivalence": [
                report.get("custom_forward_max_absolute_logit_difference")
                if model == "dino"
                else report.get("custom_forward_max_absolute_class_logit_difference")
                for report in reports
            ],
            "source_files": [
                str(result_path(args.input_root, model, cohort, seed))
                for seed in SEEDS
            ],
        }

    effect_conditions = {
        key: bool(
            value["donor_effects"]["median_paired_gap"]["ci95"][0] > 0
            and all(gap > 0 for gap in value["seed_median_paired_gaps"])
        )
        for key, value in combinations.items()
    }
    adequacy_conditions = {
        key: bool(manifest["sources"][key]["eligible"]["adequacy_pass"])
        for key in combinations
    }
    equivalence_conditions = {
        key: all(
            difference is not None and difference <= 1e-4
            for difference in combination["forward_equivalence"]
        )
        for key, combination in combinations.items()
    }
    conditions = {
        "same_image_donor_replication": all(effect_conditions.values()),
        "sample_adequacy": all(adequacy_conditions.values()),
        "forward_equivalence": all(equivalence_conditions.values()),
    }
    report = {
        "gate": "same-image token-replacement distribution diagnostic",
        "protocol": "docs/token_intervention_distribution_protocol.md",
        "manifest_summary": str(args.manifest_summary),
        "manifest_version": manifest["version"],
        "combinations": combinations,
        "decision_details": {
            "effects": effect_conditions,
            "adequacy": adequacy_conditions,
            "forward_equivalence": equivalence_conditions,
        },
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "conditions": conditions,
                "decision_details": report["decision_details"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
