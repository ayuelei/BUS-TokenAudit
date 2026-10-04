from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from src.bus_faithbench import (
    aligned_probabilities,
    binary_metrics,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)
from src.lesion_grounding import label_relation_donors, read_rows, render_variant
from src.mask_guided_model import MaskGuidedResNet18


SEEDS = (42, 43, 44)


class VariantDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        input_mode: str,
        variant: str,
        donors: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.rows = rows
        self.input_mode = input_mode
        self.variant = variant
        self.donors = donors or {}
        normalization = ResNet18_Weights.DEFAULT.transforms()
        self.transform = v2.Compose(
            [
                v2.Resize((224, 224), antialias=True),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=normalization.mean, std=normalization.std),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        row = self.rows[index]
        image = render_variant(
            row,
            self.input_mode,
            self.variant,
            donor=self.donors.get(row["key"]),
        )
        return self.transform(image), int(row["label"]), index


def make_loader(
    rows: list[dict[str, str]],
    input_mode: str,
    variant: str,
    donors: dict[str, dict[str, str]] | None,
    batch_size: int,
    workers: int,
) -> DataLoader:
    return DataLoader(
        VariantDataset(rows, input_mode, variant, donors),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def predict(
    model: nn.Module,
    model_family: str,
    loader: DataLoader,
    rows: list[dict[str, str]],
    device: torch.device,
) -> list[dict]:
    model.eval()
    records = []
    for images, targets, indices in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = model(images)
            logits = output[0] if model_family == "mask_attention" else output
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
        for target, row_index, probability in zip(
            targets.tolist(), indices.tolist(), probabilities, strict=True
        ):
            row = rows[row_index]
            records.append(
                {
                    "key": row["key"],
                    "patient_id": row["patient_id"],
                    "label": int(target),
                    "probability": probability,
                }
            )
    return records


def load_model(family: str, checkpoint: Path, device: torch.device) -> nn.Module:
    if family == "mask_attention":
        model: nn.Module = MaskGuidedResNet18(pretrained=False)
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def evaluate_family_seed(
    family: str,
    checkpoint: Path,
    all_rows: list[dict[str, str]],
    primary_rows: list[dict[str, str]],
    device: torch.device,
    batch_size: int,
    workers: int,
) -> dict:
    model = load_model(family, checkpoint, device)
    input_mode = "roi" if family == "oracle_roi" else "full"
    donors = {
        relation: label_relation_donors(all_rows, relation)
        for relation in ("same", "opposite")
    }
    all_predictions = {}
    for variant in ("original", "background_swap_same", "background_swap_opposite"):
        selected = donors["same"] if variant.endswith("same") else donors["opposite"] if variant.endswith("opposite") else None
        loader = make_loader(
            all_rows, input_mode, variant, selected, batch_size, workers
        )
        all_predictions[variant] = predict(model, family, loader, all_rows, device)
    primary_predictions = {}
    for variant in ("original", "lesion_removed", "control_removed"):
        loader = make_loader(
            primary_rows, input_mode, variant, None, batch_size, workers
        )
        primary_predictions[variant] = predict(
            model, family, loader, primary_rows, device
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    labels = [row["label"] for row in all_predictions["original"]]
    probabilities = [row["probability"] for row in all_predictions["original"]]
    return {
        "checkpoint": str(checkpoint),
        "original_metrics": binary_metrics(labels, probabilities) | {"n": len(labels)},
        "all_predictions": all_predictions,
        "primary_predictions": primary_predictions,
        "all_interventions": {
            variant: intervention_metrics(all_predictions["original"], records)
            for variant, records in all_predictions.items()
            if variant != "original"
        },
        "primary_interventions": {
            variant: intervention_metrics(primary_predictions["original"], records)
            for variant, records in primary_predictions.items()
            if variant != "original"
        },
        "donor_map": {
            relation: {key: donor["key"] for key, donor in mapping.items()}
            for relation, mapping in donors.items()
        },
    }


def ensemble_records(seed_results: list[dict], group: str, variant: str) -> list[dict]:
    prediction_sets = [result[group][variant] for result in seed_results]
    keys = [row["key"] for row in prediction_sets[0]]
    for records in prediction_sets[1:]:
        if [row["key"] for row in records] != keys:
            raise ValueError("seed predictions are not aligned")
    ensemble = []
    for index, template in enumerate(prediction_sets[0]):
        ensemble.append(
            dict(template)
            | {
                "probability": float(
                    np.mean([records[index]["probability"] for records in prediction_sets])
                )
            }
        )
    return ensemble


def summarize_family(seed_results: list[dict]) -> dict:
    all_predictions = {
        variant: ensemble_records(seed_results, "all_predictions", variant)
        for variant in ("original", "background_swap_same", "background_swap_opposite")
    }
    primary_predictions = {
        variant: ensemble_records(seed_results, "primary_predictions", variant)
        for variant in ("original", "lesion_removed", "control_removed")
    }
    labels = [row["label"] for row in all_predictions["original"]]
    original_metrics = binary_metrics(
        labels, [row["probability"] for row in all_predictions["original"]]
    ) | {"n": len(labels)}
    original, lesion, primary_labels = aligned_probabilities(
        primary_predictions["original"], primary_predictions["lesion_removed"]
    )
    _, control, _ = aligned_probabilities(
        primary_predictions["original"], primary_predictions["control_removed"]
    )
    lesion_changes = np.abs(lesion - original)
    control_changes = np.abs(control - original)
    specificity = lesion_changes - control_changes
    control_mean = float(control_changes.mean())
    lesion_mean = float(lesion_changes.mean())
    deletion_original_metrics = binary_metrics(
        primary_labels.tolist(), original.tolist()
    )
    deletion_intervention_metrics = binary_metrics(
        primary_labels.tolist(), lesion.tolist()
    )
    return {
        "original_metrics": original_metrics,
        "seed_original_metrics": [result["original_metrics"] for result in seed_results],
        "all_interventions": {
            variant: intervention_metrics(all_predictions["original"], records)
            for variant, records in all_predictions.items()
            if variant != "original"
        },
        "primary_interventions": {
            variant: intervention_metrics(primary_predictions["original"], records)
            for variant, records in primary_predictions.items()
            if variant != "original"
        },
        "lesion_specificity_gap": float(specificity.mean()),
        "lesion_specificity_gap_ci95": stratified_bootstrap_mean_interval(
            specificity, primary_labels
        ),
        "lesion_control_ratio": lesion_mean / control_mean if control_mean else float("inf"),
        "deletion_auroc_drop": deletion_original_metrics["auroc"]
        - deletion_intervention_metrics["auroc"],
        "primary_original_metrics": deletion_original_metrics,
        "primary_lesion_removed_metrics": deletion_intervention_metrics,
        "ensemble_predictions": {
            "all": all_predictions,
            "primary": primary_predictions,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate BUS-FaithBench Gate 0 on frozen BrEaST data."
    )
    parser.add_argument(
        "--all-manifest",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/breast_all.csv"),
    )
    parser.add_argument(
        "--primary-manifest",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/breast_primary_deletion.csv"),
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/summary.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/bus_faithbench_gate0")
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    all_rows = read_rows(args.all_manifest)
    primary_rows = read_rows(args.primary_manifest)
    manifest_summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest_summary["status"] != "PASS":
        raise RuntimeError("manifest/contamination gate did not pass")
    device = torch.device(args.device)
    checkpoint_templates = {
        "full_image": "outputs/lesion_grounding/full_seed{seed}/best_model.pt",
        "mask_attention": "outputs/mask_guided/attention_seed{seed}/best_model.pt",
        "oracle_roi": "outputs/lesion_grounding/roi_seed{seed}/best_model.pt",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    family_seed_results = {}
    for family, template in checkpoint_templates.items():
        family_seed_results[family] = []
        for seed in SEEDS:
            checkpoint = Path(template.format(seed=seed))
            result = evaluate_family_seed(
                family,
                checkpoint,
                all_rows,
                primary_rows,
                device,
                args.batch_size,
                args.workers,
            )
            family_seed_results[family].append(result)
            destination = args.output_dir / f"{family}_seed{seed}.json"
            destination.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(
                json.dumps(
                    {
                        "family": family,
                        "seed": seed,
                        "auroc": result["original_metrics"]["auroc"],
                    }
                ),
                flush=True,
            )

    families = {
        family: summarize_family(results)
        for family, results in family_seed_results.items()
    }
    full_original, full_swap, labels = aligned_probabilities(
        families["full_image"]["ensemble_predictions"]["all"]["original"],
        families["full_image"]["ensemble_predictions"]["all"]["background_swap_same"],
    )
    roi_original, roi_swap, roi_labels = aligned_probabilities(
        families["oracle_roi"]["ensemble_predictions"]["all"]["original"],
        families["oracle_roi"]["ensemble_predictions"]["all"]["background_swap_same"],
    )
    if not np.array_equal(labels, roi_labels):
        raise ValueError("full and ROI labels are not aligned")
    background_difference = np.abs(full_swap - full_original) - np.abs(
        roi_swap - roi_original
    )
    background_comparison = {
        "full_minus_roi_mean_absolute_change": float(background_difference.mean()),
        "ci95": stratified_bootstrap_mean_interval(background_difference, labels),
    }

    diagnostic_pass = sum(
        summary["original_metrics"]["auroc"] >= 0.70
        for summary in families.values()
    ) >= 2
    lesion_conditions = {}
    for family in ("full_image", "mask_attention"):
        summary = families[family]
        control_change = summary["primary_interventions"]["control_removed"][
            "mean_absolute_probability_change"
        ]
        lesion_conditions[family] = bool(
            summary["lesion_specificity_gap"] >= 0.05
            and summary["lesion_specificity_gap_ci95"][0] > 0
            and summary["lesion_control_ratio"] >= 2.0
            and control_change <= 0.05
        )
    roi_background = families["oracle_roi"]["all_interventions"][
        "background_swap_same"
    ]["mean_absolute_probability_change"]
    background_pass = bool(
        roi_background <= 0.02
        and background_comparison["full_minus_roi_mean_absolute_change"] >= 0.03
        and background_comparison["ci95"][0] > 0
    )
    conditions = {
        "manifest_and_size": manifest_summary["status"] == "PASS",
        "diagnostic_signal": diagnostic_pass,
        "full_image_lesion_specificity": lesion_conditions["full_image"],
        "mask_attention_lesion_specificity": lesion_conditions["mask_attention"],
        "roi_background_discrimination": background_pass,
    }
    report = {
        "gate": "BUS-FaithBench Gate 0",
        "protocol": "docs/bus_faithbench_gate0_protocol.md",
        "external_cohort": "BrEaST-Lesions",
        "manifest_summary": manifest_summary,
        "families": families,
        "background_comparison": background_comparison,
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "arguments": vars(args)
        | {
            "all_manifest": str(args.all_manifest),
            "primary_manifest": str(args.primary_manifest),
            "manifest_summary": str(args.manifest_summary),
            "output_dir": str(args.output_dir),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "conditions": conditions,
                "family_auroc": {
                    family: summary["original_metrics"]["auroc"]
                    for family, summary in families.items()
                },
                "lesion_specificity_gap": {
                    family: summary["lesion_specificity_gap"]
                    for family, summary in families.items()
                },
                "same_label_background_change": {
                    family: summary["all_interventions"]["background_swap_same"][
                        "mean_absolute_probability_change"
                    ]
                    for family, summary in families.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
