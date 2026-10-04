from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.bus_faithbench import (
    aligned_probabilities,
    binary_metrics,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)
from src.dino_token_faithfulness import (
    token_intervention_logits,
    token_masks_from_path,
)
from src.lesion_grounding import read_rows


SEEDS = (42, 43, 44)
CHECKPOINTS = {
    42: Path("outputs/dinov2_base_last2_fulltrain/best_model.pt"),
    43: Path("outputs/dinov2_base_last2_fulltrain_seed43/best_model.pt"),
    44: Path("outputs/dinov2_base_last2_fulltrain_seed44/best_model.pt"),
}


def image_transform(model_id: str) -> v2.Compose:
    processor = AutoImageProcessor.from_pretrained(
        model_id, use_fast=False, local_files_only=True
    )
    crop = processor.crop_size
    height = int(crop.get("height", 224))
    width = int(crop.get("width", 224))
    return v2.Compose(
        [
            v2.Resize(
                (height, width),
                interpolation=InterpolationMode.BICUBIC,
                antialias=True,
            ),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=processor.image_mean, std=processor.image_std),
        ]
    )


class ImageDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], transform: v2.Compose) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image = Image.open(self.rows[index]["image_path"]).convert("RGB")
        return self.transform(image), int(self.rows[index]["label"]), index


class TokenDataset(ImageDataset):
    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        image, label, _ = super().__getitem__(index)
        lesion, control = token_masks_from_path(
            Path(self.rows[index]["mask_path"])
        )
        return (
            image,
            torch.from_numpy(lesion.reshape(-1)),
            torch.from_numpy(control.reshape(-1)),
            label,
            index,
        )


def make_loader(
    dataset: Dataset, batch_size: int, workers: int
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def load_model(
    model_id: str, checkpoint: Path, device: torch.device
) -> torch.nn.Module:
    model = AutoModelForImageClassification.from_pretrained(
        model_id,
        num_labels=2,
        id2label={0: "Benign", 1: "Malignant"},
        label2id={"Benign": 0, "Malignant": 1},
        ignore_mismatched_sizes=True,
        local_files_only=True,
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


@torch.inference_mode()
def predict_original(
    model: torch.nn.Module,
    loader: DataLoader,
    rows: list[dict[str, str]],
    device: torch.device,
) -> list[dict]:
    records = []
    for images, targets, indices in loader:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            logits = model(pixel_values=images.to(device, non_blocking=True)).logits
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
        for target, index, probability in zip(
            targets.tolist(), indices.tolist(), probabilities, strict=True
        ):
            records.append(
                {
                    "key": rows[index]["key"],
                    "patient_id": rows[index]["patient_id"],
                    "label": int(target),
                    "probability": probability,
                }
            )
    return records


@torch.inference_mode()
def predict_interventions(
    model: torch.nn.Module,
    loader: DataLoader,
    rows: list[dict[str, str]],
    device: torch.device,
) -> tuple[dict[str, list[dict]], float]:
    conditions: dict[str, list[dict]] = {
        name: []
        for name in (
            "lesion_mean",
            "control_mean",
            "lesion_zero",
            "control_zero",
        )
    }
    equivalence_max = 0.0
    equivalence_checked = False
    for images, lesion, control, targets, indices in loader:
        images = images.to(device, non_blocking=True)
        lesion = lesion.to(device, non_blocking=True)
        control = control.to(device, non_blocking=True)
        if not equivalence_checked:
            direct = model(pixel_values=images[:2]).logits
            reconstructed = token_intervention_logits(model, images[:2])
            equivalence_max = float((direct - reconstructed).abs().max().item())
            equivalence_checked = True
        masks = {"lesion": lesion, "control": control}
        for region, token_mask in masks.items():
            for replacement in ("mean", "zero"):
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    logits = token_intervention_logits(
                        model, images, token_mask, replacement
                    )
                probabilities = (
                    torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
                )
                key = f"{region}_{replacement}"
                for target, index, probability in zip(
                    targets.tolist(), indices.tolist(), probabilities, strict=True
                ):
                    conditions[key].append(
                        {
                            "key": rows[index]["key"],
                            "patient_id": rows[index]["patient_id"],
                            "label": int(target),
                            "probability": probability,
                        }
                    )
    return conditions, equivalence_max


def ensemble(seed_records: list[list[dict]]) -> list[dict]:
    keys = [row["key"] for row in seed_records[0]]
    if any([row["key"] for row in records] != keys for records in seed_records[1:]):
        raise ValueError("seed predictions are not aligned")
    return [
        dict(seed_records[0][index])
        | {
            "probability": float(
                np.mean([records[index]["probability"] for records in seed_records])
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
        description="Audit DINOv2 diagnosis through internal lesion-token interventions."
    )
    parser.add_argument(
        "--all-manifest",
        type=Path,
        default=Path("manifests/dino_token_gate_v1/breast_all.csv"),
    )
    parser.add_argument(
        "--eligible-manifest",
        type=Path,
        default=Path("manifests/dino_token_gate_v1/breast_token_eligible.csv"),
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/dino_token_gate_v1/summary.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/dino_token_gate")
    )
    parser.add_argument("--model", default="facebook/dinov2-base")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--protocol", default="docs/dino_token_faithfulness_gate_protocol.md"
    )
    parser.add_argument("--gate-name", default="DINOv2 token-faithfulness Gate")
    args = parser.parse_args()

    all_rows = read_rows(args.all_manifest)
    eligible_rows = read_rows(args.eligible_manifest)
    manifest_summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest_summary["status"] != "PASS":
        raise RuntimeError("contamination or token-eligibility prerequisite failed")
    device = torch.device(args.device)
    transform = image_transform(args.model)
    all_loader = make_loader(
        ImageDataset(all_rows, transform), args.batch_size, args.workers
    )
    eligible_loader = make_loader(
        TokenDataset(eligible_rows, transform), args.batch_size, args.workers
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []
    for seed in SEEDS:
        model = load_model(args.model, CHECKPOINTS[seed], device)
        all_original = predict_original(model, all_loader, all_rows, device)
        eligible_keys = {row["key"] for row in eligible_rows}
        by_key = {row["key"]: row for row in all_original}
        eligible_original = [by_key[row["key"]] for row in eligible_rows]
        if set(by_key) & eligible_keys != eligible_keys:
            raise ValueError("eligible cases are missing from original predictions")
        interventions, equivalence_max = predict_interventions(
            model, eligible_loader, eligible_rows, device
        )
        if equivalence_max > 1e-4:
            raise RuntimeError(
                f"custom DINOv2 forward differs from standard forward: {equivalence_max}"
            )
        comparisons = {
            replacement: comparison_summary(
                eligible_original,
                interventions[f"lesion_{replacement}"],
                interventions[f"control_{replacement}"],
            )
            for replacement in ("mean", "zero")
        }
        result = {
            "seed": seed,
            "checkpoint": str(CHECKPOINTS[seed]),
            "all_original": all_original,
            "eligible_original": eligible_original,
            "interventions": interventions,
            "all_original_metrics": binary_metrics(
                [row["label"] for row in all_original],
                [row["probability"] for row in all_original],
            ),
            "comparisons": comparisons,
            "custom_forward_max_absolute_logit_difference": equivalence_max,
        }
        seed_results.append(result)
        (args.output_dir / f"seed{seed}.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "seed": seed,
                    "original_auroc": result["all_original_metrics"]["auroc"],
                    "comparisons": comparisons,
                }
            ),
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    all_ensemble = ensemble([result["all_original"] for result in seed_results])
    eligible_ensemble = ensemble(
        [result["eligible_original"] for result in seed_results]
    )
    intervention_ensembles = {
        condition: ensemble(
            [result["interventions"][condition] for result in seed_results]
        )
        for condition in (
            "lesion_mean",
            "control_mean",
            "lesion_zero",
            "control_zero",
        )
    }
    ensemble_comparisons = {
        replacement: comparison_summary(
            eligible_ensemble,
            intervention_ensembles[f"lesion_{replacement}"],
            intervention_ensembles[f"control_{replacement}"],
        )
        for replacement in ("mean", "zero")
    }
    original_metrics = binary_metrics(
        [row["label"] for row in all_ensemble],
        [row["probability"] for row in all_ensemble],
    )
    mean_seed_gaps = [
        result["comparisons"]["mean"]["lesion_specificity_gap"]
        for result in seed_results
    ]
    zero_seed_gaps = [
        result["comparisons"]["zero"]["lesion_specificity_gap"]
        for result in seed_results
    ]
    conditions = {
        "audit_and_size": manifest_summary["status"] == "PASS",
        "diagnostic_signal": original_metrics["auroc"] >= 0.70,
        "mean_specificity": bool(
            ensemble_comparisons["mean"]["lesion_specificity_gap"] >= 0.02
            and ensemble_comparisons["mean"]["lesion_specificity_gap_ci95"][0] > 0
            and all(value > 0 for value in mean_seed_gaps)
        ),
        "differential_auroc_loss": ensemble_comparisons["mean"][
            "differential_auroc_loss"
        ]
        >= 0.03,
        "zero_sensitivity": bool(
            ensemble_comparisons["zero"]["lesion_specificity_gap_ci95"][0] > 0
            and all(value > 0 for value in zero_seed_gaps)
        ),
    }
    report = {
        "gate": args.gate_name,
        "protocol": args.protocol,
        "manifest_summary": manifest_summary,
        "all_original_metrics": original_metrics,
        "ensemble_comparisons": ensemble_comparisons,
        "seed_gaps": {"mean": mean_seed_gaps, "zero": zero_seed_gaps},
        "conditions": conditions,
        "verdict": "GO" if all(conditions.values()) else "NO-GO",
        "ensemble_predictions": {
            "all_original": all_ensemble,
            "eligible_original": eligible_ensemble,
            "interventions": intervention_ensembles,
        },
        "arguments": vars(args)
        | {
            "all_manifest": str(args.all_manifest),
            "eligible_manifest": str(args.eligible_manifest),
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
                "all_original_metrics": original_metrics,
                "ensemble_comparisons": ensemble_comparisons,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
