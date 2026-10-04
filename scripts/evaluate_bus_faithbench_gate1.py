from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2
from transformers import AutoModel

from src.bus_faithbench import (
    aligned_probabilities,
    binary_metrics,
    intervention_metrics,
    stratified_bootstrap_mean_interval,
)
from src.lesion_grounding import read_rows, render_variant
from src.mask_guided_model import MaskGuidedResNet18


SEEDS = (42, 43, 44)
OPERATORS = {
    "gaussian": ("lesion_blurred", "control_blurred"),
    "local_mean": ("lesion_mean_occluded", "control_mean_occluded"),
}


class VariantDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], variant: str) -> None:
        self.rows = rows
        self.variant = variant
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
        image = render_variant(self.rows[index], "full", self.variant)
        return self.transform(image), int(self.rows[index]["label"]), index


def make_loader(
    rows: list[dict[str, str]], variant: str, batch_size: int, workers: int
) -> DataLoader:
    return DataLoader(
        VariantDataset(rows, variant),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


@torch.inference_mode()
def diagnostic_predictions(
    model: nn.Module,
    family: str,
    loader: DataLoader,
    rows: list[dict[str, str]],
    device: torch.device,
) -> list[dict]:
    model.eval()
    records = []
    for images, targets, indices in loader:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = model(images.to(device, non_blocking=True))
            logits = output[0] if family == "mask_attention" else output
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


def load_diagnostic_model(
    family: str, checkpoint: Path, device: torch.device
) -> nn.Module:
    if family == "mask_attention":
        model: nn.Module = MaskGuidedResNet18(pretrained=False)
    else:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device)


def ensemble(seed_records: list[list[dict]]) -> list[dict]:
    keys = [row["key"] for row in seed_records[0]]
    if any([row["key"] for row in records] != keys for records in seed_records[1:]):
        raise ValueError("seed records are not aligned")
    return [
        dict(seed_records[0][index])
        | {
            "probability": float(
                np.mean([records[index]["probability"] for records in seed_records])
            )
        }
        for index in range(len(keys))
    ]


def operator_summary(
    original: list[dict], lesion: list[dict], control: list[dict]
) -> dict:
    first, lesion_values, labels = aligned_probabilities(original, lesion)
    _, control_values, _ = aligned_probabilities(original, control)
    lesion_changes = np.abs(lesion_values - first)
    control_changes = np.abs(control_values - first)
    gaps = lesion_changes - control_changes
    return {
        "lesion": intervention_metrics(original, lesion),
        "control": intervention_metrics(original, control),
        "lesion_specificity_gap": float(gaps.mean()),
        "lesion_specificity_gap_ci95": stratified_bootstrap_mean_interval(
            gaps, labels
        ),
    }


@torch.inference_mode()
def extract_dino_embeddings(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, list[str]]:
    embeddings = []
    keys: list[str] = []
    rows = loader.dataset.rows
    for images, _, indices in loader:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            outputs = model(pixel_values=images.to(device, non_blocking=True))
        embeddings.append(outputs.last_hidden_state[:, 0].float().cpu().numpy())
        keys.extend(rows[index]["key"] for index in indices.tolist())
    return np.concatenate(embeddings), keys


def grouped_artifact_probe(
    original: np.ndarray,
    edited: np.ndarray,
    keys: list[str],
) -> dict:
    features = np.concatenate([original, edited])
    labels = np.concatenate(
        [np.zeros(len(original), dtype=int), np.ones(len(edited), dtype=int)]
    )
    groups = np.asarray(keys + keys)
    probabilities = np.zeros(len(labels), dtype=float)
    folds = np.full(len(labels), -1, dtype=int)
    splitter = GroupKFold(n_splits=5)
    for fold, (train, test) in enumerate(splitter.split(features, labels, groups)):
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, solver="liblinear"),
        )
        classifier.fit(features[train], labels[train])
        probabilities[test] = classifier.predict_proba(features[test])[:, 1]
        folds[test] = fold
    return {
        "metrics": binary_metrics(labels.tolist(), probabilities.tolist()),
        "predictions": [
            {
                "key": key,
                "edit_label": int(label),
                "probability_edited": float(probability),
                "fold": int(fold),
            }
            for key, label, probability, fold in zip(
                groups.tolist(),
                labels.tolist(),
                probabilities.tolist(),
                folds.tolist(),
                strict=True,
            )
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test non-Telea operators and DINOv2 edit detectability."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/breast_primary_deletion.csv"),
    )
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/summary.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/bus_faithbench_gate1")
    )
    parser.add_argument("--dino-model", default="facebook/dinov2-base")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    rows = read_rows(args.manifest)
    manifest_summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if manifest_summary["status"] != "PASS" or len(rows) != 89:
        raise RuntimeError("Gate 0 manifest prerequisites are not satisfied")
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    diagnostic = {}
    templates = {
        "full_image": "outputs/lesion_grounding/full_seed{seed}/best_model.pt",
        "mask_attention": "outputs/mask_guided/attention_seed{seed}/best_model.pt",
    }
    variants = ["original"] + [variant for pair in OPERATORS.values() for variant in pair]
    loaders = {
        variant: make_loader(rows, variant, args.batch_size, args.workers)
        for variant in variants
    }
    for family, template in templates.items():
        seed_outputs = []
        for seed in SEEDS:
            model = load_diagnostic_model(
                family, Path(template.format(seed=seed)), device
            )
            predictions = {
                variant: diagnostic_predictions(model, family, loader, rows, device)
                for variant, loader in loaders.items()
            }
            seed_summary = {
                operator: operator_summary(
                    predictions["original"],
                    predictions[lesion_variant],
                    predictions[control_variant],
                )
                for operator, (lesion_variant, control_variant) in OPERATORS.items()
            }
            seed_outputs.append(
                {"seed": seed, "predictions": predictions, "operators": seed_summary}
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                json.dumps({"family": family, "seed": seed, "operators": seed_summary}),
                flush=True,
            )
        ensemble_predictions = {
            variant: ensemble([entry["predictions"][variant] for entry in seed_outputs])
            for variant in variants
        }
        diagnostic[family] = {
            "seeds": seed_outputs,
            "ensemble": {
                operator: operator_summary(
                    ensemble_predictions["original"],
                    ensemble_predictions[lesion_variant],
                    ensemble_predictions[control_variant],
                )
                for operator, (lesion_variant, control_variant) in OPERATORS.items()
            },
        }

    dino = AutoModel.from_pretrained(
        args.dino_model, local_files_only=True
    ).to(device).eval()
    original_embeddings, keys = extract_dino_embeddings(
        dino, loaders["original"], device
    )
    artifact_probes = {}
    embedding_payload = {"keys": np.asarray(keys), "original": original_embeddings}
    for operator, (_, control_variant) in OPERATORS.items():
        edited_embeddings, edited_keys = extract_dino_embeddings(
            dino, loaders[control_variant], device
        )
        if edited_keys != keys:
            raise ValueError("DINOv2 embedding keys are not aligned")
        artifact_probes[operator] = grouped_artifact_probe(
            original_embeddings, edited_embeddings, keys
        )
        embedding_payload[operator] = edited_embeddings
    np.savez_compressed(args.output_dir / "dinov2_embeddings.npz", **embedding_payload)
    del dino
    if device.type == "cuda":
        torch.cuda.empty_cache()

    operator_decisions = {}
    for operator in OPERATORS:
        family_conditions = {}
        all_seed_gaps = []
        for family in templates:
            summary = diagnostic[family]["ensemble"][operator]
            all_seed_gaps.extend(
                entry["operators"][operator]["lesion_specificity_gap"]
                for entry in diagnostic[family]["seeds"]
            )
            family_conditions[family] = bool(
                summary["lesion_specificity_gap"] >= 0.02
                and summary["lesion_specificity_gap_ci95"][0] > 0
                and summary["control"]["mean_absolute_probability_change"] <= 0.05
            )
        artifact_auroc = artifact_probes[operator]["metrics"]["auroc"]
        operator_decisions[operator] = {
            "family_conditions": family_conditions,
            "all_seed_gaps_positive": all(value > 0 for value in all_seed_gaps),
            "artifact_auroc": artifact_auroc,
            "artifact_condition": artifact_auroc <= 0.65,
        }
        operator_decisions[operator]["eligible"] = bool(
            all(family_conditions.values())
            and operator_decisions[operator]["all_seed_gaps_positive"]
            and operator_decisions[operator]["artifact_condition"]
        )
    report = {
        "gate": "BUS-FaithBench intervention-validity Gate 1",
        "protocol": "docs/bus_faithbench_gate1_protocol.md",
        "cases": len(rows),
        "diagnostic": diagnostic,
        "artifact_probes": artifact_probes,
        "operator_decisions": operator_decisions,
        "verdict": "GO"
        if any(value["eligible"] for value in operator_decisions.values())
        else "NO-GO",
        "arguments": vars(args)
        | {
            "manifest": str(args.manifest),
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
                "operator_decisions": operator_decisions,
                "ensemble": {
                    family: value["ensemble"] for family, value in diagnostic.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
