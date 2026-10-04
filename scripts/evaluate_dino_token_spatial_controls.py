from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from scripts.evaluate_dino_token_faithfulness_gate import (
    CHECKPOINTS,
    SEEDS,
    image_transform,
    load_model,
)
from src.dino_token_faithfulness import (
    lesion_token_mask_from_path,
    token_intervention_logits,
)
from src.lesion_grounding import file_sha256, read_rows
from src.token_spatial_controls import BOUNDARY_VARIANTS, condition_masks


CONDITIONS = tuple(
    f"{variant}_{suffix}"
    for variant in BOUNDARY_VARIANTS
    for suffix in ("lesion", "background0", "background1", "background2", "background3")
) + (
    "original_near",
    "original_far",
    "original_random0",
    "original_random1",
    "original_random2",
    "original_random3",
)


class SpatialDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], model_id: str, cohort: str) -> None:
        self.rows = rows
        self.transform = image_transform(model_id)
        self.cohort = cohort

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        row = self.rows[index]
        image = self.transform(Image.open(row["image_path"]).convert("RGB"))
        lesion = lesion_token_mask_from_path(Path(row["mask_path"])).astype(bool)
        eligibility = {
            variant: row[f"{variant}_eligible"] == "1"
            for variant in BOUNDARY_VARIANTS
        }
        masks = condition_masks(
            lesion,
            key=f"{self.cohort}|dino|{row['key']}",
            eligibility=eligibility,
        )
        stacked = []
        valid = []
        for condition in CONDITIONS:
            if condition in masks:
                stacked.append(torch.from_numpy(masks[condition].reshape(-1)))
                valid.append(True)
            else:
                stacked.append(torch.zeros(lesion.size, dtype=torch.bool))
                valid.append(False)
        return (
            image,
            torch.stack(stacked),
            torch.tensor(valid, dtype=torch.bool),
            int(row["label"]),
            index,
        )


@torch.inference_mode()
def evaluate_seed(
    model: torch.nn.Module,
    loader: DataLoader,
    rows: list[dict[str, str]],
    device: torch.device,
) -> tuple[list[dict], float]:
    results: list[dict | None] = [None] * len(rows)
    equivalence: float | None = None
    for images, masks, valid, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        valid = valid.to(device, non_blocking=True)
        if equivalence is None:
            direct = model(pixel_values=images[:2]).logits
            reconstructed = token_intervention_logits(model, images[:2])
            equivalence = float((direct - reconstructed).abs().max().item())
            if equivalence > 1e-4:
                raise RuntimeError(f"custom DINO forward mismatch: {equivalence}")
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            original_logits = model(pixel_values=images).logits
        original_probabilities = torch.softmax(original_logits.float(), dim=1)[
            :, 1
        ].cpu()
        batch_probabilities: list[dict[str, float]] = [
            {"original": float(value)} for value in original_probabilities
        ]
        for condition_index, condition in enumerate(CONDITIONS):
            selected = torch.nonzero(
                valid[:, condition_index], as_tuple=False
            ).flatten()
            if not len(selected):
                continue
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = token_intervention_logits(
                    model,
                    images[selected],
                    masks[selected, condition_index],
                    "mean",
                )
            probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu()
            for local_index, probability in zip(
                selected.cpu().tolist(), probabilities.tolist(), strict=True
            ):
                batch_probabilities[local_index][condition] = float(probability)
        for local_index, (label, row_index) in enumerate(
            zip(labels.tolist(), indices.tolist(), strict=True)
        ):
            results[row_index] = {
                "key": rows[row_index]["key"],
                "patient_id": rows[row_index]["patient_id"],
                "label": int(label),
                "probabilities": batch_probabilities[local_index],
            }
    if any(row is None for row in results):
        raise RuntimeError("missing DINO spatial-control prediction")
    return [row for row in results if row is not None], float(equivalence)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run DINO hidden-token spatial-control robustness interventions."
    )
    parser.add_argument("--cohort", choices=("breast", "bus_uclm"), required=True)
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_spatial_controls_v3/summary.json"),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="facebook/dinov2-base")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if args.manifest is None:
        args.manifest = Path(
            f"manifests/token_spatial_controls_v3/dino_{args.cohort}.csv"
        )
    if args.output_dir is None:
        args.output_dir = Path(
            f"outputs/token_spatial_controls_v4/dino_{args.cohort}"
        )
    summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    source = summary["sources"][f"dino_{args.cohort}"]
    if summary["status"] != "PASS":
        raise RuntimeError("spatial-control manifest did not pass")
    if file_sha256(args.manifest) != summary["manifest_sha256"][f"dino_{args.cohort}"]:
        raise RuntimeError("DINO spatial-control manifest hash mismatch")

    rows = read_rows(args.manifest)
    dataset = SpatialDataset(rows, args.model, args.cohort)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
    )
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        model = load_model(args.model, CHECKPOINTS[seed], device)
        predictions, equivalence = evaluate_seed(model, loader, rows, device)
        report = {
            "gate": "token spatial-control robustness",
            "protocol": "docs/token_spatial_controls_protocol.md",
            "protocol_amendment": "docs/token_spatial_controls_protocol_amendment.md",
            "model_family": "dino",
            "cohort": args.cohort,
            "seed": seed,
            "checkpoint": str(CHECKPOINTS[seed]),
            "manifest": str(args.manifest),
            "manifest_sha256": file_sha256(args.manifest),
            "manifest_source_summary": source,
            "custom_forward_max_absolute_logit_difference": equivalence,
            "predictions": predictions,
        }
        (args.output_dir / f"seed{seed}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {"cohort": args.cohort, "seed": seed, "images": len(predictions)}
            ),
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
