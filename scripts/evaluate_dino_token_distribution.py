from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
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
    dino_logits_from_embeddings,
    lesion_token_mask_from_path,
    token_intervention_logits,
)
from src.lesion_grounding import file_sha256, read_rows
from src.token_distribution_diagnostic import (
    batched_replace_patch_tokens_from_donors,
    embedding_shift_diagnostics,
)
from src.token_spatial_controls import build_spatial_masks, paired_donor_mask


class DonorDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], model_id: str, cohort: str) -> None:
        self.rows = rows
        self.transform = image_transform(model_id)
        self.cohort = cohort

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = self.transform(Image.open(row["image_path"]).convert("RGB"))
        lesion = lesion_token_mask_from_path(Path(row["mask_path"])).astype(bool)
        spatial = build_spatial_masks(
            lesion,
            key=f"{self.cohort}|dino|{row['key']}|original",
            include_equal_count_controls=False,
        )
        donors = [
            paired_donor_mask(
                lesion,
                background,
                key=f"{self.cohort}|dino|{row['key']}|{pair_index}",
            )
            for pair_index, background in enumerate(spatial.backgrounds)
        ]
        return (
            image,
            torch.from_numpy(lesion.reshape(-1)),
            torch.stack(
                [torch.from_numpy(mask.reshape(-1)) for mask in spatial.backgrounds]
            ),
            torch.stack([torch.from_numpy(mask.reshape(-1)) for mask in donors]),
            int(row["label"]),
            index,
        )


@torch.inference_mode()
def evaluate_seed(model, loader, rows, device):
    output: list[dict | None] = [None] * len(rows)
    equivalence = None
    for images, lesion, backgrounds, donors, labels, indices in loader:
        images = images.to(device, non_blocking=True)
        lesion = lesion.to(device, non_blocking=True)
        backgrounds = backgrounds.to(device, non_blocking=True)
        donors = donors.to(device, non_blocking=True)
        embeddings = model.dinov2.embeddings(images)
        original_logits = dino_logits_from_embeddings(model, embeddings)
        if equivalence is None:
            direct_logits = model(pixel_values=images[:2]).logits
            reconstructed = token_intervention_logits(model, images[:2])
            equivalence = float((direct_logits - reconstructed).abs().max().item())
            if equivalence > 1e-4:
                raise RuntimeError(f"custom DINO forward mismatch: {equivalence}")
        original_probabilities = torch.softmax(original_logits.float(), dim=1)[:, 1]
        probability_maps = [
            {"original": float(probability)}
            for probability in original_probabilities.cpu().tolist()
        ]
        diagnostic_maps = []
        for batch_index in range(len(images)):
            pair_diagnostics = [
                embedding_shift_diagnostics(
                    embeddings[batch_index, 1:],
                    lesion[batch_index],
                    donors[batch_index, pair_index],
                )
                for pair_index in range(4)
            ]
            diagnostic_maps.append(
                {
                    name: float(np.mean([value[name] for value in pair_diagnostics]))
                    for name in pair_diagnostics[0]
                }
            )
        for pair_index in range(4):
            for region_name, selected in (
                ("lesion", lesion),
                ("background", backgrounds[:, pair_index]),
            ):
                replaced = batched_replace_patch_tokens_from_donors(
                    embeddings, selected, donors[:, pair_index]
                )
                logits = dino_logits_from_embeddings(model, replaced)
                probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu()
                for batch_index, probability in enumerate(probabilities.tolist()):
                    probability_maps[batch_index][
                        f"pair{pair_index}_{region_name}"
                    ] = float(probability)
        for batch_index, (label, row_index) in enumerate(
            zip(labels.tolist(), indices.tolist(), strict=True)
        ):
            output[row_index] = {
                "key": rows[row_index]["key"],
                "patient_id": rows[row_index]["patient_id"],
                "label": int(label),
                "probabilities": probability_maps[batch_index],
                "embedding_diagnostics": diagnostic_maps[batch_index],
            }
    if any(value is None for value in output):
        raise RuntimeError("missing DINO donor-token prediction")
    return [value for value in output if value is not None], float(equivalence)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate DINO with same-image background-token donors."
    )
    parser.add_argument("--cohort", choices=("breast", "bus_uclm"), required=True)
    parser.add_argument(
        "--manifest-summary",
        type=Path,
        default=Path("manifests/token_distribution_diagnostic_v1/summary.json"),
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--model", default="facebook/dinov2-base")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    key = f"dino_{args.cohort}"
    if args.manifest is None:
        args.manifest = Path(f"manifests/token_distribution_diagnostic_v1/{key}.csv")
    if args.output_dir is None:
        args.output_dir = Path(f"outputs/token_distribution_diagnostic/dino_{args.cohort}")
    summary = json.loads(args.manifest_summary.read_text(encoding="utf-8"))
    if summary["status"] != "PASS" or file_sha256(args.manifest) != summary["manifest_sha256"][key]:
        raise RuntimeError("donor-token manifest prerequisite failed")
    rows = read_rows(args.manifest)
    loader = DataLoader(
        DonorDataset(rows, args.model, args.cohort),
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
            "gate": "same-image token-replacement distribution diagnostic",
            "protocol": "docs/token_intervention_distribution_protocol.md",
            "model_family": "dino",
            "cohort": args.cohort,
            "seed": seed,
            "checkpoint": str(CHECKPOINTS[seed]),
            "manifest": str(args.manifest),
            "manifest_sha256": file_sha256(args.manifest),
            "custom_forward_max_absolute_logit_difference": equivalence,
            "predictions": predictions,
        }
        (args.output_dir / f"seed{seed}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"cohort": args.cohort, "seed": seed, "images": len(rows)}), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

