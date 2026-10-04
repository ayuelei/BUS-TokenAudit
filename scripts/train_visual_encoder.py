from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode, v2
from transformers import AutoImageProcessor, AutoModelForImageClassification

from src.buscot_data import balanced_limit, read_manifest
from src.visual_training import UltrasoundDataset, binary_metrics


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict, list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    total_loss = 0.0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(pixel_values=images).logits
            loss = nn.functional.cross_entropy(logits, targets)
        total_loss += float(loss.item()) * len(targets)
        probabilities.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
        labels.extend(targets.cpu().tolist())
    metrics = binary_metrics(labels, probabilities)
    metrics["loss"] = total_loss / len(labels)
    metrics["n"] = len(labels)
    return metrics, labels, probabilities


def make_transforms(model_id: str) -> tuple[v2.Compose, v2.Compose]:
    processor = AutoImageProcessor.from_pretrained(model_id, use_fast=False)
    crop = processor.crop_size
    height = int(crop.get("height", 224))
    width = int(crop.get("width", 224))
    normalize = v2.Normalize(mean=processor.image_mean, std=processor.image_std)
    common_tail = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        normalize,
    ]
    train = v2.Compose([
        v2.Resize((height, width), interpolation=InterpolationMode.BICUBIC, antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomAffine(
            degrees=5,
            translate=(0.03, 0.03),
            scale=(0.95, 1.05),
            interpolation=InterpolationMode.BILINEAR,
        ),
        *common_tail,
    ])
    validation = v2.Compose([
        v2.Resize((height, width), interpolation=InterpolationMode.BICUBIC, antialias=True),
        *common_tail,
    ])
    return train, validation


def make_loader(
    rows: list[dict[str, str]],
    transform: v2.Compose,
    batch_size: int,
    workers: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    return DataLoader(
        UltrasoundDataset(rows, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed) if shuffle else None,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained visual foundation encoder on the BUS-CoT pilot split."
    )
    parser.add_argument("--model", default="facebook/dinov2-small")
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/buscot_lora_v1/train.csv"))
    parser.add_argument("--val-manifest", type=Path, default=Path("manifests/buscot_lora_v1/val.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dinov2_small_pilot"))
    parser.add_argument("--max-train-samples", type=int, default=512)
    parser.add_argument(
        "--selection-val-samples",
        type=int,
        default=128,
        help="Subset used for epoch selection; final metrics always use the complete validation manifest.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-learning-rate", type=float, default=3e-5)
    parser.add_argument("--head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--train-last-blocks",
        type=int,
        default=-1,
        help=(
            "Number of final encoder blocks to train. -1 trains the complete backbone; "
            "0 is a true linear probe."
        ),
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_train_rows = read_manifest(args.train_manifest)
    full_val_rows = read_manifest(args.val_manifest)
    train_rows = balanced_limit(all_train_rows, args.max_train_samples, args.seed)
    selection_rows = balanced_limit(full_val_rows, args.selection_val_samples, args.seed + 1)
    if {row["patient_id"] for row in train_rows} & {row["patient_id"] for row in full_val_rows}:
        raise ValueError("patient leakage between training and validation manifests")

    train_transform, val_transform = make_transforms(args.model)
    train_loader = make_loader(
        train_rows, train_transform, args.batch_size, args.workers, True, args.seed
    )
    selection_loader = make_loader(
        selection_rows, val_transform, args.batch_size, args.workers, False, args.seed
    )
    full_val_loader = make_loader(
        full_val_rows, val_transform, args.batch_size, args.workers, False, args.seed
    )

    model = AutoModelForImageClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "Benign", 1: "Malignant"},
        label2id={"Benign": 0, "Malignant": 1},
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    if args.train_last_blocks >= 0:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        if args.train_last_blocks:
            if args.train_last_blocks > len(model.dinov2.encoder.layer):
                raise ValueError("train-last-blocks exceeds the number of encoder blocks")
            for block in model.dinov2.encoder.layer[-args.train_last_blocks:]:
                for parameter in block.parameters():
                    parameter.requires_grad = True
            for parameter in model.dinov2.layernorm.parameters():
                parameter.requires_grad = True
    head_parameters = []
    backbone_parameters = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (head_parameters if name.startswith("classifier") else backbone_parameters).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_parameters, "lr": args.backbone_learning_rate},
            {"params": head_parameters, "lr": args.head_learning_rate},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_auroc = -1.0
    started = time.time()
    checkpoint = args.output_dir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=images).logits
                loss = nn.functional.cross_entropy(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            total_loss += float(loss.item()) * len(targets)
            total_examples += len(targets)
        selection_metrics, _, _ = evaluate(model, selection_loader, device)
        entry = {
            "epoch": epoch,
            "train_loss": total_loss / total_examples,
            "backbone_learning_rate": optimizer.param_groups[0]["lr"],
            "head_learning_rate": optimizer.param_groups[1]["lr"],
            "selection_val": selection_metrics,
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if selection_metrics["auroc"] > best_auroc:
            best_auroc = selection_metrics["auroc"]
            torch.save(model.state_dict(), checkpoint)
        scheduler.step()

    best = max(history, key=lambda item: item["selection_val"]["auroc"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    full_metrics, labels, probabilities = evaluate(model, full_val_loader, device)
    predictions = [
        {
            "key": row["key"],
            "patient_id": row["patient_id"],
            "source_dataset": row["source_dataset"],
            "label": label,
            "probability_malignant": probability,
        }
        for row, label, probability in zip(full_val_rows, labels, probabilities)
    ]
    report = {
        "model": args.model,
        "design": (
            "pretrained visual encoder fine-tuned on the same balanced 512-image BUS-CoT "
            "pilot; epoch selected on the same 128-image validation subset; final paired "
            "evaluation on all 394 patient-disjoint validation images"
        ),
        "train_images": len(train_rows),
        "selection_val_images": len(selection_rows),
        "full_val_images": len(full_val_rows),
        "train_patients": len({row["patient_id"] for row in train_rows}),
        "full_val_patients": len({row["patient_id"] for row in full_val_rows}),
        "patient_overlap": 0,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "elapsed_seconds": round(time.time() - started, 2),
        "peak_cuda_gb": torch.cuda.max_memory_allocated(device) / 2**30,
        "best_selection_epoch": best,
        "full_val": full_metrics,
        "history": history,
        "predictions": predictions,
        "arguments": vars(args) | {
            "train_manifest": str(args.train_manifest),
            "val_manifest": str(args.val_manifest),
            "output_dir": str(args.output_dir),
        },
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    print(json.dumps({"best_selection_epoch": best, "full_val": full_metrics}, indent=2))


if __name__ == "__main__":
    main()
