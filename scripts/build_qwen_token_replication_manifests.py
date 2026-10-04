from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.buscot_data import balanced_limit, read_manifest
from src.lesion_grounding import write_rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def class_counts(rows: list[dict[str, str]]) -> dict[str, int]:
    labels = [int(row["label"]) for row in rows]
    return {"benign": labels.count(0), "malignant": labels.count(1)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the exact seed-42 BUS-CoT subsets for Qwen seed replication."
    )
    parser.add_argument(
        "--train-source",
        type=Path,
        default=Path("manifests/buscot_lora_v1/train.csv"),
    )
    parser.add_argument(
        "--validation-source",
        type=Path,
        default=Path("manifests/buscot_lora_v1/val.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/qwen_token_replication_v1"),
    )
    args = parser.parse_args()

    train = balanced_limit(read_manifest(args.train_source), 512, 42)
    validation = balanced_limit(read_manifest(args.validation_source), 128, 43)
    train_patients = {row["patient_id"] for row in train}
    validation_patients = {row["patient_id"] for row in validation}
    if train_patients & validation_patients:
        raise ValueError("patient leakage in fixed Qwen replication subsets")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "train_seed42_fixed.csv"
    validation_path = args.output_dir / "validation_seed42_fixed.csv"
    write_rows(train_path, train)
    write_rows(validation_path, validation)
    summary = {
        "status": "PASS",
        "selection": {
            "train": "balanced_limit(source, 512, seed=42)",
            "validation": "balanced_limit(source, 128, seed=43)",
        },
        "train": {
            "images": len(train),
            "patients": len(train_patients),
            "class_counts": class_counts(train),
            "sha256": sha256(train_path),
            "path": str(train_path),
        },
        "validation": {
            "images": len(validation),
            "patients": len(validation_patients),
            "class_counts": class_counts(validation),
            "sha256": sha256(validation_path),
            "path": str(validation_path),
        },
        "patient_overlap": 0,
        "train_source": str(args.train_source),
        "validation_source": str(args.validation_source),
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
