from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from transformers import AutoProcessor

from src.lesion_grounding import read_rows, write_rows
from src.qwen_token_faithfulness import qwen_token_masks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the frozen BrEaST dynamic-token subset for Qwen2.5-VL."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("manifests/dino_token_gate_v1/breast_all.csv"),
    )
    parser.add_argument(
        "--overlap-summary",
        type=Path,
        default=Path("manifests/dino_token_gate_v1/summary.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/qwen_token_gate_v1"),
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()

    overlap = json.loads(args.overlap_summary.read_text(encoding="utf-8"))
    if overlap["status"] != "PASS":
        raise RuntimeError("the all-image BrEaST/BUS-CoT overlap audit did not pass")
    rows = read_rows(args.source)
    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        use_fast=False,
        local_files_only=True,
    )
    eligible = []
    all_counts = []
    grid_sizes = []
    for row in rows:
        image = Image.open(row["image_path"]).convert("RGB")
        image_inputs = processor.image_processor(
            images=[image], return_tensors="pt"
        )
        grid = [int(value) for value in image_inputs["image_grid_thw"][0]]
        try:
            lesion, _ = qwen_token_masks(Path(row["mask_path"]), grid)
            count = int(lesion.sum())
        except ValueError:
            count = 0
        all_counts.append(count)
        grid_sizes.append(grid[1] * grid[2] // 4)
        if 1 <= count <= 64:
            eligible.append(
                row
                | {
                    "qwen_grid_t": str(grid[0]),
                    "qwen_grid_h": str(grid[1]),
                    "qwen_grid_w": str(grid[2]),
                    "lesion_token_count": str(count),
                }
            )
    labels = [int(row["label"]) for row in eligible]
    size_pass = len(eligible) >= 200 and labels.count(0) >= 50 and labels.count(1) >= 50
    summary = {
        "status": "PASS" if overlap["status"] == "PASS" and size_pass else "REVIEW",
        "all_images": len(rows),
        "eligible_images": len(eligible),
        "eligible_label_counts": {
            "benign": labels.count(0),
            "malignant": labels.count(1),
        },
        "eligible_size_pass": size_pass,
        "coverage_threshold": 0.25,
        "maximum_lesion_tokens": 64,
        "visual_token_count_quantiles": {
            str(q): float(np.quantile(grid_sizes, q)) for q in (0.0, 0.5, 1.0)
        },
        "lesion_token_count_quantiles": {
            str(q): float(np.quantile(all_counts, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)
        },
        "reused_overlap_audit": overlap,
        "source": str(args.source),
        "model": args.model,
        "min_pixels": 128 * 28 * 28,
        "max_pixels": 256 * 28 * 28,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "breast_all.csv", rows)
    write_rows(args.output_dir / "breast_token_eligible.csv", eligible)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
