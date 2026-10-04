from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from src.dino_token_faithfulness import lesion_token_mask_from_path
from src.lesion_grounding import file_sha256, read_rows, write_rows
from src.qwen_token_faithfulness import qwen_token_masks
from src.token_spatial_controls import (
    BOUNDARY_VARIANTS,
    boundary_variants,
    build_spatial_masks,
)


SOURCES = {
    "dino_breast": Path("manifests/dino_token_gate_v1/breast_token_eligible.csv"),
    "qwen_breast": Path("manifests/qwen_token_gate_v1/breast_token_eligible.csv"),
    "dino_bus_uclm": Path(
        "manifests/token_external_replication_v2/bus_uclm_dino_eligible.csv"
    ),
    "qwen_bus_uclm": Path(
        "manifests/token_external_replication_v2/bus_uclm_qwen_eligible.csv"
    ),
}

PROMPT = """You are reviewing one breast ultrasound image. Decide whether the lesion is benign or malignant.
Use 0 for benign and 1 for malignant. Return exactly one tag: <answer>0</answer> or <answer>1</answer>."""


def lesion_mask(row: dict[str, str], model_family: str) -> np.ndarray:
    if model_family == "dino":
        return lesion_token_mask_from_path(Path(row["mask_path"])).astype(bool)
    grid = [
        int(row["qwen_grid_t"]),
        int(row["qwen_grid_h"]),
        int(row["qwen_grid_w"]),
    ]
    lesion, _ = qwen_token_masks(Path(row["mask_path"]), grid)
    return lesion.astype(bool)


def cohort_summary(rows: list[dict[str, str]]) -> dict:
    labels = [int(row["label"]) for row in rows]
    patients = {row["patient_id"] for row in rows}
    return {
        "images": len(rows),
        "patients": len(patients),
        "benign": labels.count(0),
        "malignant": labels.count(1),
        "adequacy_pass": bool(
            len(rows) >= 150
            and len(patients) >= 25
            and labels.count(0) >= 40
            and labels.count(1) >= 40
        ),
    }


def actual_qwen_grid(
    row: dict[str, str], processor: AutoProcessor
) -> tuple[int, int, int]:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": row["image_path"]},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    processed = processor(
        text=[prompt + "<answer>"],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    return tuple(int(value) for value in processed["image_grid_thw"][0])


def process_source(
    name: str, source: Path, qwen_processor: AutoProcessor
) -> tuple[list[dict[str, str]], dict]:
    model_family, cohort = name.split("_", maxsplit=1)
    rows = read_rows(source)
    output_rows = []
    variant_rows = {variant: [] for variant in BOUNDARY_VARIANTS}
    common_rows = []
    for row in rows:
        if model_family == "qwen":
            grid_t, grid_h, grid_w = actual_qwen_grid(row, qwen_processor)
            row = row | {
                "qwen_grid_t": str(grid_t),
                "qwen_grid_h": str(grid_h),
                "qwen_grid_w": str(grid_w),
            }
        original = lesion_mask(row, model_family)
        variants = boundary_variants(original)
        geometry: dict[str, str] = {}
        validity = {}
        for variant, mask in variants.items():
            valid = False
            if mask is not None:
                try:
                    build_spatial_masks(
                        mask,
                        key=f"{cohort}|{model_family}|{row['key']}|{variant}",
                        include_equal_count_controls=variant == "original",
                    )
                    valid = True
                except ValueError:
                    valid = False
            validity[variant] = valid
            geometry[f"{variant}_eligible"] = "1" if valid else "0"
            geometry[f"{variant}_tokens"] = str(int(mask.sum()) if mask is not None else 0)
        if not validity["original"]:
            continue
        enriched = row | geometry
        output_rows.append(enriched)
        for variant in BOUNDARY_VARIANTS:
            if validity[variant]:
                variant_rows[variant].append(enriched)
        if all(validity.values()):
            common_rows.append(enriched)

    token_quantiles = {
        variant: {
            str(q): float(
                np.quantile(
                    [int(row[f"{variant}_tokens"]) for row in variant_rows[variant]],
                    q,
                )
            )
            for q in (0.0, 0.25, 0.5, 0.75, 1.0)
        }
        if variant_rows[variant]
        else {}
        for variant in BOUNDARY_VARIANTS
    }
    summary = {
        "model_family": model_family,
        "cohort": cohort,
        "source": str(source),
        "source_sha256": file_sha256(source),
        "source_images": len(rows),
        "original_analysis": cohort_summary(output_rows),
        "variants": {
            variant: cohort_summary(variant_rows[variant])
            for variant in BOUNDARY_VARIANTS
        },
        "common_boundary": cohort_summary(common_rows),
        "token_count_quantiles": token_quantiles,
    }
    return output_rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze token spatial-control geometry eligibility manifests."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/token_spatial_controls_v3"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    qwen_processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        use_fast=False,
        local_files_only=True,
    )
    summaries = {}
    manifest_paths = {}
    for name, source in SOURCES.items():
        rows, summary = process_source(name, source, qwen_processor)
        path = args.output_dir / f"{name}.csv"
        write_rows(path, rows)
        summaries[name] = summary
        manifest_paths[name] = str(path)

    required_variants = ("original", "dilate1")
    status = "PASS" if all(
        summaries[name]["variants"][variant]["adequacy_pass"]
        for name in summaries
        for variant in required_variants
    ) else "REVIEW"
    report = {
        "version": "token_spatial_controls_v3",
        "status": status,
        "protocol": "docs/token_spatial_controls_protocol.md",
        "protocol_amendment": "docs/token_spatial_controls_protocol_amendment.md",
        "supersedes": {
            "manifest": "manifests/token_spatial_controls_v2",
            "reason": "v2 inherited Qwen grids computed by the image processor alone; v3 freezes grids from the exact prompted processor call used at inference",
            "model_predictions_generated_before_amendment": False,
        },
        "coverage_threshold": 0.25,
        "maximum_occupancy": 0.40,
        "background_controls": 4,
        "random_controls": 4,
        "maximum_background_overlap_fraction": 0.01,
        "random_seed": 20260929,
        "sources": summaries,
        "manifests": manifest_paths,
        "manifest_sha256": {
            name: file_sha256(Path(path)) for name, path in manifest_paths.items()
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
