from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor

from src.dino_token_faithfulness import token_eligible
from src.lesion_grounding import file_sha256, read_rows, write_rows
from src.qwen_token_faithfulness import qwen_token_masks


FROZEN_SOURCE_SHA256 = (
    "19724aa3cd184662e9fcb2e481015ecaf7ec1cea069247966616f8b8cb0aa995"
)


def subset_summary(rows: list[dict[str, str]]) -> dict:
    labels = [int(row["label"]) for row in rows]
    patients = {row["patient_id"] for row in rows}
    return {
        "images": len(rows),
        "patients": len(patients),
        "benign": labels.count(0),
        "malignant": labels.count(1),
        "size_pass": bool(
            len(rows) >= 150
            and len(patients) >= 25
            and labels.count(0) >= 50
            and labels.count(1) >= 40
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze BUS-UCLM DINOv2 and Qwen token-eligible subsets."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("manifests/token_external_candidate_v1/bus_uclm.csv"),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        default=Path("outputs/token_external_candidate_audit/results.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/token_external_replication_v2"),
    )
    parser.add_argument("--qwen-model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    args = parser.parse_args()

    if file_sha256(args.source) != FROZEN_SOURCE_SHA256:
        raise ValueError("BUS-UCLM source manifest differs from frozen audit")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    if audit["verdict"] != "GO":
        raise RuntimeError("external-candidate contamination audit did not pass")
    rows = read_rows(args.source)
    if len(rows) != 264:
        raise ValueError("unexpected BUS-UCLM source size")

    dino_rows = []
    dino_counts = []
    for row in rows:
        eligible, count = token_eligible(Path(row["mask_path"]))
        dino_counts.append(count)
        if eligible:
            dino_rows.append(row | {"lesion_token_count": str(count)})

    processor = AutoProcessor.from_pretrained(
        args.qwen_model,
        min_pixels=128 * 28 * 28,
        max_pixels=256 * 28 * 28,
        use_fast=False,
        local_files_only=True,
    )
    qwen_rows = []
    qwen_counts = []
    qwen_grid_sizes = []
    for row in rows:
        messages = [
            {
                "role": "user",
                "content": [{"type": "image", "image": row["image_path"]}],
            }
        ]
        image_inputs, _ = process_vision_info(messages)
        processed = processor.image_processor(
            images=image_inputs, return_tensors="pt"
        )
        grid = [int(value) for value in processed["image_grid_thw"][0]]
        try:
            lesion, _ = qwen_token_masks(Path(row["mask_path"]), grid)
            count = int(lesion.sum())
        except ValueError:
            count = 0
        qwen_counts.append(count)
        qwen_grid_sizes.append(grid[1] * grid[2] // 4)
        if 1 <= count <= 64:
            qwen_rows.append(
                row
                | {
                    "qwen_grid_t": str(grid[0]),
                    "qwen_grid_h": str(grid[1]),
                    "qwen_grid_w": str(grid[2]),
                    "lesion_token_count": str(count),
                }
            )

    dino_summary = subset_summary(dino_rows)
    qwen_summary = subset_summary(qwen_rows)
    status = "PASS" if dino_summary["size_pass"] and qwen_summary["size_pass"] else "REVIEW"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_rows(args.output_dir / "bus_uclm_all.csv", rows)
    write_rows(args.output_dir / "bus_uclm_dino_eligible.csv", dino_rows)
    write_rows(args.output_dir / "bus_uclm_qwen_eligible.csv", qwen_rows)
    summary = {
        "status": status,
        "version": "token_external_replication_v2",
        "supersedes": {
            "manifest": "manifests/token_external_replication_v1",
            "reason": "v1 used direct PIL preprocessing; real Qwen prompting uses qwen-vl-utils smart resizing",
            "failed_before_complete_result": True,
        },
        "protocol": "docs/token_external_replication_protocol.md",
        "source": str(args.source),
        "source_sha256": file_sha256(args.source),
        "audit": str(args.audit),
        "audit_verdict": audit["verdict"],
        "all_images": len(rows),
        "all_patients": len({row["patient_id"] for row in rows}),
        "dino": dino_summary
        | {
            "token_count_quantiles": {
                str(q): float(np.quantile(dino_counts, q))
                for q in (0.0, 0.25, 0.5, 0.75, 1.0)
            }
        },
        "qwen": qwen_summary
        | {
            "token_count_quantiles": {
                str(q): float(np.quantile(qwen_counts, q))
                for q in (0.0, 0.25, 0.5, 0.75, 1.0)
            },
            "visual_token_count_quantiles": {
                str(q): float(np.quantile(qwen_grid_sizes, q))
                for q in (0.0, 0.5, 1.0)
            },
        },
        "coverage_threshold": 0.25,
        "maximum_lesion_tokens": 64,
        "manifests": {
            "all": str(args.output_dir / "bus_uclm_all.csv"),
            "dino_eligible": str(args.output_dir / "bus_uclm_dino_eligible.csv"),
            "qwen_eligible": str(args.output_dir / "bus_uclm_qwen_eligible.csv"),
        },
    }
    summary["manifest_sha256"] = {
        name: file_sha256(Path(path)) for name, path in summary["manifests"].items()
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
