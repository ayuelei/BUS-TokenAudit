from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.bus_faithbench import fingerprint, hamming_distances, phash_bytes
from src.dino_token_faithfulness import token_eligible
from src.lesion_grounding import read_rows, write_rows


def write_optional_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build BrEaST token-ablation manifest and audit against BUS-CoT development."
    )
    parser.add_argument(
        "--breast-manifest",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1/breast_all.csv"),
    )
    parser.add_argument(
        "--reference-manifests",
        type=Path,
        nargs="+",
        default=[
            Path("manifests/buscot_lora_v1/train.csv"),
            Path("manifests/buscot_lora_v1/val.csv"),
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/dino_token_gate_v1"),
    )
    parser.add_argument("--near-threshold", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rows = read_rows(args.breast_manifest)
    reference_rows = [
        row for path in args.reference_manifests for row in read_rows(path)
    ]
    paths = [Path(row["image_path"]) for row in reference_rows + rows]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        fingerprints = list(executor.map(fingerprint, paths))
    reference_values = fingerprints[: len(reference_rows)]
    target_values = fingerprints[len(reference_rows) :]
    reference_sha = {value[0] for value in reference_values}
    reference_phash = phash_bytes([value[1] for value in reference_values])
    candidates = []
    distances_all = []
    for row, (sha256, phash) in zip(rows, target_values, strict=True):
        distances = hamming_distances(phash, reference_phash)
        nearest = int(np.argmin(distances))
        minimum = int(distances[nearest])
        distances_all.append(minimum)
        if sha256 in reference_sha or minimum <= args.near_threshold:
            candidates.append(
                row
                | {
                    "sha256": sha256,
                    "phash": phash,
                    "minimum_reference_phash_distance": minimum,
                    "nearest_reference_path": reference_rows[nearest]["image_path"],
                }
            )

    eligible = []
    counts = []
    for row in rows:
        is_eligible, count = token_eligible(Path(row["mask_path"]))
        counts.append(count)
        if is_eligible:
            eligible.append(row | {"lesion_token_count": str(count)})
    labels = [int(row["label"]) for row in eligible]
    size_pass = len(eligible) >= 200 and labels.count(0) >= 50 and labels.count(1) >= 50
    summary = {
        "status": "PASS" if not candidates and size_pass else "REVIEW",
        "breast_images": len(rows),
        "buscot_reference_images": len(reference_rows),
        "exact_or_near_overlap_candidates": len(candidates),
        "near_threshold": args.near_threshold,
        "minimum_phash_distance": min(distances_all),
        "phash_distance_quantiles": {
            str(q): float(np.quantile(distances_all, q)) for q in (0.01, 0.05, 0.5)
        },
        "eligible_images": len(eligible),
        "eligible_label_counts": {
            "benign": labels.count(0),
            "malignant": labels.count(1),
        },
        "eligible_size_pass": size_pass,
        "token_count_quantiles_all": {
            str(q): float(np.quantile(counts, q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)
        },
        "mask_coverage_threshold": 0.25,
        "maximum_lesion_tokens": 64,
        "breast_manifest": str(args.breast_manifest),
        "reference_manifests": [str(path) for path in args.reference_manifests],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "breast_all.csv", rows)
    write_rows(args.output_dir / "breast_token_eligible.csv", eligible)
    write_optional_rows(args.output_dir / "overlap_candidates.csv", candidates)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
