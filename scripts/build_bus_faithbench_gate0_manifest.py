from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.bus_faithbench import (
    adapt_breast_row,
    deletion_eligible,
    deletion_geometry,
    fingerprint,
    hamming_distances,
    phash_bytes,
)
from src.lesion_grounding import read_rows, write_rows


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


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
        description="Build and contamination-audit the BrEaST BUS-FaithBench Gate 0 manifest."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("manifests/sign_gate0_v1/breast_signs_external.csv"),
    )
    parser.add_argument(
        "--reference-manifests",
        type=Path,
        nargs="+",
        default=[
            Path("manifests/lesion_grounding_v1/train.csv"),
            Path("manifests/lesion_grounding_v1/validation.csv"),
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/bus_faithbench_gate0_v1"),
    )
    parser.add_argument("--near-threshold", type=int, default=4)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    rows = [adapt_breast_row(row) for row in read_csv(args.source)]
    reference_rows = [
        row for manifest in args.reference_manifests for row in read_rows(manifest)
    ]
    if len({row["patient_id"] for row in rows}) != len(rows):
        raise ValueError("BrEaST manifest is not one case per patient")

    paths = [Path(row["image_path"]) for row in reference_rows + rows]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        fingerprints = list(executor.map(fingerprint, paths))
    reference_fingerprints = fingerprints[: len(reference_rows)]
    external_fingerprints = fingerprints[len(reference_rows) :]
    reference_sha = {value[0] for value in reference_fingerprints}
    reference_phash = phash_bytes([value[1] for value in reference_fingerprints])
    candidates = []
    minimum_distances = []
    for row, (sha256, phash) in zip(rows, external_fingerprints, strict=True):
        distances = hamming_distances(phash, reference_phash)
        nearest = int(np.argmin(distances))
        minimum_distance = int(distances[nearest])
        minimum_distances.append(minimum_distance)
        if sha256 in reference_sha or minimum_distance <= args.near_threshold:
            candidates.append(
                row
                | {
                    "sha256": sha256,
                    "phash": phash,
                    "minimum_reference_phash_distance": minimum_distance,
                    "nearest_reference_path": reference_rows[nearest]["image_path"],
                }
            )

    geometries = {row["key"]: deletion_geometry(row) for row in rows}
    primary = [row for row in rows if deletion_eligible(geometries[row["key"]])]
    label_counts = {
        label: sum(int(row["label"]) == label for row in primary) for label in (0, 1)
    }
    size_pass = len(primary) >= 80 and min(label_counts.values()) >= 20
    audit_pass = not candidates
    summary = {
        "status": "PASS" if audit_pass and size_pass else "REVIEW",
        "source_images": len(rows),
        "source_patients": len({row["patient_id"] for row in rows}),
        "reference_images": len(reference_rows),
        "exact_or_near_overlap_candidates": len(candidates),
        "near_threshold": args.near_threshold,
        "minimum_phash_distance": min(minimum_distances),
        "phash_distance_quantiles": {
            str(q): float(np.quantile(minimum_distances, q))
            for q in (0.01, 0.05, 0.5)
        },
        "primary_deletion_images": len(primary),
        "primary_deletion_label_counts": {
            "benign": label_counts[0],
            "malignant": label_counts[1],
        },
        "primary_subset_size_pass": size_pass,
        "geometry_quantiles": {
            field: {
                str(q): float(np.quantile([float(value[field]) for value in geometries.values()], q))
                for q in (0.25, 0.5, 0.75)
            }
            for field in ("lesion_fraction", "dilated_fraction", "maximum_extent")
        },
        "source_manifest": str(args.source),
        "reference_manifests": [str(path) for path in args.reference_manifests],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "breast_all.csv", rows)
    write_rows(args.output_dir / "breast_primary_deletion.csv", primary)
    write_optional_rows(args.output_dir / "overlap_candidates.csv", candidates)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
