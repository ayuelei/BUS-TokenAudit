from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.bus_faithbench import BIT_COUNTS, fingerprint, phash_bytes


DEFAULT_UCLM = Path(
    "data/uclm/"
    "BUS-UCLM Breast ultrasound lesion segmentation dataset/"
    "BUS-UCLM Breast ultrasound lesion segmentation dataset/BUS-UCLM"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest_images(paths: list[Path]) -> list[Path]:
    images: list[Path] = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            images.extend(Path(row["image_path"]) for row in csv.DictReader(handle))
    if len(images) != len(set(images)):
        raise ValueError("BUS-CoT development manifests contain duplicate paths")
    if not all(path.is_file() for path in images):
        raise FileNotFoundError("a BUS-CoT development image is missing")
    return images


def load_uclm(root: Path) -> list[dict]:
    frame = pd.read_csv(root / "INFO.csv", sep=";")
    selected = frame[frame["Label"].isin(["Benign", "Malignant"])].copy()
    records: list[dict] = []
    for row in selected.itertuples(index=False):
        image_path = root / "images" / row.Image
        mask_path = root / "masks" / row.Image
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"missing BUS-UCLM image or mask: {row.Image}")
        mask = np.asarray(Image.open(mask_path).convert("L"))
        records.append(
            {
                "key": f"BUS-UCLM@{Path(row.Image).stem}",
                "patient_id": f"BUS-UCLM@{Path(row.Image).stem.rsplit('_', 1)[0]}",
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "label": 0 if row.Label == "Benign" else 1,
                "doppler": str(row.Doppler),
                "marks": str(row.Marks),
                "combined": str(row.Combined),
                "mask_has_foreground": bool((mask > 0).any()),
            }
        )
    return records


def cross_cohort_overlaps(
    candidate_rows: list[dict], reference_paths: list[Path]
) -> dict:
    reference_fingerprints = [fingerprint(path) for path in reference_paths]
    reference_sha = {sha: path for path, (sha, _) in zip(reference_paths, reference_fingerprints, strict=True)}
    reference_phash_values = [value[1] for value in reference_fingerprints]
    reference_phash = phash_bytes(reference_phash_values)
    exact: list[dict] = []
    perceptual: list[dict] = []
    minimum_distance = 64
    candidate_fingerprints: dict[str, dict[str, str]] = {}
    for row in candidate_rows:
        path = Path(row["image_path"])
        sha, phash = fingerprint(path)
        candidate_fingerprints[row["key"]] = {"sha256": sha, "phash64": phash}
        if sha in reference_sha:
            exact.append(
                {
                    "candidate_key": row["key"],
                    "candidate_path": str(path),
                    "reference_path": str(reference_sha[sha]),
                }
            )
        integer = np.asarray([int(phash, 16)], dtype=">u8").view(np.uint8)
        distances = BIT_COUNTS[np.bitwise_xor(reference_phash, integer)].sum(axis=1)
        local_minimum = int(distances.min())
        minimum_distance = min(minimum_distance, local_minimum)
        for index in np.flatnonzero(distances <= 4):
            perceptual.append(
                {
                    "candidate_key": row["key"],
                    "candidate_path": str(path),
                    "reference_path": str(reference_paths[int(index)]),
                    "hamming_distance": int(distances[index]),
                }
            )
    return {
        "reference_images": len(reference_paths),
        "candidate_images": len(candidate_rows),
        "exact_matches": exact,
        "perceptual_matches_at_most_4": perceptual,
        "minimum_phash_hamming_distance": minimum_distance,
        "candidate_fingerprints": candidate_fingerprints,
    }


def write_manifest(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "key",
        "patient_id",
        "image_path",
        "mask_path",
        "label",
        "doppler",
        "marks",
        "combined",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({name: row[name] for name in fieldnames} for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit BUS-UCLM as an external token-faithfulness candidate."
    )
    parser.add_argument("--uclm-root", type=Path, default=DEFAULT_UCLM)
    parser.add_argument(
        "--buscot-manifests",
        nargs=2,
        type=Path,
        default=[
            Path("manifests/buscot_lora_v1/train.csv"),
            Path("manifests/buscot_lora_v1/val.csv"),
        ],
    )
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/token_external_candidate_audit/results.json")
    )
    parser.add_argument(
        "--manifest-dir", type=Path, default=Path("manifests/token_external_candidate_v1")
    )
    args = parser.parse_args()

    rows = load_uclm(args.uclm_root)
    reference_paths = read_manifest_images(args.buscot_manifests)
    audit = cross_cohort_overlaps(rows, reference_paths)
    label_counts = Counter(str(row["label"]) for row in rows)
    patients = {row["patient_id"] for row in rows}
    mixed_label_patients = 0
    for patient in patients:
        if len({row["label"] for row in rows if row["patient_id"] == patient}) > 1:
            mixed_label_patients += 1
    conditions = {
        "sample_geometry": bool(
            len(rows) >= 200
            and label_counts["1"] >= 50
            and len(patients) >= 25
        ),
        "files_and_masks": bool(
            len(rows) == 264 and all(row["mask_has_foreground"] for row in rows)
        ),
        "no_exact_overlap": len(audit["exact_matches"]) == 0,
        "no_perceptual_overlap": len(audit["perceptual_matches_at_most_4"]) == 0,
        "patient_cluster_manifestable": bool(
            all(row["patient_id"] for row in rows) and len(patients) >= 25
        ),
    }
    verdict = "GO" if all(conditions.values()) else "NO-GO"
    manifest_summary = None
    if verdict == "GO":
        args.manifest_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = args.manifest_dir / "bus_uclm.csv"
        write_manifest(manifest_path, rows)
        manifest_summary = {
            "version": "token_external_candidate_v1",
            "frozen": "2026-09-29",
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "rows": len(rows),
            "patients": len(patients),
            "label_counts": dict(label_counts),
            "mixed_label_patients": mixed_label_patients,
        }
        (args.manifest_dir / "summary.json").write_text(
            json.dumps(manifest_summary, indent=2) + "\n", encoding="utf-8"
        )
    report = {
        "gate": "Token-faithfulness external-candidate audit",
        "protocol": "docs/token_external_candidate_audit_protocol.md",
        "declared_source_exclusions": {
            "BUSI": "present in BUS-CoT development patient prefixes",
            "BUSBRA": "present in BUS-CoT development patient prefixes; Toshiba also locked",
        },
        "candidate": {
            "dataset": "BUS-UCLM",
            "rows": len(rows),
            "patients": len(patients),
            "label_counts": dict(label_counts),
            "mixed_label_patients": mixed_label_patients,
        },
        "buscot_reference": {
            "manifests": [str(path) for path in args.buscot_manifests],
            "manifest_sha256": {
                str(path): sha256_file(path) for path in args.buscot_manifests
            },
            "images": len(reference_paths),
        },
        "overlap_audit": audit,
        "conditions": conditions,
        "verdict": verdict,
        "manifest": manifest_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "candidate": report["candidate"],
                "overlap": {
                    "exact": len(audit["exact_matches"]),
                    "perceptual_at_most_4": len(audit["perceptual_matches_at_most_4"]),
                    "minimum_distance": audit["minimum_phash_hamming_distance"],
                },
                "conditions": conditions,
                "verdict": verdict,
                "manifest": manifest_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
