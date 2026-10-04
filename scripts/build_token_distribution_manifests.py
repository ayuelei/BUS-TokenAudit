from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.dino_token_faithfulness import lesion_token_mask_from_path
from src.lesion_grounding import file_sha256, read_rows, write_rows
from src.qwen_token_faithfulness import qwen_token_masks
from src.token_spatial_controls import build_spatial_masks, paired_donor_mask


SOURCES = {
    "dino_breast": Path("manifests/token_spatial_controls_v3/dino_breast.csv"),
    "qwen_breast": Path("manifests/token_spatial_controls_v3/qwen_breast.csv"),
    "dino_bus_uclm": Path("manifests/token_spatial_controls_v3/dino_bus_uclm.csv"),
    "qwen_bus_uclm": Path("manifests/token_spatial_controls_v3/qwen_bus_uclm.csv"),
}


def base_mask(row: dict[str, str], model_family: str):
    if model_family == "dino":
        return lesion_token_mask_from_path(Path(row["mask_path"])).astype(bool)
    lesion, _ = qwen_token_masks(
        Path(row["mask_path"]),
        [
            int(row["qwen_grid_t"]),
            int(row["qwen_grid_h"]),
            int(row["qwen_grid_w"]),
        ],
    )
    return lesion.astype(bool)


def subset_summary(rows: list[dict[str, str]]) -> dict:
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze same-image donor-token diagnostic manifests."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("manifests/token_distribution_diagnostic_v1"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)

    summaries = {}
    manifests = {}
    for name, source in SOURCES.items():
        model_family, cohort = name.split("_", maxsplit=1)
        eligible = []
        excluded = []
        for row in read_rows(source):
            lesion = base_mask(row, model_family)
            try:
                spatial = build_spatial_masks(
                    lesion,
                    key=f"{cohort}|{model_family}|{row['key']}|original",
                    include_equal_count_controls=False,
                )
                for index, background in enumerate(spatial.backgrounds):
                    paired_donor_mask(
                        lesion,
                        background,
                        key=f"{cohort}|{model_family}|{row['key']}|{index}",
                    )
            except ValueError as error:
                excluded.append({"key": row["key"], "reason": str(error)})
                continue
            eligible.append(row)
        path = args.output_dir / f"{name}.csv"
        write_rows(path, eligible)
        manifests[name] = str(path)
        summaries[name] = {
            "source": str(source),
            "source_sha256": file_sha256(source),
            "eligible": subset_summary(eligible),
            "excluded": excluded,
        }

    status = "PASS" if all(
        value["eligible"]["adequacy_pass"] for value in summaries.values()
    ) else "REVIEW"
    report = {
        "version": "token_distribution_diagnostic_v1",
        "status": status,
        "protocol": "docs/token_intervention_distribution_protocol.md",
        "source_geometry_version": "token_spatial_controls_v3",
        "donor_seed": 20260929,
        "donor_pairs_per_case": 4,
        "sources": summaries,
        "manifests": manifests,
        "manifest_sha256": {
            name: file_sha256(Path(path)) for name, path in manifests.items()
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

