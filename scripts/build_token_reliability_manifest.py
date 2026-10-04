from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def keyed(rows: list[dict]) -> dict[str, dict]:
    result = {str(row["key"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate case key")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze the common eligible cohort for token reliability analysis."
    )
    parser.add_argument(
        "--dino-results", type=Path, default=Path("outputs/dino_token_gate/results.json")
    )
    parser.add_argument(
        "--qwen-results",
        type=Path,
        default=Path("outputs/qwen_token_replication/results.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("manifests/token_reliability_v1")
    )
    args = parser.parse_args()

    dino = json.loads(args.dino_results.read_text(encoding="utf-8"))
    qwen = json.loads(args.qwen_results.read_text(encoding="utf-8"))
    dino_rows = keyed(dino["ensemble_predictions"]["eligible_original"])
    qwen_rows = keyed(qwen["ensemble"]["predictions"]["eligible"]["original"])
    common = sorted(set(dino_rows) & set(qwen_rows))
    records = []
    for key in common:
        first = dino_rows[key]
        second = qwen_rows[key]
        if int(first["label"]) != int(second["label"]):
            raise ValueError(f"label mismatch for {key}")
        records.append(
            {
                "key": key,
                "patient_id": first["patient_id"],
                "label": int(first["label"]),
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output_dir / "common_cases.jsonl"
    manifest_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    counts = {
        str(label): sum(row["label"] == label for row in records) for label in (0, 1)
    }
    summary = {
        "version": "token_reliability_v1",
        "frozen": "2026-09-29",
        "selection": "sorted intersection of completed DINOv2 and Qwen mean-token eligible cases",
        "cases": len(records),
        "label_counts": counts,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "sources": {
            "dino": {
                "path": str(args.dino_results),
                "sha256": sha256_file(args.dino_results),
                "eligible_cases": len(dino_rows),
            },
            "qwen": {
                "path": str(args.qwen_results),
                "sha256": sha256_file(args.qwen_results),
                "eligible_cases": len(qwen_rows),
            },
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
