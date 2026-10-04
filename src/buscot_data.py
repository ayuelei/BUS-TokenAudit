from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


KEY_PATTERN = re.compile(r"^(?:trainval|test)_(\d+)@(\d+)\.png$")


@dataclass(frozen=True)
class BUSCoTRecord:
    key: str
    patient_id: str
    source_dataset: str
    label: int
    pathology: str
    modality: str
    birads: str
    lesion_edge: str
    lesion_boundary: str
    calcification: str
    echo: str
    image_path: str


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_trainval_records(
    lesion_metadata: Path,
    expert_metadata: Path,
    image_root: Path,
    modality: str = "US",
) -> list[BUSCoTRecord]:
    lesions = _load_json(lesion_metadata)
    experts = _load_json(expert_metadata)
    records: list[BUSCoTRecord] = []
    missing_images: list[str] = []
    for key, lesion in sorted(lesions.items()):
        if lesion.get("split") != "trainval":
            continue
        report = lesion.get("us_report", {})
        if report.get("ImageModality") != modality:
            continue
        match = KEY_PATTERN.match(key)
        if not match:
            raise ValueError(f"unexpected BUS-CoT lesion key: {key}")
        expert_id = match.group(1)
        expert = experts.get(expert_id)
        if expert is None:
            raise KeyError(f"missing expert metadata for {key}")
        pathology = lesion["pathology_histology"]["pathology"]
        if pathology not in {"Benign", "Malignant"}:
            raise ValueError(f"unsupported pathology {pathology!r} for {key}")
        image_path = image_root / Path(lesion["image_path"]).name
        if not image_path.is_file():
            missing_images.append(str(image_path))
            continue
        records.append(
            BUSCoTRecord(
                key=key,
                patient_id=str(expert["patient_id"]),
                source_dataset=str(expert["dataset"]),
                label=int(pathology == "Malignant"),
                pathology=pathology,
                modality=str(report.get("ImageModality", "")),
                birads=str(report.get("BIRADS", "")),
                lesion_edge=str(report.get("LesionEdge", "")),
                lesion_boundary=str(report.get("LesionBoundary", "")),
                calcification=str(report.get("LesionCalcificationFeatures", "")),
                echo=str(report.get("EchoCharacteristics", "")),
                image_path=str(image_path.resolve()),
            )
        )
    if missing_images:
        examples = ", ".join(missing_images[:3])
        raise FileNotFoundError(f"{len(missing_images)} BUS-CoT images missing; examples: {examples}")
    if not records:
        raise ValueError("no eligible BUS-CoT records")
    return records


def patient_stratified_split(
    records: list[BUSCoTRecord],
    val_fraction: float = 0.10,
    seed: int = 42,
) -> tuple[list[BUSCoTRecord], list[BUSCoTRecord]]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    by_patient: dict[str, list[BUSCoTRecord]] = defaultdict(list)
    for record in records:
        by_patient[record.patient_id].append(record)

    strata: dict[tuple[str, int], list[str]] = defaultdict(list)
    for patient_id, patient_records in by_patient.items():
        sources = {record.source_dataset for record in patient_records}
        if len(sources) != 1:
            raise ValueError(f"patient {patient_id} appears in multiple sources: {sources}")
        labels = Counter(record.label for record in patient_records)
        majority_label = max((count, label) for label, count in labels.items())[1]
        strata[(next(iter(sources)), majority_label)].append(patient_id)

    rng = random.Random(seed)
    val_patients: set[str] = set()
    for patient_ids in strata.values():
        patient_ids = sorted(patient_ids)
        rng.shuffle(patient_ids)
        n_val = max(1, round(len(patient_ids) * val_fraction)) if len(patient_ids) > 1 else 0
        val_patients.update(patient_ids[:n_val])

    train = [record for record in records if record.patient_id not in val_patients]
    val = [record for record in records if record.patient_id in val_patients]
    if {record.patient_id for record in train} & {record.patient_id for record in val}:
        raise AssertionError("patient leakage between train and validation")
    return train, val


def write_manifest(path: Path, records: list[BUSCoTRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(asdict(records[0]).keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize_split(train: list[BUSCoTRecord], val: list[BUSCoTRecord]) -> dict:
    def summarize(records: list[BUSCoTRecord]) -> dict:
        return {
            "images": len(records),
            "patients": len({record.patient_id for record in records}),
            "labels": dict(sorted(Counter(record.pathology for record in records).items())),
            "sources": dict(sorted(Counter(record.source_dataset for record in records).items())),
        }

    train_patients = {record.patient_id for record in train}
    val_patients = {record.patient_id for record in val}
    return {
        "train": summarize(train),
        "val": summarize(val),
        "patient_overlap": len(train_patients & val_patients),
    }


def balanced_limit(rows: list[dict[str, str]], limit: int | None, seed: int) -> list[dict[str, str]]:
    if not limit or limit >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_label: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_label[int(row["label"])].append(row)
    for values in by_label.values():
        rng.shuffle(values)
    labels = sorted(by_label)
    selected: list[dict[str, str]] = []
    while len(selected) < limit and any(by_label.values()):
        for label in labels:
            if by_label[label] and len(selected) < limit:
                selected.append(by_label[label].pop())
    rng.shuffle(selected)
    return selected
