from __future__ import annotations

from src.buscot_data import BUSCoTRecord, balanced_limit, patient_stratified_split, summarize_split


def make_record(patient: str, source: str, label: int, index: int) -> BUSCoTRecord:
    return BUSCoTRecord(
        key=f"trainval_{index:06d}@0.png",
        patient_id=patient,
        source_dataset=source,
        label=label,
        pathology="Malignant" if label else "Benign",
        modality="US",
        birads="4A" if label else "2",
        lesion_edge="Regular",
        lesion_boundary="BoundaryClear",
        calcification="NoCalcification",
        echo="LowEcho",
        image_path=f"/tmp/{index}.png",
    )


def test_patient_split_has_no_leakage_and_keeps_patient_images_together() -> None:
    records = []
    index = 0
    for source in ("A", "B"):
        for label in (0, 1):
            for patient_index in range(10):
                patient = f"{source}-{label}-{patient_index}"
                records.extend([
                    make_record(patient, source, label, index),
                    make_record(patient, source, label, index + 1),
                ])
                index += 2

    train, val = patient_stratified_split(records, val_fraction=0.2, seed=42)
    summary = summarize_split(train, val)

    assert summary["patient_overlap"] == 0
    assert summary["train"]["patients"] == 32
    assert summary["val"]["patients"] == 8
    assert summary["val"]["labels"] == {"Benign": 8, "Malignant": 8}


def test_balanced_limit_is_class_balanced_and_deterministic() -> None:
    rows = [{"label": "0", "key": f"b-{index}"} for index in range(10)]
    rows += [{"label": "1", "key": f"m-{index}"} for index in range(6)]

    first = balanced_limit(rows, limit=8, seed=7)
    second = balanced_limit(rows, limit=8, seed=7)

    assert first == second
    assert sum(row["label"] == "0" for row in first) == 4
    assert sum(row["label"] == "1" for row in first) == 4
