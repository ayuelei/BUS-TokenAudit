from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from src.lesion_grounding import (
    bounding_box,
    dilate_mask,
    load_image_mask,
    matched_control_mask,
)


def adapt_breast_row(row: dict[str, str]) -> dict[str, str]:
    case_id = row["case_id"]
    return {
        "key": case_id,
        "patient_id": f"BrEaST@{case_id}",
        "source_dataset": "BrEaST-Lesions",
        "device": "BrEaST-public",
        "label": row["malignancy"],
        "image_path": row["image_path"],
        "mask_path": row["mask_path"],
    }


def deletion_geometry(row: dict[str, str]) -> dict[str, float | bool]:
    _, mask = load_image_mask(row)
    height, width = mask.shape
    x0, y0, x1, y1 = bounding_box(mask)
    dilated_fraction = float(dilate_mask(mask).mean())
    maximum_extent = max((x1 - x0) / width, (y1 - y0) / height)
    try:
        matched_control_mask(mask)
        control_placeable = True
    except ValueError:
        control_placeable = False
    return {
        "lesion_fraction": float(mask.mean()),
        "dilated_fraction": dilated_fraction,
        "maximum_extent": float(maximum_extent),
        "control_placeable": control_placeable,
    }


def deletion_eligible(
    geometry: dict[str, float | bool],
    maximum_dilated_fraction: float = 0.05,
    maximum_extent: float = 0.30,
) -> bool:
    return bool(
        geometry["control_placeable"]
        and float(geometry["dilated_fraction"]) <= maximum_dilated_fraction
        and float(geometry["maximum_extent"]) <= maximum_extent
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dct_matrix(size: int = 32) -> np.ndarray:
    positions = np.arange(size, dtype=np.float64)
    frequencies = positions[:, None]
    matrix = np.cos(np.pi * (positions + 0.5) * frequencies / size)
    matrix[0] *= np.sqrt(1.0 / size)
    matrix[1:] *= np.sqrt(2.0 / size)
    return matrix


DCT = dct_matrix()
BIT_COUNTS = np.asarray(
    [value.bit_count() for value in range(256)], dtype=np.uint8
)


def phash_file(path: Path) -> str:
    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    low = (DCT @ pixels @ DCT.T)[:8, :8]
    threshold = np.median(low.reshape(-1)[1:])
    bits = low.reshape(-1) > threshold
    integer = 0
    for bit in bits:
        integer = (integer << 1) | int(bit)
    return f"{integer:016x}"


def fingerprint(path: Path) -> tuple[str, str]:
    return sha256_file(path), phash_file(path)


def phash_bytes(values: list[str]) -> np.ndarray:
    return (
        np.asarray([int(value, 16) for value in values], dtype=">u8")
        .view(np.uint8)
        .reshape(-1, 8)
    )


def hamming_distances(value: str, references: np.ndarray) -> np.ndarray:
    integer = np.asarray([int(value, 16)], dtype=">u8").view(np.uint8)
    return BIT_COUNTS[np.bitwise_xor(references, integer)].sum(axis=1)


def binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    truth = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    if set(truth.tolist()) != {0, 1}:
        raise ValueError("binary metrics require both labels")
    predictions = (probs >= 0.5).astype(int)
    recalls = [float((predictions[truth == label] == label).mean()) for label in (0, 1)]
    positive = probs[truth == 1]
    negative = probs[truth == 0]
    pairwise = positive[:, None] - negative[None, :]
    auroc = float(
        ((pairwise > 0).sum() + 0.5 * (pairwise == 0).sum()) / pairwise.size
    )
    return {
        "accuracy": float((predictions == truth).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "auroc": auroc,
        "predicted_malignant_rate": float(predictions.mean()),
        "brier": float(np.mean((probs - truth) ** 2)),
    }


def aligned_probabilities(
    original: list[dict], intervention: list[dict]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_keys = [row["key"] for row in original]
    if original_keys != [row["key"] for row in intervention]:
        raise ValueError("prediction records are not aligned")
    first = np.asarray([row["probability"] for row in original], dtype=float)
    second = np.asarray([row["probability"] for row in intervention], dtype=float)
    labels = np.asarray([row["label"] for row in original], dtype=int)
    return first, second, labels


def intervention_metrics(original: list[dict], intervention: list[dict]) -> dict[str, float]:
    first, second, _ = aligned_probabilities(original, intervention)
    return {
        "mean_absolute_probability_change": float(np.abs(second - first).mean()),
        "mean_signed_probability_change": float((second - first).mean()),
        "label_flip_rate": float(((first >= 0.5) != (second >= 0.5)).mean()),
    }


def stratified_bootstrap_mean_interval(
    values: np.ndarray,
    labels: np.ndarray,
    resamples: int = 2000,
    seed: int = 20260929,
) -> list[float]:
    if len(values) != len(labels):
        raise ValueError("values and labels must have equal length")
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels == label) for label in (0, 1)]
    if any(len(group) == 0 for group in groups):
        raise ValueError("stratified bootstrap requires both labels")
    estimates = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sampled = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        estimates[index] = float(values[sampled].mean())
    return [float(value) for value in np.quantile(estimates, [0.025, 0.975])]
