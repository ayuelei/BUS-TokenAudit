from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


BUSBRA_ROOT = Path("data/BUSBRA")
DEVELOPMENT_DEVICES = (
    "GE Logiq 5 @10-12MHz",
    "GE Logiq 7 @10-14MHz",
)
HELD_DEVICE = "Toshiba Aplio 300 @12-14 MHz"


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("cannot write an empty manifest")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_busbra_records(root: Path = BUSBRA_ROOT) -> list[dict[str, str]]:
    metadata = pd.read_csv(root / "bus_data.csv")
    records: list[dict[str, str]] = []
    for row in metadata.itertuples(index=False):
        key = str(row.ID)
        image_path = root / "Images" / f"{key}.png"
        mask_path = root / "Masks" / f"mask_{key.removeprefix('bus_')}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"missing image/mask pair for {key}")
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise ValueError(f"image/mask size mismatch for {key}")
            if not np.asarray(mask.convert("L")).any():
                raise ValueError(f"empty mask for {key}")
        records.append(
            {
                "key": key,
                "patient_id": f"BUSBRA@{int(row.Case):04d}",
                "source_dataset": "BUSBRA",
                "device": str(row.Device),
                "label": "1" if str(row.Pathology).lower() == "malignant" else "0",
                "image_path": str(image_path),
                "mask_path": str(mask_path),
            }
        )
    return records


def patient_stratified_split(
    rows: list[dict[str, str]], seed: int = 20260928, validation_fraction: float = 0.2
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    by_patient: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_patient[row["patient_id"]].append(row)
    patient_rows = []
    for patient_id, group in by_patient.items():
        labels = {row["label"] for row in group}
        devices = {row["device"] for row in group}
        if len(labels) != 1 or len(devices) != 1:
            raise ValueError(f"inconsistent metadata within patient {patient_id}")
        patient_rows.append((patient_id, next(iter(labels)), next(iter(devices))))

    rng = np.random.default_rng(seed)
    validation_patients: set[str] = set()
    for device in DEVELOPMENT_DEVICES:
        for label in ("0", "1"):
            candidates = sorted(
                patient_id
                for patient_id, patient_label, patient_device in patient_rows
                if patient_label == label and patient_device == device
            )
            rng.shuffle(candidates)
            count = max(1, round(len(candidates) * validation_fraction))
            validation_patients.update(candidates[:count])

    train = [
        row
        for row in rows
        if row["device"] in DEVELOPMENT_DEVICES
        and row["patient_id"] not in validation_patients
    ]
    validation = [
        row
        for row in rows
        if row["device"] in DEVELOPMENT_DEVICES
        and row["patient_id"] in validation_patients
    ]
    held_device = [row for row in rows if row["device"] == HELD_DEVICE]
    if {row["patient_id"] for row in train} & {
        row["patient_id"] for row in validation
    }:
        raise ValueError("patient leakage between training and validation")
    return train, validation, held_device


def load_image_mask(row: dict[str, str]) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    mask = np.asarray(Image.open(row["mask_path"]).convert("L")) > 0
    if image.shape[:2] != mask.shape:
        raise ValueError(f"image/mask size mismatch for {row['key']}")
    if not mask.any():
        raise ValueError(f"empty mask for {row['key']}")
    return image, mask.astype(np.uint8)


def bounding_box(mask: np.ndarray) -> tuple[int, int, int, int]:
    y, x = np.where(mask > 0)
    if not len(x):
        raise ValueError("mask is empty")
    return int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1


def lesion_crop(
    image: np.ndarray, mask: np.ndarray, padding_fraction: float = 0.25
) -> np.ndarray:
    x0, y0, x1, y1 = bounding_box(mask)
    height, width = image.shape[:2]
    pad_x = round((x1 - x0) * padding_fraction)
    pad_y = round((y1 - y0) * padding_fraction)
    x0, x1 = max(0, x0 - pad_x), min(width, x1 + pad_x)
    y0, y1 = max(0, y0 - pad_y), min(height, y1 + pad_y)
    return image[y0:y1, x0:x1].copy()


def dilate_mask(mask: np.ndarray, fraction: float = 0.02) -> np.ndarray:
    radius = max(2, round(max(mask.shape) * fraction))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
    )
    return cv2.dilate((mask > 0).astype(np.uint8), kernel)


def inpaint_lesion(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    expanded = dilate_mask(mask)
    radius = max(3, round(max(image.shape[:2]) * 0.008))
    return cv2.inpaint(image, expanded * 255, radius, cv2.INPAINT_TELEA)


def matched_control_mask(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    x0, y0, x1, y1 = bounding_box(mask)
    shape = mask[y0:y1, x0:x1]
    box_height, box_width = shape.shape
    positions = (
        (0, 0),
        (width - box_width, 0),
        (0, height - box_height),
        (width - box_width, height - box_height),
    )
    lesion_center = np.asarray([(x0 + x1) / 2, (y0 + y1) / 2])
    candidates = []
    for left, top in positions:
        right, bottom = left + box_width, top + box_height
        if right > width or bottom > height:
            continue
        candidate = np.zeros_like(mask)
        candidate[top:bottom, left:right] = shape
        overlap = float(np.logical_and(candidate, mask).sum()) / float(mask.sum())
        center = np.asarray([left + box_width / 2, top + box_height / 2])
        candidates.append((overlap, -float(np.linalg.norm(center - lesion_center)), candidate))
    if not candidates:
        raise ValueError("cannot place a matched control mask")
    best = min(candidates, key=lambda item: (item[0], item[1]))
    if best[0] > 0.01:
        raise ValueError("cannot place a matched control mask with <=1% overlap")
    return best[2]


def control_eligible(row: dict[str, str]) -> bool:
    _, mask = load_image_mask(row)
    try:
        matched_control_mask(mask)
    except ValueError:
        return False
    return True


def remove_control_region(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    control = dilate_mask(matched_control_mask(mask))
    radius = max(3, round(max(image.shape[:2]) * 0.008))
    return cv2.inpaint(image, control * 255, radius, cv2.INPAINT_TELEA)


def feathered_gaussian_suppression(
    image: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Suppress local texture with a feathered edit of a supplied region."""
    expanded = dilate_mask(mask)
    scale = max(image.shape[:2])
    sigma = max(3.0, scale * 0.03)
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma)
    feather = max(1.0, scale * 0.004)
    alpha = cv2.GaussianBlur(
        expanded.astype(np.float32), (0, 0), sigmaX=feather, sigmaY=feather
    )[..., None]
    composite = alpha * blurred.astype(np.float32) + (1 - alpha) * image.astype(
        np.float32
    )
    return np.clip(composite, 0, 255).astype(np.uint8)


def feathered_local_mean_occlusion(
    image: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Replace a region with its surrounding mean using a feathered boundary."""
    expanded = dilate_mask(mask)
    scale = max(image.shape[:2])
    outer_radius = max(3, round(scale * 0.04))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * outer_radius + 1, 2 * outer_radius + 1)
    )
    outer = cv2.dilate(expanded, kernel)
    ring = (outer > 0) & (expanded == 0)
    pixels = image[ring] if ring.any() else image.reshape(-1, image.shape[2])
    fill = pixels.mean(axis=0)
    replacement = np.broadcast_to(fill, image.shape).astype(np.float32)
    feather = max(1.0, scale * 0.004)
    alpha = cv2.GaussianBlur(
        expanded.astype(np.float32), (0, 0), sigmaX=feather, sigmaY=feather
    )[..., None]
    composite = alpha * replacement + (1 - alpha) * image.astype(np.float32)
    return np.clip(composite, 0, 255).astype(np.uint8)


def background_swap(
    image: np.ndarray,
    mask: np.ndarray,
    donor_image: np.ndarray,
    donor_mask: np.ndarray,
) -> np.ndarray:
    """Keep the complete ROI crop while replacing its distant background."""
    donor_background = inpaint_lesion(donor_image, donor_mask)
    height, width = image.shape[:2]
    donor_background = cv2.resize(
        donor_background, (width, height), interpolation=cv2.INTER_LINEAR
    )
    x0, y0, x1, y1 = bounding_box(mask)
    pad_x = round((x1 - x0) * 0.35)
    pad_y = round((y1 - y0) * 0.35)
    x0, x1 = max(0, x0 - pad_x), min(width, x1 + pad_x)
    y0, y1 = max(0, y0 - pad_y), min(height, y1 + pad_y)
    context = np.zeros(mask.shape, dtype=np.float32)
    context[y0:y1, x0:x1] = 1
    sigma = max(1.0, max(mask.shape) * 0.006)
    alpha = cv2.GaussianBlur(context, (0, 0), sigmaX=sigma, sigmaY=sigma)
    alpha = np.clip(alpha, 0, 1)[..., None]
    composite = alpha * image.astype(np.float32) + (1 - alpha) * donor_background.astype(
        np.float32
    )
    return np.clip(composite, 0, 255).astype(np.uint8)


def label_relation_donors(
    rows: list[dict[str, str]], relation: str
) -> dict[str, dict[str, str]]:
    if relation not in {"same", "opposite"}:
        raise ValueError("relation must be 'same' or 'opposite'")
    statistics = {}
    for row in rows:
        image, mask = load_image_mask(row)
        statistics[row["key"]] = (
            float(mask.mean()),
            float(image.shape[1] / image.shape[0]),
        )
    donors = {}
    for row in rows:
        area, aspect = statistics[row["key"]]
        candidates = [
            candidate
            for candidate in rows
            if (candidate["label"] == row["label"]) == (relation == "same")
            and candidate["device"] == row["device"]
            and candidate["patient_id"] != row["patient_id"]
        ]
        if not candidates:
            raise ValueError(f"no {relation}-label donor for {row['key']}")
        donors[row["key"]] = min(
            candidates,
            key=lambda candidate: (
                abs(statistics[candidate["key"]][0] - area)
                + 0.1 * abs(statistics[candidate["key"]][1] - aspect),
                candidate["key"],
            ),
        )
    return donors


def opposite_label_donors(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    return label_relation_donors(rows, "opposite")


def render_variant(
    row: dict[str, str],
    input_mode: str,
    variant: str = "original",
    donor: dict[str, str] | None = None,
) -> Image.Image:
    image, mask = load_image_mask(row)
    if variant == "lesion_removed":
        image = inpaint_lesion(image, mask)
    elif variant == "control_removed":
        image = remove_control_region(image, mask)
    elif variant == "lesion_blurred":
        image = feathered_gaussian_suppression(image, mask)
    elif variant == "control_blurred":
        image = feathered_gaussian_suppression(image, matched_control_mask(mask))
    elif variant == "lesion_mean_occluded":
        image = feathered_local_mean_occlusion(image, mask)
    elif variant == "control_mean_occluded":
        image = feathered_local_mean_occlusion(image, matched_control_mask(mask))
    elif variant.startswith("background_swap"):
        if donor is None:
            raise ValueError(f"{variant} requires a donor")
        donor_image, donor_mask = load_image_mask(donor)
        image = background_swap(image, mask, donor_image, donor_mask)
    elif variant != "original":
        raise ValueError(f"unknown variant: {variant}")

    if input_mode == "roi":
        image = lesion_crop(image, mask)
    elif input_mode != "full":
        raise ValueError(f"unknown input mode: {input_mode}")
    return Image.fromarray(image)
