from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np


BOUNDARY_VARIANTS = ("erode1", "original", "dilate1", "dilate2")


@dataclass(frozen=True)
class SpatialMasks:
    lesion: np.ndarray
    backgrounds: tuple[np.ndarray, ...]
    near: np.ndarray | None = None
    far: np.ndarray | None = None
    random: tuple[np.ndarray, ...] = ()


def boundary_variants(mask: np.ndarray) -> dict[str, np.ndarray | None]:
    lesion = np.asarray(mask, dtype=np.uint8)
    if lesion.ndim != 2 or not lesion.any():
        raise ValueError("lesion mask must be a nonempty 2D array")
    kernel = np.ones((3, 3), dtype=np.uint8)
    eroded = cv2.erode(lesion, kernel, iterations=1).astype(bool)
    return {
        "erode1": eroded if eroded.any() else None,
        "original": lesion.astype(bool),
        "dilate1": cv2.dilate(lesion, kernel, iterations=1).astype(bool),
        "dilate2": cv2.dilate(lesion, kernel, iterations=2).astype(bool),
    }


def _translated_candidates(
    mask: np.ndarray, maximum_overlap_fraction: float
) -> list[np.ndarray]:
    selected = np.asarray(mask, dtype=bool)
    if selected.ndim != 2 or not selected.any():
        raise ValueError("selected mask must be a nonempty 2D array")
    coordinates = np.argwhere(selected)
    normalized = coordinates - coordinates.min(axis=0)
    shape_height, shape_width = normalized.max(axis=0) + 1
    maximum_overlap = int(np.floor(selected.sum() * maximum_overlap_fraction))
    candidates = []
    for top in range(selected.shape[0] - int(shape_height) + 1):
        for left in range(selected.shape[1] - int(shape_width) + 1):
            candidate = np.zeros_like(selected)
            shifted = normalized + np.asarray([top, left])
            candidate[shifted[:, 0], shifted[:, 1]] = True
            if np.array_equal(candidate, selected):
                continue
            if int(np.logical_and(candidate, selected).sum()) <= maximum_overlap:
                candidates.append(candidate)
    return candidates


def dispersed_translated_controls(
    mask: np.ndarray,
    count: int = 4,
    maximum_overlap_fraction: float = 0.01,
) -> tuple[np.ndarray, ...]:
    if count < 1:
        raise ValueError("control count must be positive")
    candidates = _translated_candidates(mask, maximum_overlap_fraction)
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} legal translated controls")
    lesion_centroid = np.argwhere(mask).mean(axis=0)
    centroids = np.asarray(
        [np.argwhere(candidate).mean(axis=0) for candidate in candidates]
    )
    distance_to_lesion = np.linalg.norm(centroids - lesion_centroid, axis=1)
    selected_indices: list[int] = []
    remaining = set(range(len(candidates)))
    for _ in range(count):
        if not selected_indices:
            scores = distance_to_lesion
        else:
            chosen_centroids = centroids[selected_indices]
            scores = np.min(
                np.linalg.norm(
                    centroids[:, None, :] - chosen_centroids[None, :, :], axis=2
                ),
                axis=1,
            )
        best = min(
            remaining,
            key=lambda index: (
                -float(scores[index]),
                int(np.argwhere(candidates[index])[:, 0].min()),
                int(np.argwhere(candidates[index])[:, 1].min()),
            ),
        )
        selected_indices.append(best)
        remaining.remove(best)
    return tuple(candidates[index] for index in selected_indices)


def distance_from_mask(mask: np.ndarray) -> np.ndarray:
    selected = np.asarray(mask, dtype=bool)
    if selected.ndim != 2 or not selected.any():
        raise ValueError("selected mask must be a nonempty 2D array")
    coordinates = np.indices(selected.shape).reshape(2, -1).T
    lesion_coordinates = np.argwhere(selected)
    distances = np.max(
        np.abs(coordinates[:, None, :] - lesion_coordinates[None, :, :]), axis=2
    ).min(axis=1)
    return distances.reshape(selected.shape)


def equal_count_near_far(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    selected = np.asarray(mask, dtype=bool)
    count = int(selected.sum())
    available = np.argwhere(~selected)
    if len(available) < count:
        raise ValueError("not enough non-lesion tokens for equal-count controls")
    distances = distance_from_mask(selected)[~selected]
    near_order = np.lexsort((available[:, 1], available[:, 0], distances))
    far_order = np.lexsort((available[:, 1], available[:, 0], -distances))

    def make(indices: np.ndarray) -> np.ndarray:
        output = np.zeros_like(selected)
        coordinates = available[indices[:count]]
        output[coordinates[:, 0], coordinates[:, 1]] = True
        return output

    return make(near_order), make(far_order)


def equal_count_random_masks(
    mask: np.ndarray,
    key: str,
    count: int = 4,
    seed: int = 20260929,
) -> tuple[np.ndarray, ...]:
    selected = np.asarray(mask, dtype=bool)
    token_count = int(selected.sum())
    available = np.argwhere(~selected)
    if len(available) < token_count:
        raise ValueError("not enough non-lesion tokens for random controls")
    outputs = []
    for replicate in range(count):
        digest = hashlib.sha256(
            f"{key}|{replicate}|{seed}".encode("utf-8")
        ).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        chosen = rng.choice(len(available), size=token_count, replace=False)
        output = np.zeros_like(selected)
        coordinates = available[chosen]
        output[coordinates[:, 0], coordinates[:, 1]] = True
        outputs.append(output)
    return tuple(outputs)


def paired_donor_mask(
    lesion: np.ndarray,
    background: np.ndarray,
    key: str,
    seed: int = 20260929,
) -> np.ndarray:
    lesion_mask = np.asarray(lesion, dtype=bool)
    background_mask = np.asarray(background, dtype=bool)
    if lesion_mask.shape != background_mask.shape:
        raise ValueError("lesion and background masks must have the same shape")
    token_count = int(lesion_mask.sum())
    if token_count == 0 or int(background_mask.sum()) != token_count:
        raise ValueError("lesion and background masks must have equal positive counts")
    if np.logical_and(lesion_mask, background_mask).any():
        raise ValueError("lesion and background masks must be disjoint")
    available = np.argwhere(~np.logical_or(lesion_mask, background_mask))
    if len(available) < token_count:
        raise ValueError("not enough tokens outside the paired regions")
    digest = hashlib.sha256(f"{key}|{seed}".encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    chosen = rng.choice(len(available), size=token_count, replace=False)
    donor = np.zeros_like(lesion_mask)
    coordinates = available[chosen]
    donor[coordinates[:, 0], coordinates[:, 1]] = True
    return donor


def build_spatial_masks(
    lesion_mask: np.ndarray,
    key: str,
    include_equal_count_controls: bool,
    background_count: int = 4,
    random_count: int = 4,
    maximum_occupancy: float = 0.40,
) -> SpatialMasks:
    lesion = np.asarray(lesion_mask, dtype=bool)
    occupancy = float(lesion.mean())
    if not lesion.any() or occupancy > maximum_occupancy:
        raise ValueError("mask is empty or exceeds the occupancy limit")
    backgrounds = dispersed_translated_controls(lesion, count=background_count)
    if not include_equal_count_controls:
        return SpatialMasks(lesion=lesion, backgrounds=backgrounds)
    near, far = equal_count_near_far(lesion)
    random = equal_count_random_masks(lesion, key=key, count=random_count)
    return SpatialMasks(
        lesion=lesion,
        backgrounds=backgrounds,
        near=near,
        far=far,
        random=random,
    )


def condition_masks(
    original_lesion: np.ndarray,
    key: str,
    eligibility: dict[str, bool] | None = None,
) -> dict[str, np.ndarray]:
    conditions: dict[str, np.ndarray] = {}
    for variant, mask in boundary_variants(original_lesion).items():
        if mask is None or (eligibility is not None and not eligibility[variant]):
            continue
        spatial = build_spatial_masks(
            mask,
            key=f"{key}|{variant}",
            include_equal_count_controls=variant == "original",
        )
        conditions[f"{variant}_lesion"] = spatial.lesion
        for index, background in enumerate(spatial.backgrounds):
            conditions[f"{variant}_background{index}"] = background
        if variant == "original":
            if spatial.near is None or spatial.far is None:
                raise RuntimeError("original spatial controls were not generated")
            conditions["original_near"] = spatial.near
            conditions["original_far"] = spatial.far
            for index, random in enumerate(spatial.random):
                conditions[f"original_random{index}"] = random
    return conditions
