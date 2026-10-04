from __future__ import annotations

import numpy as np
import pytest

from src.token_spatial_controls import (
    boundary_variants,
    build_spatial_masks,
    condition_masks,
    dispersed_translated_controls,
    equal_count_near_far,
    equal_count_random_masks,
    paired_donor_mask,
)


def sample_mask() -> np.ndarray:
    mask = np.zeros((8, 8), dtype=bool)
    mask[3:5, 3:5] = True
    return mask


def test_boundary_variants_change_area_in_expected_order() -> None:
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    variants = boundary_variants(mask)
    counts = [int(variants[name].sum()) for name in variants]
    assert counts == sorted(counts)
    assert counts[1] == int(mask.sum())


def test_small_mask_erosion_is_unavailable() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    assert boundary_variants(mask)["erode1"] is None


def test_translated_controls_preserve_shape_count_and_do_not_overlap() -> None:
    mask = sample_mask()
    controls = dispersed_translated_controls(mask, count=4)
    assert len(controls) == 4
    assert len({control.tobytes() for control in controls}) == 4
    for control in controls:
        assert int(control.sum()) == int(mask.sum())
        assert not np.logical_and(mask, control).any()


def test_near_and_far_have_equal_count_and_expected_distance() -> None:
    mask = sample_mask()
    near, far = equal_count_near_far(mask)
    assert int(near.sum()) == int(mask.sum()) == int(far.sum())
    assert not np.logical_and(mask, near).any()
    assert not np.logical_and(mask, far).any()
    near_coordinates = np.argwhere(near)
    far_coordinates = np.argwhere(far)
    assert np.abs(near_coordinates - np.asarray([3.5, 3.5])).max(axis=1).mean() < np.abs(
        far_coordinates - np.asarray([3.5, 3.5])
    ).max(axis=1).mean()


def test_random_masks_are_deterministic_equal_count_and_keyed() -> None:
    mask = sample_mask()
    first = equal_count_random_masks(mask, "cohort|model|case", count=4)
    second = equal_count_random_masks(mask, "cohort|model|case", count=4)
    other = equal_count_random_masks(mask, "cohort|model|other", count=4)
    assert all(np.array_equal(left, right) for left, right in zip(first, second))
    assert any(not np.array_equal(left, right) for left, right in zip(first, other))
    assert all(int(value.sum()) == int(mask.sum()) for value in first)


def test_build_spatial_masks_enforces_occupancy() -> None:
    with pytest.raises(ValueError, match="occupancy"):
        build_spatial_masks(
            np.ones((4, 4), dtype=bool), "case", include_equal_count_controls=True
        )


def test_condition_masks_include_all_original_controls() -> None:
    conditions = condition_masks(
        sample_mask(),
        "breast|dino|case",
        eligibility={
            "erode1": False,
            "original": True,
            "dilate1": False,
            "dilate2": False,
        },
    )
    assert set(conditions) == {
        "original_lesion",
        "original_background0",
        "original_background1",
        "original_background2",
        "original_background3",
        "original_near",
        "original_far",
        "original_random0",
        "original_random1",
        "original_random2",
        "original_random3",
    }


def test_paired_donor_mask_is_deterministic_and_disjoint() -> None:
    lesion = sample_mask()
    background = dispersed_translated_controls(lesion, count=1)[0]
    donor = paired_donor_mask(lesion, background, "breast|dino|case|0")
    repeated = paired_donor_mask(lesion, background, "breast|dino|case|0")
    assert np.array_equal(donor, repeated)
    assert int(donor.sum()) == int(lesion.sum())
    assert not np.logical_and(donor, lesion).any()
    assert not np.logical_and(donor, background).any()
