from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.lesion_grounding import matched_control_mask


def qwen_token_masks(
    mask_path: Path,
    grid_thw: tuple[int, int, int] | list[int],
    coverage_threshold: float = 0.25,
    spatial_merge_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    temporal, grid_height, grid_width = (int(value) for value in grid_thw)
    if temporal != 1:
        raise ValueError("the gate supports one static image per case")
    if grid_height % spatial_merge_size or grid_width % spatial_merge_size:
        raise ValueError("visual grid is not divisible by the spatial merge size")
    merged_height = grid_height // spatial_merge_size
    merged_width = grid_width // spatial_merge_size
    mask = (
        np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
    )
    coverage = cv2.resize(
        mask, (merged_width, merged_height), interpolation=cv2.INTER_AREA
    )
    lesion = (coverage >= coverage_threshold).astype(np.uint8)
    if not lesion.any():
        raise ValueError("mask does not cover any post-merger visual token")
    control = matched_control_mask(lesion)
    if int(control.sum()) != int(lesion.sum()):
        raise ValueError("matched Qwen token control changed the token count")
    return lesion.astype(bool), control.astype(bool)


def replace_visual_tokens(
    image_embeds: torch.Tensor,
    selected: torch.Tensor,
    replacement: str,
) -> torch.Tensor:
    if image_embeds.ndim != 2 or selected.ndim != 1:
        raise ValueError("expected visual embeddings [N,D] and mask [N]")
    if len(image_embeds) != len(selected):
        raise ValueError("visual-token mask length mismatch")
    selected = selected.bool()
    if not selected.any() or selected.all():
        raise ValueError("intervention must select some but not all visual tokens")
    if replacement == "mean":
        value = image_embeds[~selected].mean(dim=0, keepdim=True)
    elif replacement == "zero":
        value = torch.zeros_like(image_embeds[:1])
    else:
        raise ValueError(f"unknown replacement: {replacement}")
    output = image_embeds.clone()
    output[selected] = value
    return output


def insert_visual_tokens(
    text_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    image_embeds: torch.Tensor,
) -> torch.Tensor:
    mask = input_ids == image_token_id
    if int(mask.sum()) != len(image_embeds):
        raise ValueError("image placeholder count does not match visual embeddings")
    output = text_embeds.clone()
    expanded = mask.unsqueeze(-1).expand_as(output)
    return output.masked_scatter(
        expanded, image_embeds.to(output.device, output.dtype)
    )
