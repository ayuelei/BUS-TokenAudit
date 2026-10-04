from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.lesion_grounding import matched_control_mask


def lesion_token_mask_from_path(
    mask_path: Path,
    coverage_threshold: float = 0.25,
    image_size: int = 224,
    patch_size: int = 14,
) -> np.ndarray:
    mask = (
        np.asarray(Image.open(mask_path).convert("L"), dtype=np.float32) / 255.0
    )
    resized = cv2.resize(
        mask, (image_size, image_size), interpolation=cv2.INTER_AREA
    )
    grid_size = image_size // patch_size
    coverage = resized.reshape(
        grid_size, patch_size, grid_size, patch_size
    ).mean(axis=(1, 3))
    lesion = (coverage >= coverage_threshold).astype(np.uint8)
    if not lesion.any():
        raise ValueError("mask does not cover any token at the frozen threshold")
    return lesion


def token_masks_from_path(
    mask_path: Path,
    coverage_threshold: float = 0.25,
    image_size: int = 224,
    patch_size: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    lesion = lesion_token_mask_from_path(
        mask_path,
        coverage_threshold=coverage_threshold,
        image_size=image_size,
        patch_size=patch_size,
    )
    control = matched_control_mask(lesion)
    if int(control.sum()) != int(lesion.sum()):
        raise ValueError("matched token control changed the token count")
    return lesion.astype(bool), control.astype(bool)


def token_eligible(
    mask_path: Path,
    maximum_tokens: int = 64,
    coverage_threshold: float = 0.25,
) -> tuple[bool, int]:
    try:
        lesion = lesion_token_mask_from_path(
            mask_path, coverage_threshold=coverage_threshold
        )
    except ValueError:
        return False, 0
    count = int(lesion.sum())
    if not 1 <= count <= maximum_tokens:
        return False, count
    try:
        matched_control_mask(lesion)
    except ValueError:
        return False, count
    return True, count


def replace_patch_tokens(
    embeddings: torch.Tensor,
    selected: torch.Tensor,
    replacement: str,
) -> torch.Tensor:
    if embeddings.ndim != 3 or selected.ndim != 2:
        raise ValueError("expected embeddings [B,N+1,D] and mask [B,N]")
    patch_tokens = embeddings[:, 1:]
    if patch_tokens.shape[:2] != selected.shape:
        raise ValueError("token mask shape does not match patch sequence")
    if selected.dtype != torch.bool:
        selected = selected.bool()
    if torch.any(selected.sum(dim=1) == 0) or torch.any(
        selected.sum(dim=1) == selected.shape[1]
    ):
        raise ValueError("each intervention must select some but not all patches")
    if replacement == "mean":
        keep = (~selected).to(patch_tokens.dtype).unsqueeze(-1)
        values = (patch_tokens * keep).sum(dim=1, keepdim=True) / keep.sum(
            dim=1, keepdim=True
        )
    elif replacement == "zero":
        values = torch.zeros_like(patch_tokens[:, :1])
    else:
        raise ValueError(f"unknown replacement: {replacement}")
    replaced = torch.where(selected.unsqueeze(-1), values, patch_tokens)
    return torch.cat([embeddings[:, :1], replaced], dim=1)


def token_intervention_logits(
    model: torch.nn.Module,
    pixel_values: torch.Tensor,
    selected: torch.Tensor | None = None,
    replacement: str | None = None,
) -> torch.Tensor:
    embedding_output = model.dinov2.embeddings(pixel_values)
    if selected is not None:
        if replacement is None:
            raise ValueError("replacement is required with a token mask")
        embedding_output = replace_patch_tokens(
            embedding_output, selected, replacement
        )
    return dino_logits_from_embeddings(model, embedding_output)


def dino_logits_from_embeddings(
    model: torch.nn.Module, embedding_output: torch.Tensor
) -> torch.Tensor:
    head_mask = model.dinov2.get_head_mask(
        None, model.dinov2.config.num_hidden_layers
    )
    encoder_outputs = model.dinov2.encoder(
        embedding_output,
        head_mask=head_mask,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
    )
    sequence = model.dinov2.layernorm(encoder_outputs[0])
    linear_input = torch.cat(
        [sequence[:, 0], sequence[:, 1:].mean(dim=1)], dim=1
    )
    return model.classifier(linear_input)
