from __future__ import annotations

import torch
import torch.nn.functional as functional


def replace_tokens_from_donors(
    tokens: torch.Tensor,
    selected: torch.Tensor,
    donors: torch.Tensor,
) -> torch.Tensor:
    if tokens.ndim != 2 or selected.ndim != 1 or donors.ndim != 1:
        raise ValueError("expected tokens [N,D] and masks [N]")
    if len(tokens) != len(selected) or len(tokens) != len(donors):
        raise ValueError("token and mask lengths differ")
    selected = selected.bool()
    donors = donors.bool()
    if not selected.any() or int(selected.sum()) != int(donors.sum()):
        raise ValueError("selected and donor masks must have equal positive counts")
    if torch.logical_and(selected, donors).any():
        raise ValueError("selected and donor masks must be disjoint")
    output = tokens.clone()
    output[selected] = tokens[donors]
    return output


def batched_replace_patch_tokens_from_donors(
    embeddings: torch.Tensor,
    selected: torch.Tensor,
    donors: torch.Tensor,
) -> torch.Tensor:
    if embeddings.ndim != 3 or selected.ndim != 2 or donors.ndim != 2:
        raise ValueError("expected embeddings [B,N+1,D] and masks [B,N]")
    if embeddings.shape[:2] != (selected.shape[0], selected.shape[1] + 1):
        raise ValueError("patch mask shape does not match embeddings")
    if selected.shape != donors.shape:
        raise ValueError("selected and donor masks must align")
    output = embeddings.clone()
    for batch_index in range(len(embeddings)):
        output[batch_index, 1:] = replace_tokens_from_donors(
            embeddings[batch_index, 1:],
            selected[batch_index],
            donors[batch_index],
        )
    return output


def embedding_shift_diagnostics(
    tokens: torch.Tensor,
    selected: torch.Tensor,
    donors: torch.Tensor,
    epsilon: float = 1e-8,
) -> dict[str, float]:
    selected = selected.bool()
    donors = donors.bool()
    if tokens.ndim != 2 or len(tokens) != len(selected) or len(tokens) != len(donors):
        raise ValueError("token and mask shapes do not align")
    if int(selected.sum()) == 0 or int(selected.sum()) != int(donors.sum()):
        raise ValueError("selected and donor counts must be equal and positive")
    original = tokens[selected].float()
    donor_values = tokens[donors].float()
    mean_value = tokens[~selected].float().mean(dim=0, keepdim=True).expand_as(original)
    original_norm = torch.linalg.vector_norm(original, dim=1).clamp_min(epsilon)

    def relative_norm_change(replacements: torch.Tensor) -> float:
        replacement_norm = torch.linalg.vector_norm(replacements, dim=1)
        return float((torch.abs(replacement_norm - original_norm) / original_norm).mean().item())

    def cosine_distance(replacements: torch.Tensor) -> float:
        similarity = functional.cosine_similarity(original, replacements, dim=1)
        return float((1.0 - similarity).mean().item())

    return {
        "mean_relative_norm_change": relative_norm_change(mean_value),
        "donor_relative_norm_change": relative_norm_change(donor_values),
        "mean_cosine_distance": cosine_distance(mean_value),
        "donor_cosine_distance": cosine_distance(donor_values),
    }
