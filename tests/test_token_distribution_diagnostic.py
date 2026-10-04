from __future__ import annotations

import torch

from src.token_distribution_diagnostic import (
    batched_replace_patch_tokens_from_donors,
    embedding_shift_diagnostics,
    replace_tokens_from_donors,
)


def test_replace_tokens_copies_exact_donor_values() -> None:
    tokens = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    selected = torch.tensor([True, False, True, False, False])
    donors = torch.tensor([False, True, False, True, False])
    output = replace_tokens_from_donors(tokens, selected, donors)
    assert torch.equal(output[selected], tokens[donors])
    assert torch.equal(output[~selected], tokens[~selected])


def test_batched_patch_replacement_preserves_cls_token() -> None:
    embeddings = torch.arange(48, dtype=torch.float32).reshape(2, 6, 4)
    selected = torch.tensor([[True, False, False, False, False], [False, True, False, False, False]])
    donors = torch.tensor([[False, True, False, False, False], [False, False, True, False, False]])
    output = batched_replace_patch_tokens_from_donors(embeddings, selected, donors)
    assert torch.equal(output[:, 0], embeddings[:, 0])
    assert torch.equal(output[0, 1], embeddings[0, 2])
    assert torch.equal(output[1, 2], embeddings[1, 3])


def test_embedding_shift_diagnostics_are_finite() -> None:
    tokens = torch.tensor(
        [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 1.0]]
    )
    selected = torch.tensor([True, True, False, False])
    donors = torch.tensor([False, False, True, True])
    result = embedding_shift_diagnostics(tokens, selected, donors)
    assert set(result) == {
        "mean_relative_norm_change",
        "donor_relative_norm_change",
        "mean_cosine_distance",
        "donor_cosine_distance",
    }
    assert all(torch.isfinite(torch.tensor(value)) for value in result.values())

