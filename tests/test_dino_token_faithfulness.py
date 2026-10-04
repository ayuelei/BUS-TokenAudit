from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.dino_token_faithfulness import (
    replace_patch_tokens,
    token_masks_from_path,
)


def test_token_masks_have_identical_nonoverlapping_shape(tmp_path: Path) -> None:
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[56:84, 70:98] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)

    lesion, control = token_masks_from_path(path)

    assert lesion.shape == (16, 16)
    assert int(lesion.sum()) == 4
    assert int(control.sum()) == int(lesion.sum())
    assert not np.logical_and(lesion, control).any()


def test_zero_token_replacement_preserves_cls_and_unselected_tokens() -> None:
    embeddings = torch.arange(2 * 6 * 3, dtype=torch.float32).reshape(2, 6, 3)
    selected = torch.tensor(
        [[True, False, False, True, False], [False, True, False, False, True]]
    )

    result = replace_patch_tokens(embeddings, selected, "zero")

    assert torch.equal(result[:, 0], embeddings[:, 0])
    assert torch.all(result[:, 1:][selected] == 0)
    assert torch.equal(result[:, 1:][~selected], embeddings[:, 1:][~selected])


def test_mean_token_replacement_uses_only_unselected_tokens() -> None:
    embeddings = torch.tensor([[[9.0], [1.0], [3.0], [5.0], [7.0]]])
    selected = torch.tensor([[True, False, True, False]])

    result = replace_patch_tokens(embeddings, selected, "mean")

    assert result[0, 0, 0] == 9
    assert result[0, 1, 0] == 5
    assert result[0, 3, 0] == 5
    assert result[0, 2, 0] == 3
    assert result[0, 4, 0] == 7
