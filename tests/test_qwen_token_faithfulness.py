from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.qwen_token_faithfulness import (
    insert_visual_tokens,
    qwen_token_masks,
    replace_visual_tokens,
)


def test_qwen_dynamic_grid_masks_are_count_matched(tmp_path: Path) -> None:
    mask = np.zeros((280, 336), dtype=np.uint8)
    mask[56:112, 84:140] = 255
    path = tmp_path / "mask.png"
    Image.fromarray(mask).save(path)

    lesion, control = qwen_token_masks(path, (1, 20, 24))

    assert lesion.shape == (10, 12)
    assert int(lesion.sum()) > 0
    assert int(control.sum()) == int(lesion.sum())
    assert not np.logical_and(lesion, control).any()


def test_qwen_visual_mean_replacement_preserves_unselected() -> None:
    embeddings = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    selected = torch.tensor([True, False, False, True, False])

    result = replace_visual_tokens(embeddings, selected, "mean")

    expected = embeddings[~selected].mean(dim=0)
    assert torch.allclose(result[selected], expected.expand(2, -1))
    assert torch.equal(result[~selected], embeddings[~selected])


def test_insert_visual_tokens_only_replaces_placeholders() -> None:
    text = torch.zeros((1, 5, 3), dtype=torch.float32)
    ids = torch.tensor([[7, 99, 99, 8, 9]])
    visual = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    result = insert_visual_tokens(text, ids, 99, visual)

    assert torch.equal(result[0, 1:3], visual)
    assert torch.equal(result[0, [0, 3, 4]], torch.zeros((3, 3)))
