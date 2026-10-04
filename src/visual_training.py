from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


class UltrasoundDataset(Dataset):
    """Shared classification loader; identical to the original pilot loader."""

    def __init__(self, rows: list[dict[str, str]], transform: v2.Compose) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image = Image.open(row["image_path"]).convert("RGB")
        return self.transform(image), int(row["label"])


def binary_metrics(labels: list[int], probabilities: list[float]) -> dict[str, float]:
    """Preserve the recorded training metric implementation, including ties."""
    truth = np.asarray(labels, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    preds = (probs >= 0.5).astype(int)
    recalls = [float((preds[truth == label] == label).mean()) for label in (0, 1)]
    positive = probs[truth == 1]
    negative = probs[truth == 0]
    pairwise = positive[:, None] - negative[None, :]
    auroc = float(((pairwise > 0).sum() + 0.5 * (pairwise == 0).sum()) / pairwise.size)
    return {
        "accuracy": float((preds == truth).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "auroc": auroc,
        "predicted_malignant_rate": float(preds.mean()),
        "brier": float(np.mean((probs - truth) ** 2)),
    }
