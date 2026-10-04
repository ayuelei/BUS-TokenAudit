from __future__ import annotations

import json

import numpy as np
import torch

from src.token_distribution_diagnostic import (
    embedding_shift_diagnostics,
    replace_tokens_from_donors,
)
from src.token_spatial_controls import build_spatial_masks, paired_donor_mask


def run_demo() -> dict[str, object]:
    """Synthetic geometry/hidden-state check, not a clinical result."""
    lesion = np.zeros((16, 16), dtype=bool)
    lesion[6:9, 6:9] = True
    controls = build_spatial_masks(lesion, key="synthetic-demo", include_equal_count_controls=True)
    donor_mask = paired_donor_mask(lesion, controls.backgrounds[0], key="synthetic-demo|0")
    generator = torch.Generator().manual_seed(42)
    tokens = torch.randn((256, 32), generator=generator)
    selected = torch.from_numpy(lesion.reshape(-1))
    donors = torch.from_numpy(donor_mask.reshape(-1))
    replaced = replace_tokens_from_donors(tokens, selected, donors)
    assert torch.equal(replaced[~selected], tokens[~selected])
    return {
        "synthetic_only": True,
        "lesion_tokens": int(lesion.sum()),
        "background_counts": [int(mask.sum()) for mask in controls.backgrounds],
        "donor_tokens": int(donor_mask.sum()),
        "unselected_tokens_unchanged": True,
        "diagnostics": embedding_shift_diagnostics(tokens, selected, donors),
    }


def main() -> None:
    print(json.dumps(run_demo(), indent=2))


if __name__ == "__main__":
    main()
