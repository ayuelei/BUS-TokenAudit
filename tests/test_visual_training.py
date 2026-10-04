from __future__ import annotations

import numpy as np

from src.bus_faithbench import binary_metrics as analysis_metrics
from src.visual_training import binary_metrics


def test_shared_training_metrics_match_analysis_with_ties() -> None:
    truth = [0, 0, 1, 1]
    probabilities = [0.2, 0.5, 0.5, 0.8]
    result = binary_metrics(truth, probabilities)
    expected = analysis_metrics(truth, probabilities)
    for name, value in result.items():
        assert np.isclose(value, expected[name])
