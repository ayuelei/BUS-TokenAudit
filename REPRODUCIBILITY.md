# Reproduction levels

1. **Offline statistics:** no patient images, model weights, GPU or model network
   calls. Recompute the 2,000-resample analyses from saved per-case outputs.
2. **CPU geometry/intervention tests:** add CPU PyTorch/torchvision; synthetic
   inputs only. No clinical inference occurs.
3. **Image/model reruns:** authorized data, model cache and adapted weights are
   required. Retraining stochastic neural networks is not guaranteed bitwise
   identical across hardware/library changes.

Recorded experiments: Python 3.12.6, PyTorch 2.4.1 / CUDA 12.4, torchvision
0.19.1, Transformers 4.49.0, PEFT 0.14.0, qwen-vl-utils 0.0.10, NumPy 2.2.6,
pandas 2.2.3, scikit-learn 1.5.2, SciPy 1.14.1, Pillow 10.4, Matplotlib 3.9.2;
OpenCV 4.13 was recorded in the manuscript. The public environment installs
the single headless OpenCV 4.13.0.90 distribution to avoid wheel collisions.
The current development workspace had both OpenCV wheel variants installed
and imported cv2 5.0.0 on 2026-10-04; public-environment checks are recorded
separately rather than rewriting historical environment claims. pytest and
Accelerate ranges are installation support, not claimed frozen experiment pins.

Training seeds are 42/43/44. Geometric controls and bootstrap use their recorded
date-based seeds. BrEaST bootstrap units are cases; BUS-UCLM bootstrap units
are patient codes, retaining all images of sampled patients. Seed probabilities
are averaged before outcome effects are computed.

`python -m scripts.reproduce_saved_results --output-dir verification` writes
regenerated summaries and a numeric-comparison report to a new directory.
It never changes the published saved summaries and does not add a new
experiment, perform inference or open excluded cohorts.

Full GPU reruns have **not** been performed as part of repository packaging.
The packaging/validation report documents checks actually run, not future
claims. MIT covers original software/documentation; author/DOI, redistribution of weights and final
dataset-metadata permissions need owner review before public release.

For directory-cleanup verification, use
`python -m scripts.verify_cleanup_consistency --before /path/to/archived-export`.
It checks exact bytes for every previously published computation file, model
configuration, manifest and saved output, including prediction identities and
ordering. It also checks all numeric result leaves; it performs no model
inference and never reads patient image files. Archive directories are not part
of this public working tree. Analysis definitions are consolidated in
`docs/AUDIT_SPECIFICATION.md`; necessary corrections/exposure disclosures remain.
