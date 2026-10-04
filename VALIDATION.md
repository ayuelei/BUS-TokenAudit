# Release checks performed on 2026-10-04

These are packaging/reproduction checks, **not a new clinical experiment**.

## Directory cleanup verification

The 2026-10-04 cleanup archives 22 historical protocol/decision/novelty documents
locally and consolidates current analysis definitions. It does not remove paper
baselines, ablations, negative findings or saved prediction evidence. Against
the pre-cleanup MIT export:

- All 146 pre-existing computation/test/config/manifest/output files are
  byte-identical, including 47 saved prediction/result JSONs and 35 manifests.
- All 171,026 numeric result fields agree with maximum absolute difference 0.
  Three matching undefined NaNs and one matching signed infinite ratio in the
  historical oracle-ROI control are retained, not replaced with finite numbers.
- Recalculation of the spatial, donor and correctness summaries matches all
  3,785 numeric/Boolean fields exactly, including the negative correctness result.
- The expanded public package has 45 passing unit tests; source-workspace tests
  have 113 passes. Inventory/import checks and eight linked-manifest checks pass.

No image-level inference, training, model download or locked-cohort access was
performed. Exact saved-prediction equality is not a claim that retraining or
running new inference on different hardware is guaranteed bitwise identical.
Git history has not been rewritten.

## Initial release verification

| Check | Observed result |
|---|---|
| Export inventory / private-path / credential-pattern / local-import check | Passed; eight spatial/donor manifest hash references verified |
| Public-package CPU unit tests in the development environment | 39 passed; no dataset images or model downloads |
| Synthetic hidden-token demonstration | Passed; four equal-count backgrounds; unselected vectors unchanged |
| DINOv2 and Qwen training CLI imports / recorded-command rendering | Passed; no training performed |
| Statistics in a newly installed, non-system-site-packages Python 3.12 environment | Passed; no PyTorch, patient images, weights or inference needed |
| Spatial/boundary numeric/Boolean comparison | 747 fields matched; max absolute difference 0 |
| Donor-replacement comparison | 339 fields matched; max absolute difference 0 |
| Correctness/selection comparison | 2,699 fields matched; max absolute difference 0; three matching undefined NaNs preserved |
| Quantitative figure generation in the same clean statistical environment | Passed; 42 SVG/PDF/PNG output files generated |
| Citation metadata | Parsed and checked against the CFF 1.2.0 schema |

The clean statistics environment used NumPy 2.2.6 and headless OpenCV 4.13.0.90,
along with the pinned scientific dependencies. Initial dependency download from
the configured mirror timed out; installation succeeded from the official
Python Package Index. A separate download of the CPU PyTorch wheel timed out.
Consequently, **clean-environment model/CPU-token installation is not claimed
to have passed**; token unit tests used the existing PyTorch environment.

No GPU retraining or image-level inference was performed during release
preparation. Model weights, clinical text, raw/spotcheck images, manuscript
drafts and excluded cohorts are not uploaded. GitHub Actions has a workflow
for future CPU/statistical checks; its presence is not evidence of a run passing.

Before public visibility: confirm code ownership, permissible metadata
redistribution, publication author/citation details and any planned weight release.
