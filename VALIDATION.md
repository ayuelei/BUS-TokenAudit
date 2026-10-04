# Release checks performed on 2026-10-04

These are packaging/reproduction checks, **not a new clinical experiment**.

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

Before public visibility: confirm code ownership/license, permissible metadata
redistribution, publication author/citation details and any planned weight release.
