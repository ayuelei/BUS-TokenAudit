# Token spatial-control robustness gate: frozen protocol

**Frozen:** 2026-09-29, before generating any predictions for this gate.

## Question

The completed hidden-token studies used one equal-shape translated background
control. This gate asks whether the reported lesion dependence survives three
prespecified challenges:

1. replacing the single control with four spatially dispersed legal background
   translations;
2. changing the lesion-mask boundary by one-token erosion and one- or two-token
   dilation; and
3. comparing the lesion with equal-count perilesional, far-background, and
   random-token interventions.

This is a robustness and mechanism-strengthening gate. It does not train a new
model and does not test whether token dependence predicts diagnostic errors;
that hypothesis has already received a NO-GO verdict.

## Frozen models and cohorts

- DINOv2-base classifiers trained with seeds 42, 43, and 44.
- Qwen2.5-VL-3B LoRA classifiers trained with seeds 42, 43, and 44.
- BrEaST-Lesions, using the already-audited public cohort and masks.
- BUS-UCLM, using only `manifests/token_external_replication_v2`, which passed
  the prespecified duplicate audit before inference.

The official BUS-CoT test set, BUSI-WHU, UDIAT, and the held Toshiba device are
not opened by this gate. No model selection or further training is permitted.

## Token masks

The image-to-token geometry, 25% mask-coverage threshold, prompt, class-token
score, and hidden-token mean replacement are exactly those used by the completed
DINOv2 and Qwen token-faithfulness gates.

For each original lesion-token mask `L`:

- `erode1`: one 8-connected binary erosion; unavailable if empty;
- `original`: `L`;
- `dilate1`: one 8-connected binary dilation;
- `dilate2`: two 8-connected binary dilations.

A boundary variant is eligible only when it is nonempty, occupies at most 40%
of the visual-token grid, and has at least four legal translated controls.
Results for each boundary are computed on its own frozen eligible subset. A
separate common-boundary subset contains cases eligible for all four variants
and is used for direct boundary comparisons.

## Spatial controls

### Four matched-background translations

All translations of the exact selected-token shape that remain inside the grid
and overlap the selected mask by at most 1% of selected tokens are enumerated.
Four controls are selected deterministically:

1. first choose the candidate whose centroid is farthest from the lesion
   centroid;
2. repeatedly choose the candidate maximizing its minimum centroid distance
   from the already selected controls;
3. break ties by top row and then left column.

Thus every matched control has exactly the same shape and token count as its
corresponding lesion-boundary variant, while the four controls cover dispersed
background positions.

### Equal-count controls for the original mask

- `near`: the `|L|` non-lesion tokens with the smallest Chebyshev distance to
  any lesion token, with row/column tie-breaking;
- `far`: the `|L|` non-lesion tokens with the largest Chebyshev distance from
  the lesion, with row/column tie-breaking;
- `random0` to `random3`: four samples without replacement from non-lesion
  tokens, seeded by SHA-256 of cohort, model family, case key, replicate, and
  the frozen random seed 20260929.

Cases lacking at least `|L|` non-lesion tokens are ineligible, although the 40%
occupancy rule should already prevent this.

## Per-case effects

For an intervention region `R`, the effect is

`D(R) = |p_original - p_intervened(R)|`,

where `p` is the malignant-class probability and selected hidden visual tokens
are replaced by the mean of unselected tokens.

Primary per-case quantities are:

- multi-background gap: `D(L) - median_j D(B_j)`;
- pairwise superiority: mean over four indicators `D(L) > D(B_j)`;
- boundary-specific gaps using the matched controls generated for each
  eroded/original/dilated mask;
- original-mask contrasts `D(L)-D(near)`, `D(near)-D(far)`, and
  `D(L)-mean_r D(random_r)`.

Ties in pairwise superiority count as 0.5.

## Inference and statistics

- Predictions are produced separately for seeds 42, 43, and 44; the primary
  result is the arithmetic ensemble of malignant probabilities.
- Uncertainty uses a 2,000-resample patient-cluster nonparametric bootstrap
  with seed 20260929. BrEaST has one image per case; BUS-UCLM retains all images
  for a sampled patient together.
- Report means and percentile 95% confidence intervals. No image-level
  independence assumption is used for BUS-UCLM.
- The four model-family/cohort combinations are DINO/BrEaST,
  Qwen/BrEaST, DINO/BUS-UCLM, and Qwen/BUS-UCLM.
- Seed-level signs are reported as a reproducibility check; no seed is discarded.

## Prespecified decisions

The gate has one overall verdict and one secondary spatial-gradient verdict.

### Overall GO

All of the following must hold:

1. **Multiple-background robustness:** in all four model/cohort combinations,
   the ensemble multi-background gap has a cluster-bootstrap 95% CI wholly
   above zero and all three seed-specific mean gaps are positive.
2. **Boundary robustness:** for original, dilate1, and dilate2, every
   model/cohort ensemble has a multi-background-gap CI wholly above zero.
   `erode1` is reported but is not required because small lesions may vanish.
3. **Control adequacy:** each required combination retains at least 150 images
   and at least 25 patients, with at least 40 cases from each class. For the
   common-boundary sensitivity subset the descriptive minimum is 100 images;
   failure of that descriptive minimum does not retroactively invalidate
   variant-specific analyses.

Otherwise the overall verdict is **NO-GO** for claiming robustness to control
placement and mask boundaries. A NO-GO does not erase the completed single-
control finding; it limits its paper claim.

### Secondary spatial-gradient verdict

- **SUPPORTED:** all four combinations have CIs above zero for both
  `D(L)-D(near)` and `D(near)-D(far)`, and have a CI above zero for
  `D(L)-mean D(random)`.
- **PARTIAL:** all four combinations support lesion over random and lesion over
  far, but the strict lesion-near-far ordering is not universal.
- **NOT SUPPORTED:** lesion-over-random or lesion-over-far fails in any
  combination.

This secondary verdict cannot change an overall GO to NO-GO. It controls only
whether the manuscript may claim a graded spatial mechanism.

## Integrity and stopping rules

- Geometry manifests are versioned and frozen before model inference.
- Any geometry implementation error creates a new manifest version and an
  erratum; the faulty version is not edited in place.
- Any mismatch between the custom and library forward pass above `1e-4` stops
  the affected run.
- Results, including negative or partial spatial gradients, are recorded in a
  decision document and the README ledger.

