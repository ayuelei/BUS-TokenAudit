# Same-image token-replacement distribution diagnostic: frozen protocol

**Frozen:** 2026-09-29, before generating predictions for this diagnostic.

## Purpose

The completed BUS-TokenAudit experiments replace selected hidden visual tokens
with the mean of unselected tokens, with zero replacement as a sensitivity
analysis. Both values may create hidden sequences outside the model's training
distribution. This small diagnostic asks whether lesion preference survives
when every replacement value is copied from a real background token in the
same image.

This is not a new task or training branch. Models, cohorts, masks, prompts,
seeds, and class scores are frozen. The diagnostic cannot prove that the
resulting full token sequence is in-distribution; moving an observed token to
a different spatial position may still be unnatural. It specifically tests
whether the result requires artificial mean/zero token values.

## Frozen inputs

- DINOv2-base classifiers, seeds 42, 43, and 44.
- Qwen2.5-VL-3B LoRA classifiers, seeds 42, 43, and 44.
- BrEaST and contamination-audited BUS-UCLM.
- Exact prompted Qwen grids and original-mask eligible cases from
  `manifests/token_spatial_controls_v3`.
- The four dispersed equal-shape background masks frozen by
  `docs/token_spatial_controls_protocol.md`.

The official BUS-CoT test set, BUSI-WHU, UDIAT, and the BUSBRA Toshiba holdout
remain unopened.

## Pair-matched same-image donors

For lesion mask `L` and each matched background mask `B_j`, enumerate tokens
outside `L union B_j`. Deterministically sample `|L|` donor positions without
replacement using SHA-256 of cohort, model family, case key, control index, and
seed 20260929.

The same ordered donor-token values are used twice:

1. replace the ordered lesion positions in `L`;
2. replace the ordered matched-background positions in `B_j`.

Thus each of four within-case comparisons has identical donor values and token
count; only the replaced location differs. Donor tokens are copied from the
same image's actual hidden-token tensor. They are not averaged, zeroed,
synthesized, or drawn from another patient.

## Embedding diagnostics

For the lesion region, calculate before the diagnostic model forward pass:

- mean relative token-norm change under mean replacement;
- mean relative token-norm change under same-image donor replacement, averaged
  over the four donor sets;
- mean cosine distance between original lesion tokens and mean replacements;
- mean cosine distance between original lesion tokens and donor replacements.

Donor replacements have 100% empirical value support by construction: every
replacement vector is exactly an observed token vector from the same image.
Norm and cosine summaries are descriptive and receive 2,000-resample
patient-cluster 95% confidence intervals. A copied background token need not be
cosine-close to a lesion token, so cosine distance is not a pass criterion.

## Primary effect

For each donor/control pair `j`:

`G_j = |p(L <- donor_j) - p_original| - |p(B_j <- donor_j) - p_original|`.

The per-case endpoint is `median_j G_j`. Predictions are produced separately
for seeds 42, 43, and 44; the primary analysis uses the arithmetic ensemble of
malignant probabilities. Uncertainty uses a 2,000-resample patient-cluster
bootstrap with seed 20260929. All images of a sampled BUS-UCLM patient remain
together.

Qwen evaluates the original and all eight donor conditions in one forward call
so bfloat16 batch composition is identical across comparisons. A single-case
custom/library forward-equivalence check must be at most `1e-4`.

## Decision

The diagnostic is **GO** if:

1. the ensemble median paired gap has a patient-cluster 95% CI wholly above
   zero in all four model-family/cohort combinations;
2. all 12 seed-specific mean paired gaps are positive; and
3. the exact-source manifests retain at least 150 images, 25 patients, and 40
   cases per class for each combination.

Otherwise it is **NO-GO**, and the manuscript must state that the lesion
preference is not robust to empirical-support-preserving replacement. The norm
and cosine diagnostics are reported regardless of verdict.

## Integrity rules

- No model selection, training, threshold tuning, or locked-cohort inference.
- Donor masks are deterministic and tested before model inference.
- Partial or failed runs are retained but not summarized as completed results.
- The decision document and README ledger are updated after the gate.

