# DINOv2 token-faithfulness Gate protocol

**Frozen:** 2026-09-29, before BrEaST inference with any BUS-CoT-trained
DINOv2 checkpoint.

## Question

On original breast-ultrasound images, does a diagnostic visual foundation
model depend more on lesion-overlapping patch tokens than on an equal-shaped,
equal-count set of distant background tokens?

This gate replaces synthetic pixel counterfactuals with an internal model
intervention. It audits a large visual model directly and never generates an
edited ultrasound image.

## Data and contamination controls

- Target: all 252 already opened BrEaST-Lesions cases with pathology labels
  and tumor masks.
- Reference: the BUS-CoT development train and validation manifests used to
  train/select the frozen DINOv2 models.
- Before inference, recompute SHA-256 and 64-bit perceptual hashes between all
  BrEaST images and all BUS-CoT development images. Any exact match or pHash
  Hamming distance <= 4 stops the gate for review.
- BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
  held-device cohort remain unopened.

## Frozen models

Use the existing `facebook/dinov2-base` diagnostic checkpoints trained on the
full BUS-CoT development training split with the final two transformer blocks
adapted. Seeds are fixed at 42, 43, and 44. No weights, thresholds, or
calibration parameters are fit on BrEaST.

## Token mapping and eligible subset

Images are resized to 224 x 224 exactly as during DINOv2 training. DINOv2-Base
produces a 16 x 16 grid of 14 x 14-pixel patch tokens.

1. Resize the ground-truth lesion mask to 224 x 224 with area interpolation.
2. Compute lesion coverage inside each 14 x 14 patch.
3. Mark a patch as a lesion token when coverage is at least 25%.
4. Require 1–64 lesion tokens and require that the binary token shape can be
   translated to a corner with no more than 1% overlap, using the same matched
   control rule as the pixel audit.

This geometry-only rule yields 239 eligible cases (150 benign, 89 malignant)
and is frozen before model output. All 252 cases are used for the unmodified
external diagnostic metric; the 239 eligible cases are used for token
interventions.

## Internal interventions

Intervene on the patch-embedding sequence immediately before the transformer
encoder. The CLS token is never changed.

- **Original:** untouched embedding sequence.
- **Lesion mean replacement:** replace every lesion patch embedding with the
  per-image mean of all unselected patch embeddings.
- **Matched-control mean replacement:** apply the identical operation to the
  translated equal-shape background-token mask.
- **Lesion zero replacement:** set lesion patch embeddings to zero.
- **Matched-control zero replacement:** set matched background tokens to zero.

The mean-replacement comparison is primary. Zero replacement is a prespecified
sensitivity analysis. Both lesion and control operations alter the same number
and shape of tokens, so generic intervention magnitude is matched.

The classifier is reconstructed exactly as in Hugging Face DINOv2: layer-normalized
CLS and mean patch representations are concatenated and passed through the
unchanged trained classifier.

## Metrics and uncertainty

For each seed and the three-seed probability ensemble report AUROC, balanced
accuracy, Brier score, mean absolute probability change, signed change, and
label-flip rate.

Primary evidence metrics:

- mean-replacement lesion-specificity gap:
  `mean(|p_lesion - p_original| - |p_control - p_original|)`;
- differential AUROC loss:
  `(AUROC_original - AUROC_lesion) - (AUROC_original - AUROC_control)`,
  equivalently `AUROC_control - AUROC_lesion`;
- the corresponding zero-replacement lesion-specificity gap.

Use label-stratified 2,000-resample bootstrap intervals with seed 20260929 for
the two specificity gaps.

## Frozen decision rule

The gate is **GO** only if all conditions hold:

1. overlap audit passes and the token-eligible subset contains at least 200
   cases with at least 50 cases from each class;
2. original-image three-seed ensemble AUROC on all 252 BrEaST cases is >= 0.70;
3. the primary mean-replacement specificity gap is >= 0.02, its 95% bootstrap
   lower bound is above zero, and the seed-level gap is positive for all three
   seeds;
4. the mean-replacement differential AUROC loss is >= 0.03; and
5. the zero-replacement specificity gap has a 95% bootstrap lower bound above
   zero and is positive in all three seeds.

Failure is **NO-GO** for a lesion-token faithfulness claim with this model.
Passing would authorize a separately frozen Qwen-VL token audit; it would not
prove clinical causality, because hidden-state replacement is itself an
out-of-distribution intervention.

## Required artifacts

- versioned token-eligible manifest and BUS-CoT overlap audit;
- unit tests for token mapping, exact token-count matching, and intervention;
- seed-level and ensemble predictions for every condition;
- machine-readable results, decision document, and README ledger update.
