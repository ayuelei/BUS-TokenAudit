# BUS-FaithBench intervention-validity Gate 1 protocol

**Frozen:** 2026-09-29, before evaluating either new intervention operator or
extracting DINOv2 features for this gate.

## Question

Does the lesion-versus-matched-control conclusion from Gate 0 survive
operators that do not use Telea inpainting, and is at least one such operator
not readily identifiable from its control-edit artifact alone?

Gate 0 established metric discrimination but its fixed visual audit exposed
radial Telea textures. Gate 1 therefore tests operator robustness. It does not
claim that any edited image is a physiologically valid counterfactual.

## Locked design

- Reuse the duplicate-audited BrEaST manifest and the 89-case primary deletion
  subset from `manifests/bus_faithbench_gate0_v1`.
- Reuse unchanged BUSBRA full-image and mask-attention ResNet-18 checkpoints
  for seeds 42, 43, and 44. No diagnostic model is retrained or selected.
- Keep the Gate 0 Telea result as a known reference; do not use it as the new
  passing operator.
- Evaluate two deterministic alternative paired operators:
  1. **Feathered Gaussian suppression:** replace pixels inside the dilated mask
     with a strong Gaussian-smoothed version and feather the boundary.
  2. **Feathered local-mean occlusion:** replace the dilated mask with the mean
     intensity of its surrounding annulus and feather the boundary.
- Apply each operator both at the lesion and at the identical translated
  matched-control mask. The mask geometry, feathering, and parameters are
  identical within each lesion/control pair.

BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
held-device cohort remain unopened.

## Foundation-model artifact probe

A locally cached, frozen `facebook/dinov2-base` encoder is used only as an
artifact detector. It is not trained for diagnosis. For each alternative
operator:

1. extract the CLS embedding from every original image and its matched-control
   edit;
2. fit an L2 logistic regression to classify original versus control-edited;
3. evaluate by five-fold case-grouped cross-validation, keeping both versions
   of a case in the same fold; and
4. report pooled AUROC and balanced accuracy.

This asks whether a large pretrained visual representation can recognize the
edit when no lesion evidence was removed. It cannot establish perceptual
realism, but it is an automatic falsification test for a gross operator cue.

## Outcomes and uncertainty

For each diagnostic family, seed, and operator, report lesion- and
control-edit probability changes and label-flip rates. Ensemble probabilities
are the mean across seeds. The primary outcome is the ensemble
lesion-specificity gap:

`mean(|p_lesion - p_original| - |p_control - p_original|)`.

Use the same label-stratified 2,000-resample bootstrap and seed 20260929 as
Gate 0. The DINOv2 artifact probe uses fixed five-fold grouped splits and
logistic-regression `C=1`.

## Frozen decision rule

An alternative operator is **eligible** only if all conditions hold:

1. for both full-image and mask-attention ensembles, the lesion-specificity
   gap is >= 0.02 and its 95% bootstrap lower bound is above zero;
2. the matched-control mean absolute probability change is <= 0.05 for both
   diagnostic families;
3. every one of the six family-by-seed gaps (two families, three seeds) is
   positive; and
4. the DINOv2 original-versus-control-edit AUROC is <= 0.65.

Gate 1 is **GO** if at least one of the two alternative operators is eligible.
It is **NO-GO** otherwise. A GO authorizes a separate, prospectively frozen
large-model diagnostic audit. It does not retroactively make Telea inpainting
realistic and does not authorize a causal or clinical claim.

## Required artifacts

- operator implementations and CPU tests;
- seed-level diagnostic predictions;
- frozen DINOv2 embeddings and grouped-fold artifact predictions;
- a machine-readable decision, decision document, and README ledger update.
