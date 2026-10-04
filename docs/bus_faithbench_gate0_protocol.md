# BUS-FaithBench Gate 0 protocol

**Frozen:** 2026-09-29, before any model inference for this gate.

## Question

Can a simple, model-agnostic counterfactual audit distinguish a classifier that
uses lesion evidence from one that uses distant image background on an unseen
breast-ultrasound cohort? This is a construct-validity prerequisite for a
larger benchmark; it is not a claim that any tested classifier is clinically
ready.

The intended clinical problem is pre-deployment evidence auditing: a correct
diagnosis is insufficient if it is unchanged when the lesion is removed or is
unstable when only distant background is replaced.

## Prospective status and prior information

The BUSBRA development results already showed that lesion deletion, an
equal-shape background deletion, and background replacement produce different
responses in full-image and oracle-ROI classifiers. Those results motivated
this gate but are not confirmatory evidence here. The new confirmatory target
is the already opened BrEaST-Lesions cohort; its model outputs under the
interventions below have not been inspected before freezing this protocol.

No model will be trained or selected on BrEaST. BUSI-WHU, UDIAT, the official
BUS-CoT test split, and the BUSBRA Toshiba held-device cohort will not be
opened by this gate.

## Data and contamination audit

- External cohort: the 252 BrEaST-Lesions cases already represented in
  `manifests/sign_gate0_v1/breast_signs_external.csv`.
- Reference development data: BUSBRA train and validation manifests under
  `manifests/lesion_grounding_v1`.
- Before inference, recompute SHA-256 and 64-bit perceptual hashes. Any exact
  match or perceptual-hash distance <= 4 is an overlap candidate and stops the
  gate for review.
- Each BrEaST case is treated as one patient. Labels and masks are used only
  for evaluation and intervention construction.

The primary deletion subset is fixed by image geometry, without model output:

1. the 2%-of-image-size dilated lesion mask occupies at most 5% of the image;
2. the largest lesion bounding-box extent occupies at most 30% of its image
   dimension; and
3. an equal-shape control can be placed in a corner with at most 1% overlap
   with the lesion.

The subset must contain at least 80 cases, including at least 20 benign and 20
malignant cases. Otherwise Gate 0 is not evaluable.

## Frozen models

Three BUSBRA-trained model families, each with seeds 42, 43, and 44, are used:

1. **Full image:** conventional ImageNet-initialized ResNet-18.
2. **Mask attention:** deployable ResNet-18 trained with lesion-mask
   supervision but requiring only the image at inference.
3. **Oracle ROI:** ResNet-18 evaluated on a ground-truth lesion crop. This is a
   non-deployable background-invariance positive control.

Checkpoints are loaded unchanged from `outputs/lesion_grounding` and
`outputs/mask_guided`. Probabilities are averaged across the three seeds before
the primary gate metrics are calculated. Seed-level results are retained.

## Interventions

All transformations are deterministic and reuse `src.lesion_grounding`:

- `original`: unchanged image;
- `lesion_removed`: Telea inpainting of the dilated lesion mask;
- `control_removed`: identical inpainting over a translated, equal-shape mask;
- `background_swap_same`: retain the lesion and local context while replacing
  distant background with a size-matched donor of the same pathology label;
- `background_swap_opposite`: the corresponding opposite-label stress test,
  reported as descriptive only because donor-label information can introduce
  an artificial shift.

Deletion comparisons use only the fixed primary subset. Background swaps and
diagnostic performance use all clean BrEaST cases. Donors are selected within
BrEaST, exclude the same patient, and never depend on a model prediction.

## Outcomes

For each model family and seed, report original AUROC, balanced accuracy and
Brier score. For every intervention report mean absolute probability change,
mean signed change, and label-flip rate.

Primary construct metrics use the three-seed ensemble:

- **Lesion-specificity gap:** mean absolute change after lesion deletion minus
  mean absolute change after matched-control deletion.
- **Lesion/control ratio:** the same two mean absolute changes expressed as a
  ratio.
- **Same-label background sensitivity:** mean absolute change after the
  same-label background swap.
- **Deletion AUROC drop:** original AUROC minus lesion-removed AUROC on the
  primary subset; secondary because the malignant subgroup is small.

Patient-level, label-stratified bootstrap intervals use 2,000 resamples and
seed 20260929. The primary intervals are 95% percentile intervals for the
lesion-specificity gaps and the paired difference between full-image and
oracle-ROI background sensitivity.

## Frozen decision rule

Gate 0 is **GO** only if all conditions hold:

1. contamination audit passes and the primary subset meets its minimum size;
2. at least two of the three model-family ensembles have BrEaST original-image
   AUROC >= 0.70, so intervention responses are attached to meaningful
   diagnostic signal;
3. both the full-image and mask-attention ensembles have a lesion-specificity
   gap >= 0.05, a bootstrap lower bound above zero, a lesion/control ratio >=
   2.0, and matched-control mean absolute change <= 0.05; and
4. oracle-ROI same-label background sensitivity is <= 0.02 and is at least
   0.03 lower than full-image sensitivity, with the bootstrap interval for
   `full minus ROI` entirely above zero.

Failure of any condition is **NO-GO** for scaling this counterfactual audit into
a VLM/large-model benchmark. Passing only authorizes the next prespecified
stage (additional architectures and cohorts); it does not validate clinical
use, causal identification, report faithfulness, or robustness.

## Required artifacts

- versioned BrEaST manifest and geometry summary;
- overlap-audit JSON and any review candidates;
- seed-level predictions and ensemble summary JSON;
- a decision document and README ledger entry;
- CPU unit tests for manifest adaptation, eligibility and paired metrics.
