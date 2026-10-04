# Cross-cohort token-faithfulness replication protocol

**Frozen:** 2026-09-29, before any frozen DINOv2 or Qwen checkpoint was run on
BUS-UCLM.

## Question

Does lesion-specific visual-token dependence replicate across cohorts and
model families when evaluated on contamination-audited BUS-UCLM with
patient-cluster uncertainty?

The target claim is deliberately narrow: the frozen diagnostic functions rely
more on lesion-overlapping visual tokens than on an equal-shaped, equal-count
distant background control. This gate does not test report faithfulness,
calibration, abstention, or biological causality.

## Frozen cohort

- Manifest: `manifests/token_external_candidate_v1/bus_uclm.csv`, SHA-256
  `19724aa3cd184662e9fcb2e481015ecaf7ec1cea069247966616f8b8cb0aa995`.
- 264 lesion images, 174 benign and 90 malignant, from 36 patient codes.
- The completed source audit found zero exact and zero pHash-near duplicates
  against 4,030 BUS-CoT development images; minimum pHash distance was 12.
- All frames from a patient remain one uncertainty cluster, including the five
  patient codes with both benign and malignant images.

No case is selected using model output. DINOv2 and Qwen eligibility is defined
only by their already frozen token geometry: >=1 and <=64 lesion tokens and a
translatable equal-shape control with <=1% lesion overlap. Each model-family
subset must contain at least 150 images, 25 patients, 40 malignant images, and
50 benign images before inference is allowed.

## Frozen models and interventions

### DINOv2

- `facebook/dinov2-base` diagnostic checkpoints from seeds 42, 43, and 44;
- unchanged 224x224 preprocessing and 16x16 patch grid;
- intervention immediately before the transformer encoder; and
- original, lesion mean replacement, matched-control mean replacement, lesion
  zero replacement, and matched-control zero replacement.

### Qwen2.5-VL

- `Qwen/Qwen2.5-VL-3B-Instruct` plus the frozen rank-8 language and
  visual-merger LoRA adapters from seeds 42, 43, and 44;
- unchanged processor limits, prompt, and class-token scoring;
- intervention on post-merger visual embeddings; and
- the same five conditions as DINOv2.

No weight, prompt, threshold, replacement rule, or ensemble weight is tuned on
BUS-UCLM. Within each family, probabilities are averaged equally across the
three seeds.

## Outcomes and uncertainty

For all 264 original images report AUROC, balanced accuracy, Brier score, and
malignant prediction rate. On each geometry-eligible subset report:

- mean absolute probability change and label-flip rate;
- mean lesion-specificity gap
  `|p_lesion - p_original| - |p_control - p_original|`;
- differential AUROC loss `AUROC_control - AUROC_lesion`;
- every seed's lesion-specificity gap; and
- the corresponding zero-replacement sensitivity result.

Primary 95% intervals use 2,000 patient-cluster bootstrap resamples with seed
20260929. Each resample draws 36 patient codes with replacement and retains all
their frames. Invalid resamples without both pathology classes are omitted and
counted. Image-level bootstrap intervals may be computed only as descriptive
comparators and cannot satisfy a gate condition.

## Frozen decision rule

The replication is **GO** only if all conditions hold:

1. both geometry subsets meet the prespecified size and patient-count minima,
   and all no-intervention custom forwards reproduce the library forwards;
2. original three-seed ensemble AUROC is >=0.70 for DINOv2 and >=0.65 for
   Qwen, with malignant prediction rate between 0.10 and 0.90 for each;
3. for each model family, mean-replacement specificity gap is >=0.02, its
   patient-cluster 95% lower bound is above zero, and all three seed-level gaps
   are positive;
4. mean-replacement differential AUROC loss is >=0.03 for both families; and
5. for both families, zero-replacement specificity gap has a patient-cluster
   95% lower bound above zero and every seed-level gap is positive.

Failure is **NO-GO** for a cross-cohort, cross-architecture token-faithfulness
claim. A GO would support a methods/benchmark paper centered on matched hidden
token intervention. It would not authorize token dependence as per-case
confidence, which has already failed its own gate.

## Integrity

BUSI-WHU, UDIAT, the official BUS-CoT test split, and BUSBRA Toshiba remain
unopened. BUS-UCLM is used once here as a frozen external replication cohort
and must not be used for checkpoint or threshold selection afterward.
