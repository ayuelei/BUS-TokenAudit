# Token-evidence selective-diagnosis gate protocol

**Frozen:** 2026-09-29, before any case-level association between token
interventions and diagnostic correctness was inspected.

## Question

Can lesion-specific token dependence identify unreliable breast-ultrasound
diagnoses and improve a fixed-coverage abstention policy beyond ordinary model
confidence?

This is a clinical-utility analysis of already completed DINOv2 and
Qwen2.5-VL token interventions. It does not train or select another model and
does not open another cohort.

## Fixed data and models

- Cohort: the intersection of geometry-eligible BrEaST-Lesions cases in the
  completed three-seed DINOv2 and Qwen2.5-VL token gates.
- Diagnostic probability: the unweighted mean of the frozen three-seed DINOv2
  ensemble probability and the frozen three-seed Qwen2.5-VL ensemble
  probability on the original image.
- Classification threshold: 0.5, fixed without calibration on BrEaST.
- BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
  held-device cohort remain unopened.

Only the already completed mean-token-replacement intervention is used in the
primary analysis. Zero replacement is not an alternative analysis because it
would create an avoidable researcher degree of freedom.

## Prespecified scores

For model family `m` and case `i`, define lesion-specific token dependence as

`E_mi = |p_lesion_mean - p_original| - |p_control_mean - p_original|`.

Higher values indicate that removing lesion tokens perturbs the diagnosis more
than removing the same number and shape of distant background tokens.

Because the two model families have different score scales, convert each
`E_m` to a deterministic average-tie percentile rank over the common cohort.
The cross-model evidence score is the unweighted mean of the DINOv2 and Qwen
percentile ranks.

Ordinary diagnostic confidence is `|p_ensemble - 0.5|`, also converted to a
percentile rank. The fixed combined reliability score is the unweighted mean
of the evidence percentile rank and confidence percentile rank. No weight is
fit or tuned.

## Primary analyses

1. **Correctness discrimination.** Measure AUROC for cross-model evidence
   score discriminating correct from incorrect ensemble diagnoses.
2. **Evidence-only abstention.** Retain the 80% of cases with the highest
   cross-model evidence score and compare balanced accuracy, sensitivity,
   specificity, error rate, AUROC, and Brier score with the complete common
   cohort.
3. **Incremental abstention value.** At the same 80% coverage, compare the
   fixed combined reliability rule against confidence-only retention.

Ties at the coverage boundary are resolved deterministically by canonical case
key. Coverage is computed as `ceil(0.80 * n) / n`.

## Secondary analyses

- DINOv2 evidence score versus DINOv2 diagnostic correctness;
- Qwen evidence score versus Qwen diagnostic correctness;
- overlap of rejected cases for evidence-only and confidence-only policies;
- error enrichment in the rejected 20%; and
- risk-coverage curves at fixed coverages 100%, 90%, 80%, 70%, and 60%.

Secondary results cannot rescue a failed primary gate.

## Uncertainty

Use 2,000 label-stratified nonparametric bootstrap resamples with seed
20260929. Within each resample, recompute percentile ranks and the fixed
coverage selections. Report percentile 95% confidence intervals for:

- correctness-discrimination AUROC;
- balanced-accuracy change from no abstention;
- sensitivity change from no abstention;
- combined-rule minus confidence-only balanced accuracy; and
- rejected-minus-retained error-rate enrichment.

No normality assumption or parametric significance test is used. Invalid
resamples lacking both correctness states for a requested AUROC are omitted
and their count is reported.

## Frozen decision rule

The gate is **GO** only if every condition holds:

1. the common cohort contains at least 200 cases and at least 50 cases from
   each pathology class;
2. cross-model evidence discriminates correct from incorrect ensemble
   diagnoses with AUROC >= 0.60 and a 95% bootstrap lower bound above 0.50;
3. evidence-only 80%-coverage retention improves balanced accuracy by at least
   0.02 with a 95% bootstrap lower bound above zero, while malignant
   sensitivity decreases by no more than 0.03;
4. the fixed combined rule exceeds confidence-only balanced accuracy by at
   least 0.01 at 80% coverage, with a 95% bootstrap lower bound above zero;
5. DINOv2- and Qwen-specific evidence correctness AUROCs are both above 0.50.

Failure is **NO-GO** for using hidden-token lesion dependence as a clinical
abstention signal. A GO would justify a separately frozen untouched-cohort
validation; it would still not establish biological causality or deployment
safety.

## Required artifacts

- immutable common-case manifest with source-result hashes;
- tested reusable selective-prediction and stratified-bootstrap functions;
- machine-readable per-case scores, aggregate metrics, and bootstrap results;
- gate decision document and README ledger update.
