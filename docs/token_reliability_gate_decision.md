# Token-evidence selective-diagnosis gate decision

**Decision:** NO-GO. Lesion-specific hidden-token dependence is a model
faithfulness measurement, but it is not a usable per-case reliability or
abstention signal on the already opened BrEaST cohort.

## Frozen cohort and diagnostic baseline

The common-case manifest was constructed without examining correctness and
contains 237 cases (149 benign, 88 malignant) that were eligible in both the
completed DINOv2 and Qwen token gates. Source artifacts and the common manifest
were SHA-256 locked before analysis.

The unweighted DINOv2/Qwen diagnostic-probability ensemble achieved:

- AUROC 0.7611;
- balanced accuracy 0.6528;
- sensitivity 0.7955 and specificity 0.5101;
- error rate 0.3840; and
- Brier score 0.2259.

This ensemble and its fixed 0.5 decision threshold were not calibrated or
selected on BrEaST.

## Correctness discrimination

The prespecified evidence score was the percentile-normalized average of each
model family's mean-token lesion-specificity value:

`|p_lesion - p_original| - |p_control - p_original|`.

It discriminated correct from incorrect ensemble diagnoses at AUROC **0.5313**
(95% stratified-bootstrap CI **0.4617–0.6041**), below the required 0.60 and
with the interval crossing chance. Model-specific correctness AUROCs were
0.5617 for DINOv2 and 0.5909 for Qwen. Their shared direction therefore passed
only the weak secondary replication condition.

## Fixed 80% coverage analysis

At realized coverage 190/237 = 80.2%:

| Retention rule | Balanced accuracy | Sensitivity | Specificity | Error rate | AUROC | Brier |
|---|---:|---:|---:|---:|---:|---:|
| No abstention | 0.6528 | 0.7955 | 0.5101 | 0.3840 | 0.7611 | 0.2259 |
| Evidence only | 0.6393 | 0.8101 | 0.4685 | 0.3895 | 0.7589 | 0.2245 |
| Confidence only | 0.6600 | 0.8293 | 0.4907 | 0.3632 | 0.7614 | 0.2208 |
| Evidence + confidence | 0.6501 | 0.8228 | 0.4775 | 0.3789 | 0.7714 | 0.2212 |

Evidence-only abstention changed balanced accuracy by **-0.0135** rather than
the required +0.02 (bootstrap mean -0.0196, 95% CI -0.0482–0.0118). Its
rejected cases had a lower error rate than its retained cases (0.3617 versus
0.3895), the opposite of useful triage; rejected-minus-retained error
enrichment was -0.0278 (bootstrap 95% CI -0.2131–0.1045).

Adding evidence rank to confidence rank also failed to add value: balanced
accuracy was 0.0099 lower than confidence-only retention (bootstrap 95% CI
-0.0528–0.0237). The two policies rejected substantially different cases
(15/47 overlap; Jaccard 0.190), but the evidence-specific cases were not
enriched for diagnostic errors.

## Frozen conditions

| Condition | Result |
|---|---|
| >=200 cases and >=50/class | PASS |
| Evidence correctness AUROC >=0.60, CI lower >0.50 | **FAIL** |
| Evidence retention improves balanced accuracy >=0.02, CI lower >0 | **FAIL** |
| Combined rule exceeds confidence-only by >=0.01, CI lower >0 | **FAIL** |
| Both model-family directions >0.50 | PASS |

The prespecified verdict is therefore **NO-GO**.

## Interpretation and next constraint

This negative result resolves an important ambiguity in the prior GO gates.
Token interventions answer whether the trained decision function depends more
on lesion tokens than on matched background tokens. They do **not** answer
whether the lesion-based decision is correct. A model can faithfully use a
lesion and still misinterpret it.

Accordingly:

- do not use token-dependence magnitude as an uncertainty, confidence, or
  reject-option score;
- do not optimize a learned abstention head on this already opened cohort;
- retain DINOv2 and Qwen token intervention only as a population-level
  faithfulness audit; and
- do not proceed to BI-RADS finding-token faithfulness, because the previously
  completed cross-dataset sign-recognition prerequisite already failed.

A defensible next mainline must target a different clinical signal with a
direct ground truth. The strongest remaining asset is the external dual-reader
BI-RADS disagreement resource: rather than asking a large model to diagnose or
calibrate risk, use it only to produce constrained, evidence-linked explanations
of **why readers disagree**, evaluated against existing structured descriptor
labels. That direction requires its own protocol and a feasibility audit of
descriptor-label overlap before any model call.

## Reproduction and integrity

```bash
.venv/bin/python -m scripts.build_token_reliability_manifest
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m scripts.analyze_token_reliability_gate
```

Machine-readable output is in
`outputs/token_reliability_gate/results.json`. BUSI-WHU, UDIAT, the official
BUS-CoT test split, and the BUSBRA Toshiba held-device cohort remained
unopened.
