# Token spatial-control robustness gate decision

## Verdict

**GO.** The lesion-token dependence finding is robust to four dispersed
equal-shape background positions and to one-token mask dilation in both model
families and both cohorts. The secondary spatial-gradient verdict is
**SUPPORTED**: lesion effects exceeded perilesional effects, which in turn
exceeded far-background effects, with patient-cluster 95% confidence intervals
above zero in all four model/cohort combinations.

This strengthens a spatial-specificity/mechanism claim. It does not overturn
the completed reliability NO-GO: lesion reliance still must not be interpreted
as proof that a diagnosis or explanation is correct.

## Prespecification and corrections

The protocol was frozen in `docs/token_spatial_controls_protocol.md` before
model inference. A geometry-only v1 audit showed that two-token dilation could
not retain 150 cases while also fitting four exact-shape translated controls.
Before any prediction, the documented amendment made original masks and
one-token dilation confirmatory and retained erosion/two-token dilation as
descriptive analyses.

Two implementation corrections were retained rather than hidden:

1. `docs/token_spatial_controls_manifest_erratum.md`: v3 recomputed Qwen grids
   using the exact prompted processor path after v2 inherited image-processor-
   only grids. Affected partial v2 runs were excluded.
2. `docs/token_spatial_controls_inference_erratum.md`: final v4 Qwen inference
   placed all conditions for a case in one forward call, preventing bfloat16
   batch-composition differences from entering contrasts. Complete v3 outputs
   were retained but excluded from this decision.

The final evidence is `outputs/token_spatial_controls_v4/results.json`, based
on `manifests/token_spatial_controls_v3`.

## Confirmatory populations

| Model / cohort | Original mask | Dilate 1 | Original AUROC |
|---|---:|---:|---:|
| DINOv2 / BrEaST | 236 images, 236 patients | 185 / 185 | 0.726 |
| Qwen2.5-VL / BrEaST | 235 images, 235 patients | 184 / 184 | 0.730 |
| DINOv2 / BUS-UCLM | 234 images, 35 patients | 209 / 35 | 0.746 |
| Qwen2.5-VL / BUS-UCLM | 233 images, 34 patients | 209 / 33 | 0.728 |

All required subsets exceeded 150 images, 25 patients, and 40 cases per class.
BUS-UCLM uncertainty sampled patients as clusters, preserving all images and
mixed-label patient codes together.

## Multiple-background result

The primary effect is the absolute probability change from lesion-token mean
replacement minus the median change from four dispersed exact-shape
background replacements.

| Model / cohort | Lesion effect | Median background effect | Gap (95% patient-cluster CI) | Lesion-over-control superiority |
|---|---:|---:|---:|---:|
| DINOv2 / BrEaST | 0.1744 | 0.0875 | 0.0870 (0.0682–0.1058) | 0.680 (0.631–0.728) |
| Qwen2.5-VL / BrEaST | 0.0526 | 0.0130 | 0.0396 (0.0328–0.0464) | 0.798 (0.756–0.839) |
| DINOv2 / BUS-UCLM | 0.1390 | 0.0702 | 0.0688 (0.0457–0.0925) | 0.662 (0.597–0.725) |
| Qwen2.5-VL / BUS-UCLM | 0.0438 | 0.0108 | 0.0331 (0.0242–0.0456) | 0.747 (0.704–0.791) |

All 12 seed-specific gaps were positive:

- DINOv2/BrEaST: 0.0543, 0.1147, 0.0974;
- Qwen/BrEaST: 0.0220, 0.0491, 0.0466;
- DINOv2/BUS-UCLM: 0.0458, 0.0694, 0.0858;
- Qwen/BUS-UCLM: 0.0190, 0.0394, 0.0373.

The finding therefore does not depend on one favorable background position or
one training seed.

## Mask-boundary sensitivity

One-token dilation remained confirmatorily positive in all four combinations:

| Model / cohort | Dilate-1 gap (95% CI) |
|---|---:|
| DINOv2 / BrEaST | 0.0690 (0.0501–0.0872) |
| Qwen2.5-VL / BrEaST | 0.0443 (0.0352–0.0539) |
| DINOv2 / BUS-UCLM | 0.0713 (0.0494–0.0961) |
| Qwen2.5-VL / BUS-UCLM | 0.0619 (0.0477–0.0788) |

The descriptive two-token dilation gaps were also positive in every
combination (0.0334–0.0496), although those subsets failed the confirmatory
sample-size threshold. Erosion was positive for both BrEaST models and
Qwen/BUS-UCLM; DINO/BUS-UCLM was inconclusive at 0.0053 (95% CI
-0.0034–0.0155). This is scientifically plausible because erosion removes much
of small lesions, but it prevents a blanket claim that every boundary variant
is significant.

Direct monotonic boundary-size comparisons are not claimed because the common
erosion-through-dilation2 subset contained only 19–39 cases.

## Spatial gradient

Mean effects followed the prespecified ordering in every combination:

| Model / cohort | Lesion | Near lesion | Far background | Random background |
|---|---:|---:|---:|---:|
| DINOv2 / BrEaST | 0.1744 | 0.1236 | 0.0885 | 0.0883 |
| Qwen2.5-VL / BrEaST | 0.0526 | 0.0177 | 0.0118 | 0.0140 |
| DINOv2 / BUS-UCLM | 0.1390 | 0.0966 | 0.0725 | 0.0719 |
| Qwen2.5-VL / BUS-UCLM | 0.0438 | 0.0185 | 0.0128 | 0.0125 |

The lesion-minus-near intervals were 0.0326–0.0684,
0.0282–0.0419, 0.0201–0.0650, and 0.0167–0.0373. The near-minus-far intervals
were also above zero in all four combinations, including the weakest
Qwen/BUS-UCLM contrast (mean 0.0056, 95% CI 0.0027–0.0084). Lesion-minus-random
intervals were positive throughout. The strict secondary verdict is therefore
SUPPORTED rather than merely PARTIAL.

## Interpretation

The strengthened result is:

> Both a discriminative vision foundation model and an adapted vision-language
> model show graded, lesion-centered hidden-token dependence across training
> seeds and two independent breast-ultrasound cohorts. This dependence is not
> explained by a single arbitrary background location or the exact annotated
> lesion boundary.

The result does **not** establish:

- causal clinical reasoning;
- correct BI-RADS interpretation;
- case-level error detection or calibrated uncertainty;
- robustness on any locked cohort; or
- superiority of Qwen over DINOv2 as a diagnostic model.

The earlier token-reliability NO-GO remains the clinical boundary: a model may
look at the right region and still interpret it incorrectly.

## Reproduction

```bash
.venv/bin/python -m scripts.build_token_spatial_controls_manifests
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_spatial_controls --cohort breast
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_spatial_controls --cohort bus_uclm
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort breast --seed 42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort breast --seed 43
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort breast --seed 44
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort bus_uclm --seed 42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort bus_uclm --seed 43
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_spatial_controls --cohort bus_uclm --seed 44
.venv/bin/python -m scripts.summarize_token_spatial_controls
```

Locked BUS-CoT test, BUSI-WHU, UDIAT, and the BUSBRA Toshiba holdout remained
unopened.

