# Same-image token-replacement distribution diagnostic decision

## Verdict

**GO.** Lesion-specific hidden-token dependence replicated when artificial
mean/zero values were replaced by actual background-token values copied from
the same image. All four model/cohort ensemble gaps had patient-cluster 95%
confidence intervals above zero, and all 12 seed-specific gaps were positive.

The result supports the narrow claim that BUS-TokenAudit does not depend on
mean- or zero-valued replacement. It does **not** prove that the intervened
sequence is fully in-distribution: a real background token moved into a lesion
position is still a spatially unnatural sequence.

## Design

For each lesion and each of its four dispersed matched-background controls, a
same-size donor set was sampled from tokens outside both regions. Exactly the
same ordered donor vectors were then copied into either the lesion positions
or the matched-background positions. Consequently each paired comparison
controlled donor identity, donor count, image, and model; only replacement
location differed.

The diagnostic used all original-mask cases from
`manifests/token_spatial_controls_v3`:

| Model / cohort | Images | Patients | Benign / malignant |
|---|---:|---:|---:|
| DINOv2 / BrEaST | 236 | 236 | 149 / 87 |
| Qwen2.5-VL / BrEaST | 235 | 235 | 148 / 87 |
| DINOv2 / BUS-UCLM | 234 | 35 | 150 / 84 |
| Qwen2.5-VL / BUS-UCLM | 233 | 34 | 150 / 83 |

No donor-geometry case was excluded. Qwen scored the original and all eight
donor conditions in one forward call. All custom/library forward-equivalence
checks were at most `1e-4`.

## Same-image donor result

The primary endpoint is the per-case median of four paired differences between
the absolute lesion-replacement effect and the absolute background-replacement
effect.

| Model / cohort | Lesion effect | Background effect | Paired gap (95% cluster CI) | Lesion superiority |
|---|---:|---:|---:|---:|
| DINOv2 / BrEaST | 0.1372 | 0.0412 | 0.0955 (0.0792–0.1118) | 0.783 |
| Qwen2.5-VL / BrEaST | 0.0513 | 0.0120 | 0.0395 (0.0328–0.0463) | 0.780 |
| DINOv2 / BUS-UCLM | 0.1357 | 0.0473 | 0.0874 (0.0652–0.1104) | 0.737 |
| Qwen2.5-VL / BUS-UCLM | 0.0446 | 0.0119 | 0.0324 (0.0230–0.0456) | 0.747 |

Seed-specific paired gaps were:

- DINOv2/BrEaST: 0.0693, 0.1239, 0.1020;
- Qwen/BrEaST: 0.0204, 0.0460, 0.0462;
- DINOv2/BUS-UCLM: 0.0685, 0.0955, 0.0998;
- Qwen/BUS-UCLM: 0.0155, 0.0384, 0.0376.

Thus the earlier architecture, cohort, and seed replication survives a
replacement operator whose values lie exactly on the same image's empirical
token support.

## Norm and cosine diagnostics

The following values are mean per-token changes for lesion positions:

| Model / cohort | Relative norm change: mean / donor | Cosine distance: mean / donor |
|---|---:|---:|
| DINOv2 / BrEaST | 0.258 / 0.235 | 0.265 / 0.448 |
| Qwen2.5-VL / BrEaST | 0.486 / 0.527 | 0.351 / 0.568 |
| DINOv2 / BUS-UCLM | 0.232 / 0.296 | 0.231 / 0.421 |
| Qwen2.5-VL / BUS-UCLM | 0.514 / 0.566 | 0.397 / 0.628 |

The diagnostic does not show that donor substitution is uniformly a smaller
perturbation. Donor norm change was smaller than mean replacement only for
DINOv2/BrEaST, and donor cosine distances were larger in all four
combinations. This is expected because real background content differs
directionally from lesion content, whereas an image mean can remain close to a
shared feature direction.

Accordingly, the correct interpretation is not “same-image replacement is
fully in-distribution.” It is:

> The lesion-over-background result is stable when replacement vectors are
> actual observed tokens rather than artificial means or zeros, despite those
> observed background tokens being directionally different from lesion tokens.

## Claim boundary

The manuscript may now state that the finding is robust across three
replacement families:

- unselected-token mean;
- zero-vector sensitivity analysis; and
- pair-matched same-image background-token donors.

It must still acknowledge that all hidden-state interventions can generate
sequences not observed during training, because token identity and spatial
position are recombined. This gate reduces, but does not eliminate, the
intervention-distribution limitation.

The separate reliability NO-GO also remains unchanged: stable lesion reliance
does not imply correct diagnosis, calibrated confidence, or trustworthy
case-level explanation.

## Reproduction

```bash
.venv/bin/python -m scripts.build_token_distribution_manifests
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_distribution --cohort breast
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_distribution --cohort bus_uclm
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort breast --seed 42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort breast --seed 43
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort breast --seed 44
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort bus_uclm --seed 42
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort bus_uclm --seed 43
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_distribution --cohort bus_uclm --seed 44
.venv/bin/python -m scripts.summarize_token_distribution_diagnostic
```

Final evidence is in `outputs/token_distribution_diagnostic/results.json`.
Locked BUS-CoT test, BUSI-WHU, UDIAT, and the BUSBRA Toshiba holdout remained
unopened.

