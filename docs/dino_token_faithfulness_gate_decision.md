# DINOv2 token-faithfulness Gate decision

**Decision:** GO. A frozen diagnostic visual foundation model depends
substantially more on lesion-overlapping patch tokens than on an equal-shaped,
equal-count background-token control on an external cohort.

## Integrity checks

The protocol in `docs/dino_token_faithfulness_gate_protocol.md` was frozen
before any BrEaST inference with the BUS-CoT-trained DINOv2 models.

- BrEaST target images: 252.
- BUS-CoT development reference images: 4,030.
- Exact or perceptual-near duplicate candidates: 0.
- Nearest 64-bit pHash distance: 12 (review threshold <= 4).
- Token-intervention eligible cases: 239 (150 benign, 89 malignant).
- BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
  held-device cohort remained unopened.

The custom internal forward path exactly reproduced Hugging Face's unchanged
forward pass: maximum absolute logit difference was 0.0 for all three model
seeds before any token was replaced.

## External diagnostic signal

The unchanged three-seed DINOv2-Base ensemble achieved AUROC 0.737 on all 252
BrEaST cases, passing the frozen 0.70 prerequisite. Individual-seed AUROCs were
0.766, 0.726, and 0.676. The final seed was weak externally, but the gate was
prospectively defined on the frozen ensemble; all seed-level intervention
directions were nevertheless required to agree.

## Primary mean-token intervention

On the 239 eligible cases:

| Condition | Mean absolute probability change | Label-flip rate | AUROC |
|---|---:|---:|---:|
| Original | — | — | 0.730 |
| Replace lesion tokens | 0.176 | 0.285 | 0.542 |
| Replace matched background tokens | 0.080 | 0.105 | 0.723 |

The lesion-specificity gap was **0.0960** (95% label-stratified bootstrap CI
0.0781–0.1152), well above the frozen 0.02 threshold. Seed-level gaps were
0.0600, 0.1269, and 0.1079. The differential AUROC loss was **0.1810**:
lesion-token replacement destroyed much more discrimination than the matched
background-token intervention.

The signed probability change after lesion-token replacement was -0.115,
compared with -0.055 for the background control. Thus the effect was not merely
greater volatility; removing lesion tokens generally removed malignant
evidence.

## Zero-token sensitivity analysis

Zeroing tokens was more globally disruptive: lesion and control changes were
0.213 and 0.201. Nevertheless, their paired specificity gap remained positive
at 0.0120 (95% CI 0.0057–0.0183), with positive gaps for all seeds (0.0120,
0.0246, 0.0169). This passed the frozen direction-and-interval sensitivity
rule, while confirming that background-mean replacement is the cleaner primary
intervention.

## Verdict and claim boundary

All five frozen conditions passed. The defensible conclusion is:

> In a BUS-CoT-adapted DINOv2-Base ensemble with external BrEaST diagnostic
> signal, internal ablation of lesion-overlapping patch tokens disrupts
> predictions and discrimination substantially more than a matched
> background-token ablation.

Unlike the stopped pixel-edit branch, no synthetic ultrasound image or repair
artifact is involved. This is a token-level model reliance result, not proof of
clinical causality: token replacement can still create an out-of-distribution
hidden state, lesion masks are required for evaluation, and only one visual
foundation-model family and one external cohort have been tested.

The GO authorizes a separately frozen Qwen2.5-VL token audit. The Qwen gate
should keep the task structured (malignancy plus fixed BI-RADS findings), use
the same lesion/matched-background token comparison, and require output
parseability before measuring evidence dependence. Free-form report generation
is not authorized by this result.

## Reproduction

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m scripts.build_dino_token_gate_manifest
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_faithfulness_gate
```

Machine-readable results are in `outputs/dino_token_gate/results.json`, and the
versioned manifests and overlap audit are in `manifests/dino_token_gate_v1`.
