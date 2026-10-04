# BUS-FaithBench intervention-validity Gate 1 decision

**Decision:** NO-GO for natural-counterfactual or causal-faithfulness claims
with the three implemented image-edit operators.

## What changed from Gate 0

Gate 0 passed its construct-discrimination test but exposed visible Telea
textures. The prospectively frozen Gate 1 therefore retained the same 89
duplicate-audited BrEaST cases and unchanged BUSBRA diagnostic checkpoints,
then replaced Telea with two paired lesion/control operations:

- feathered Gaussian suppression; and
- feathered local-mean occlusion.

Every operation was applied once to the lesion and once to a translated mask
of identical shape. No diagnostic model was retrained. A frozen
`facebook/dinov2-base` visual foundation model supplied embeddings for a
five-fold, case-grouped probe that classified original versus
matched-control-edited images. This was the first large pretrained model used
in the BUS-FaithBench branch; its role was to falsify an unsafe operator, not
to generate a diagnosis.

## Diagnostic intervention results

All numbers below use three-seed diagnostic ensembles. The intervals are
label-stratified 95% bootstrap intervals.

| Operator | Model | Lesion change | Control change | Lesion-specificity gap (95% CI) |
|---|---|---:|---:|---:|
| Gaussian | Full image | 0.0901 | 0.0122 | 0.0779 (0.0511–0.1083) |
| Gaussian | Mask attention | 0.0917 | 0.0081 | 0.0836 (0.0575–0.1096) |
| Local mean | Full image | 0.1032 | 0.0122 | 0.0910 (0.0612–0.1232) |
| Local mean | Mask attention | 0.1092 | 0.0082 | 0.1009 (0.0702–0.1334) |

The lesion-specificity gap was positive for every one of the twelve
operator-by-family-by-seed combinations. Thus the Gate 0 ordering was not a
Telea-specific numerical accident: changing lesion content affects the
diagnostic models much more than making the same-sized edit in distant
background.

## Foundation-model artifact test

The stricter validity condition failed decisively:

| Control-edit operator | DINOv2 original-vs-edited AUROC | Frozen maximum |
|---|---:|---:|
| Gaussian | 0.911 | 0.650 |
| Local mean | 0.953 | 0.650 |

Because both members of each original/control pair stayed in the same fold,
the probe could not pass by memorizing a case across train and test. It learned
a general edit signature. The fixed image spot check in
`outputs/bus_faithbench_gate1/operator_spotcheck.png` agrees with the automatic
result: both alternatives create visually distinct smooth or flat regions.

Neither operator met all frozen eligibility criteria, so Gate 1 is **NO-GO**.

## What the result does and does not kill

The result kills the proposed wording that these synthetic images are natural
counterfactuals or that probability changes identify a causal clinical
explanation. Adding Qwen or another VLM now would only measure a mixture of
lesion removal and edit detection.

The result does **not** erase the consistent matched-control observation. It
supports a narrower, honest use as an **artifact-controlled occlusion
sensitivity test**: report lesion and matched-background responses together,
explicitly label the images as perturbations, and avoid claims about realistic
image generation.

The next scientifically distinct route is not another hand-designed repair
filter. It would require either a genuinely trained ultrasound inpainting
model evaluated independently for edit detectability, or a benchmark that
never synthesizes pixels (for example, paired real views/crops and region-token
ablation inside the model). Under the repository's stop rules, hand-designed
pixel replacement stops here.

## Integrity and reproduction

BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
held-device cohort were not opened.

```bash
.venv/bin/python -m pytest tests/ -q
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_bus_faithbench_gate1
```

Machine-readable results are in
`outputs/bus_faithbench_gate1/results.json`; frozen DINOv2 embeddings are in
`outputs/bus_faithbench_gate1/dinov2_embeddings.npz`.
