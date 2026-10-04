# BUS-FaithBench Gate 0 decision

**Decision:** GO to intervention-validity Gate 1; do not yet scale to a VLM
benchmark or make a causal-faithfulness claim.

## What was tested

The protocol in `docs/bus_faithbench_gate0_protocol.md` was frozen before any
new model inference. Three previously trained BUSBRA model families (full
image, mask-attention, and oracle ROI), each with seeds 42/43/44, were evaluated
without adaptation on the 252-case BrEaST-Lesions cohort.

The contamination audit compared BrEaST with all 1,711 BUSBRA development
images. It found no exact matches and no perceptual-hash matches at Hamming
distance <= 4; the nearest distance was 10. The prespecified small-lesion
deletion subset contained 89 cases (68 benign, 21 malignant), satisfying the
minimum-size rule. BUSI-WHU, UDIAT, the official BUS-CoT test split, and the
BUSBRA Toshiba held-device cohort were not used.

## Frozen-gate results

All primary metrics use three-seed probability ensembles.

| Model family | BrEaST AUROC | Lesion deletion change | Control deletion change | Specificity gap (95% CI) | Lesion/control ratio | Same-label background change |
|---|---:|---:|---:|---:|---:|---:|
| Full image | 0.852 | 0.096 | 0.0086 | 0.0877 (0.0592–0.1191) | 11.1 | 0.1427 |
| Mask attention | 0.869 | 0.094 | 0.0056 | 0.0884 (0.0614–0.1171) | 16.7 | 0.1275 |
| Oracle ROI | 0.857 | 0.222 | 0.0000 | 0.2224 (0.1852–0.2591) | infinite | 0.0015 |

The full-image minus oracle-ROI background-sensitivity difference was 0.1412
(95% bootstrap CI 0.1205–0.1627). Lesion deletion reduced AUROC by 0.063 for
the full-image ensemble and 0.092 for mask attention; these are secondary
outcomes because only 21 malignant cases met the deletion-validity restriction.

All frozen conditions passed:

1. contamination and subset-size checks passed;
2. all three families exceeded the required external AUROC of 0.70;
3. full-image and mask-attention lesion-specificity gaps exceeded 0.05, their
   bootstrap intervals excluded zero, ratios exceeded 2, and negative-control
   changes stayed below 0.05; and
4. oracle-ROI background sensitivity was below 0.02 and materially lower than
   full-image sensitivity.

The numerical verdict under the frozen rule is therefore **GO**. The audit can
distinguish a background-exposed decision path from a lesion-cropped positive
control on an external dataset, rather than merely reporting another AUROC.

## Important post-result validity observation

A fixed six-case visual spot check (`outputs/bus_faithbench_gate0/variant_spotcheck.png`)
showed conspicuous radial texture in some Telea-inpainted regions, even after
the prespecified small-lesion restriction. The equal-shape control makes the
lesion-versus-control deletion comparison harder to explain purely by generic
edit magnitude, but it does not prove that either edited image lies on the
natural ultrasound distribution. Donor-lesion inpainting can also leave an
artifact in a swapped background.

This observation does not change the frozen Gate 0 result, whose question was
whether the metrics discriminate known decision paths. It sharply limits the
claim: these edits are probes, not anatomically valid counterfactual images.

## Interpretation and next gate

This is the first surviving mainline candidate after the earlier VLM, RAG,
fusion, and symbolic-reasoning failures, but it is not yet a paper result. The
next experiment must validate the intervention operator before any Qwen,
MedGemma, DINO, or report-generation model is added.

Gate 1 should be frozen around two requirements:

- reproduce lesion-versus-control ordering with at least two deletion
  operators (for example matched constant/noise occlusion and donor-patch
  replacement), not only Telea repair; and
- quantify edit detectability and reject any operator whose artifact signal
  alone separates original from edited images too easily.

Only after an operator passes should the audit be extended to visual foundation
models and VLM outputs (diagnosis, BI-RADS, and structured findings). A future
large model would therefore be a system under audit or an auxiliary report
renderer, not the scientific contribution by itself.

## Reproduction

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m scripts.build_bus_faithbench_gate0_manifest
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_bus_faithbench_gate0
```

Machine-readable results are in `outputs/bus_faithbench_gate0/results.json`;
the versioned manifests and audit summary are under
`manifests/bus_faithbench_gate0_v1`.
