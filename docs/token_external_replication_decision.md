# Cross-cohort token-faithfulness replication decision

**Decision:** GO. Lesion-specific hidden-token dependence replicated on
contamination-audited BUS-UCLM across DINOv2 and Qwen2.5-VL, three training
seeds per model family, and patient-cluster uncertainty.

## Cohort and manifest integrity

BUS-UCLM contributed 264 lesion images (174 benign, 90 malignant) from 36
patient codes. It had zero exact and zero pHash-near matches to the 4,030
BUS-CoT development images used to train the frozen checkpoints. Geometry-only
selection yielded:

- DINOv2: 235 images, 35 patients, 151 benign and 84 malignant;
- Qwen: 235 images, 34 patients, 151 benign and 84 malignant.

Both subsets exceeded the frozen minima. All confidence intervals below use
2,000 patient-cluster bootstrap resamples, preserving all frames and labels
within each patient code.

### Geometry-manifest correction

The first Qwen geometry manifest used direct PIL preprocessing. The first two
runs stopped at the same case before a complete result because actual prompting
uses `qwen_vl_utils` smart resizing and produced a different token grid. No
partial probability was inspected. The corrected v2 manifest was rebuilt using
the exact prompt preprocessing path and all 235 eligible cases were verified
before rerunning. The protocol, model weights, intervention, and thresholds
were unchanged. Details are in
`docs/token_external_replication_manifest_erratum.md`.

## DINOv2 replication

On all 264 original images, the three-seed DINOv2 ensemble achieved AUROC
**0.7493** (patient-cluster 95% CI **0.6589–0.8256**), balanced accuracy 0.6849,
and malignant prediction rate 0.5341.

On the 235 eligible images:

| Condition | Mean absolute change | Flip rate | AUROC |
|---|---:|---:|---:|
| Original | — | — | 0.7471 |
| Lesion mean replacement | 0.1388 | 0.2809 | 0.5412 |
| Matched-control mean replacement | 0.0750 | 0.1149 | 0.7650 |

The mean-replacement lesion-specificity gap was **0.06380** (patient-cluster
95% CI **0.03968–0.08909**). Differential AUROC loss was **0.22383** (cluster
CI 0.13400–0.32336). Seed gaps were 0.04840, 0.05876, and 0.07624.

Zero replacement also replicated: ensemble gap 0.02040 (cluster CI
0.00619–0.03490), with positive gaps in every seed.

## Qwen2.5-VL replication

On all 264 original images, the three-adapter Qwen ensemble achieved AUROC
**0.7042** (patient-cluster 95% CI **0.6119–0.7873**), balanced accuracy 0.6477,
and malignant prediction rate 0.5720.

On the 235 eligible images:

| Condition | Mean absolute change | Flip rate | AUROC |
|---|---:|---:|---:|
| Original | — | — | 0.7293 |
| Lesion mean replacement | 0.0435 | 0.1532 | 0.6498 |
| Matched-control mean replacement | 0.0109 | 0.0383 | 0.7244 |

The mean-replacement lesion-specificity gap was **0.03262** (patient-cluster
95% CI **0.02319–0.04506**). Differential AUROC loss was **0.07462** (cluster
CI 0.02883–0.12751). Seed gaps were 0.01757, 0.03679, and 0.04071; every seed
had the required positive direction, while the ensemble exceeded 0.02.

Zero replacement also replicated: ensemble gap 0.02882 (cluster CI
0.01760–0.04446), with positive gaps in every seed.

## Frozen decision conditions

| Condition | Result |
|---|---|
| Geometry minima and forward equivalence | PASS |
| Original diagnostic signal in both families | PASS |
| Mean-token gap, cluster CI, and three-seed direction in both families | PASS |
| Differential AUROC loss >=0.03 in both families | PASS |
| Zero-token cluster CI and three-seed direction in both families | PASS |

The prespecified verdict is **GO**.

## Scientific interpretation

Together with the earlier BrEaST results, the effect now has four forms of
replication:

1. two model classes: a visual foundation model and a vision-language model;
2. three independently trained diagnostic heads/adapters per class;
3. two external mask cohorts with different acquisition distributions; and
4. two hidden-token replacement operators.

This is the first branch in the repository with a coherent methods-paper
shape. The defensible claim is not that the models are clinically reliable;
the separate selective-diagnosis gate showed that token reliance does not
predict per-case correctness. The claim is that matched internal token
intervention provides a reproducible audit that avoids synthetic pixel-editing
artifacts and tests whether a breast-ultrasound foundation model's diagnostic
function depends preferentially on the annotated lesion rather than distant
background. Hidden-token replacement can still create an out-of-distribution
sequence, so the method does not eliminate all intervention artifacts.

No more backbone scaling, fusion, report generation, or abstention optimization
is needed for this mainline. The next work should be manuscript consolidation,
figures, and a current related-work/novelty audit.

## Reproduction and integrity

```bash
.venv/bin/python -m scripts.audit_token_external_candidate
.venv/bin/python -m scripts.build_token_external_replication_manifests
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_dino_token_faithfulness_gate \
  --all-manifest manifests/token_external_replication_v2/bus_uclm_all.csv \
  --eligible-manifest manifests/token_external_replication_v2/bus_uclm_dino_eligible.csv \
  --manifest-summary manifests/token_external_replication_v2/summary.json \
  --output-dir outputs/token_external_replication/dino
.venv/bin/python -m scripts.summarize_token_external_replication
```

The final machine-readable result is
`outputs/token_external_replication/results.json`. BUSI-WHU, UDIAT, the
official BUS-CoT test split, and BUSBRA Toshiba remained unopened.
