# Qwen token-faithfulness seed-replication decision

**Decision:** GO. The lesion-token dependence of the adapted Qwen2.5-VL
malignancy score replicated across three adapter training seeds.

## Frozen development reconstruction

The exact seed-42 development subsets were reconstructed before training the
new adapters and stored under `manifests/qwen_token_replication_v1`:

- training: 512 images, 440 patients, 256 benign and 256 malignant;
- validation: 128 images, 97 patients, 64 benign and 64 malignant;
- patient overlap: zero;
- frozen train-manifest SHA-256:
  `9fe5a1b6a2212b4fd18c08601e67f1e98188c59144e633666483ce1e796a6577`;
- frozen validation-manifest SHA-256:
  `2872a178e1ef9e7118c3f0cc0ea55257d71d403641707eb369e3cefefdd091c4`.

Seeds 43 and 44 used the identical Qwen2.5-VL-3B base, processor resolution,
prompt, rank-8 language-and-visual-merger LoRA, optimizer, learning rate, batch
size and three-epoch schedule. Both completed all 192 updates. Their final
BUS-CoT validation AUROCs were 0.6924 and 0.6914. Final-epoch adapters were
used without BrEaST-based epoch selection.

## Seed-level BrEaST results

BrEaST is an already opened stability set in this experiment, not a new
external confirmation cohort.

| Seed | Original AUROC | Malignant rate | Mean-token specificity gap (95% CI) | Differential AUROC loss | Zero-token gap |
|---:|---:|---:|---:|---:|---:|
| 42 | 0.6868 | 0.7024 | 0.0207 (0.0164–0.0248) | 0.0709 | 0.0226 |
| 43 | 0.7489 | 0.7341 | 0.0490 (0.0415–0.0569) | 0.0740 | 0.0432 |
| 44 | 0.7460 | 0.7460 | 0.0466 (0.0385–0.0548) | 0.0767 | 0.0461 |

Every seed exceeded the required AUROC 0.60, avoided prediction collapse, had
a positive primary gap, exceeded the 0.015 effect-size threshold, and had a
positive zero-token sensitivity gap. All custom no-intervention forwards
reproduced library class logits exactly.

## Three-seed ensemble

On all 252 BrEaST cases the ensemble achieved:

- AUROC 0.7391;
- balanced accuracy 0.6303;
- Brier score 0.2419; and
- malignant prediction rate 0.7183.

On the 237 token-eligible cases:

| Condition | Mean absolute probability change | Label-flip rate | AUROC |
|---|---:|---:|---:|
| Original | — | — | 0.7312 |
| Mean-replace lesion tokens | 0.0527 | 0.0802 | 0.6512 |
| Mean-replace matched background tokens | 0.0128 | 0.0169 | 0.7240 |

The primary lesion-specificity gap was **0.03991** (95% bootstrap CI
0.03391–0.04622), and the differential AUROC loss was **0.07276**. The zero
replacement sensitivity analysis gave a gap of **0.03737** (95% CI
0.02997–0.04407). All frozen decision conditions passed.

## Interpretation

The original seed-42 effect was not a lucky adapter initialization. Across
three independently trained adapters, internal alteration of lesion-overlapping
visual tokens consistently affected Qwen's malignancy score more than an
equal-shaped, equal-count background-token intervention.

The defensible contribution has therefore strengthened from a one-run pilot to
a reproducible model-reliance result. It still has important boundaries:

- BrEaST has already informed development decisions and cannot serve as a
  future untouched confirmation cohort;
- the ensemble still predicts malignant in 72% of cases and is not calibrated
  for clinical deployment;
- the base model and adapter architecture are unchanged across seeds, so this
  is training stability, not architecture generality;
- token replacement is an internal out-of-distribution intervention; and
- no BI-RADS descriptor or free-form report faithfulness has been established.

The next permissible scientific step is a **fixed-vocabulary BI-RADS finding
token gate**, not report generation. It should test whether lesion-token
ablation changes supported findings (margin, echo, calcification) more than
matched background ablation. Because the prior cross-dataset sign recognizer
failed, that gate needs its own prerequisite showing non-trivial original-image
finding accuracy before any faithfulness result is interpreted.

## Integrity and reproduction

BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba held
device remained unopened.

```bash
.venv/bin/python -m scripts.build_qwen_token_replication_manifests
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.train_qwen_lora \
  --train-manifest manifests/qwen_token_replication_v1/train_seed42_fixed.csv \
  --val-manifest manifests/qwen_token_replication_v1/validation_seed42_fixed.csv \
  --output-dir outputs/qwen_token_replication_seed43 --seed 43 --epochs 3 \
  --batch-size 1 --gradient-accumulation 8 --learning-rate 2e-4 \
  --warmup-ratio 0.05 --lora-rank 8 --adapt-visual-merger \
  --min-pixels 100352 --max-pixels 200704 --skip-initial-eval
.venv/bin/python -m scripts.summarize_qwen_token_replication
```

The final machine-readable result is
`outputs/qwen_token_replication/results.json`.
