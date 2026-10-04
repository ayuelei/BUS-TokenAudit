# Qwen2.5-VL token-faithfulness Gate protocol

**Frozen:** 2026-09-29, before any BrEaST inference with a Qwen adapter.

## Question

Does an adapted Qwen2.5-VL malignancy score depend more on visual tokens that
overlap the annotated breast lesion than on an equal-shaped, equal-count set of
distant background visual tokens?

This is a narrow diagnostic-token gate. It does not reopen the stopped
free-form report-generation or structured-sign SFT branches.

## Model fixed before target inference

- Base: locally cached `Qwen/Qwen2.5-VL-3B-Instruct`, commit
  `66285546d2b821cf421d4f5eb2576359d3770cd3`.
- Adapter: `outputs/qwen_lora_merger_3epoch/adapter`, the previously completed
  rank-8 language-plus-visual-merger classification LoRA. It is fixed because
  it was the strongest of the prespecified Qwen classification adapters on the
  patient-disjoint BUS-CoT development comparison; no BrEaST output is used for
  selection.
- Prompt and score: reuse the frozen BUS-CoT prompt ending in `<answer>` and
  calculate the normalized next-token probability over the single tokens `0`
  (benign) and `1` (malignant). This makes every output parseable without
  relying on unconstrained generation.
- Only one adapter seed exists. This gate cannot establish seed stability.

## Data and overlap status

Use the 252 already opened BrEaST cases. Reuse the passed all-image overlap
audit in `manifests/dino_token_gate_v1/summary.json`: BrEaST had zero exact or
pHash-near matches against all 4,030 BUS-CoT development images (nearest pHash
distance 12; review threshold <= 4). The Qwen adapter used a subset of this
audited reference set.

BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba
held-device cohort remain unopened.

## Dynamic Qwen visual-token mapping

The unchanged processor uses `min_pixels=128*28*28` and
`max_pixels=256*28*28`. For each image:

1. obtain the processor's `image_grid_thw` without model inference;
2. map the ground-truth mask to the post-merger visual grid
   `(grid_h/2, grid_w/2)` by area interpolation;
3. mark a visual token as lesion-overlapping when mask coverage is at least
   25%; and
4. require 1–64 lesion tokens and a translated corner control with identical
   binary shape, token count, and no more than 1% lesion overlap.

This geometry-only rule yields 237 eligible cases (149 benign, 88 malignant)
and is frozen before Qwen output.

## Intervention location and conditions

Run Qwen's visual transformer and spatial merger normally. Intervene on the
resulting visual embeddings immediately before they replace `<image>` tokens
in the language-model input. Text embeddings, token positions, attention mask,
and the CLS-free language sequence remain unchanged.

- original visual embeddings;
- lesion tokens replaced by the per-image mean of unselected visual tokens;
- matched-control tokens replaced by the same mean rule;
- lesion tokens set to zero; and
- matched-control tokens set to zero.

The background-mean replacement is primary. Zero replacement is a sensitivity
analysis. The custom no-intervention forward must reproduce the library
next-token logits to maximum absolute error <= 1e-4 before results are accepted.

## Metrics

Report original AUROC, balanced accuracy, Brier score, malignant prediction
rate, probability changes, and label-flip rates. Primary comparisons on the
237 eligible cases are:

- mean-replacement lesion-specificity gap;
- differential AUROC loss (`AUROC_control - AUROC_lesion`); and
- zero-replacement lesion-specificity gap.

Use label-stratified 2,000-resample bootstrap intervals with seed 20260929 for
both specificity gaps.

## Frozen decision rule

The gate is **GO** only if all conditions hold:

1. the reused contamination audit passed and the dynamic-token subset has at
   least 200 cases with at least 50 per class;
2. original next-token AUROC on all 252 BrEaST cases is >= 0.65 and the
   malignant prediction rate is between 0.10 and 0.90;
3. the primary mean-replacement specificity gap is >= 0.02 with a 95%
   bootstrap lower bound above zero;
4. the mean-replacement differential AUROC loss is >= 0.03; and
5. the zero-replacement specificity gap has a bootstrap lower bound above
   zero.

Failure is **NO-GO** for claiming lesion-grounded Qwen diagnosis with this
adapter. Passing would justify replication with additional adapter seeds and
then extension to fixed BI-RADS finding tokens. Neither outcome revives
free-form report generation.

## Required artifacts

- versioned dynamic-token manifest and geometry summary;
- unit tests for grid mapping, matched counts, and embedding replacement;
- original and intervention probabilities for every case;
- machine-readable result, decision document, and README ledger update.
