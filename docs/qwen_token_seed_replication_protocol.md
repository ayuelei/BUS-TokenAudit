# Qwen token-faithfulness seed-replication protocol

**Frozen:** 2026-09-29, before training adapter seeds 43 and 44.

## Question

Does the narrow lesion-token dependence observed for the existing seed-42
Qwen2.5-VL adapter persist when only adapter initialization and training order
change?

BrEaST has already been opened by the seed-42 token gate. This experiment is a
training-stability replication, not independent external confirmation.

## Fixed development data

Reconstruct and version the exact development subsets used by seed 42:

- 512 BUS-CoT training images selected by `balanced_limit(..., seed=42)`;
- 128 patient-disjoint BUS-CoT validation images selected by
  `balanced_limit(..., seed=43)` (the original training script used
  `seed + 1` for validation selection).

All three adapters must use these identical versioned manifests. No case is
added, removed, or selected using BrEaST.

## Fixed model and training recipe

- Base: `Qwen/Qwen2.5-VL-3B-Instruct`, locally cached fixed commit.
- Existing reference: seed-42 adapter in
  `outputs/qwen_lora_merger_3epoch/adapter`.
- New adapters: seeds 43 and 44 only.
- LoRA rank 8, alpha 16, dropout 0.05.
- Targets: language `q_proj`, `v_proj`, and both visual-merger MLP linear
  layers.
- Three complete epochs, batch size 1, gradient accumulation 8, learning rate
  2e-4, warmup ratio 0.05, AdamW weight decay 0.01.
- Processor: `min_pixels=128*28*28`, `max_pixels=256*28*28`.
- Use the final epoch adapter; no BrEaST-based epoch or seed selection.

## Stability evaluation

Run the already frozen Qwen token audit unchanged on each new adapter using:

- the same 252 BrEaST original cases;
- the same 237 geometry-eligible token cases;
- the same prompt, class tokens, lesion/control masks, mean and zero
  replacements, bootstrap seed, and overlap audit; and
- the same no-intervention forward-equivalence check.

Create a three-seed probability ensemble for every condition only after all
seed-level predictions are complete. Report both seed-level and ensemble
metrics. Seed 42 comes from the already completed artifact; it is not rerun or
reselected.

## Frozen decision rule

The replication is **GO** only if all conditions hold:

1. both new training runs complete the fixed three epochs on the identical
   manifests and their custom forwards pass equivalence;
2. every seed has original BrEaST AUROC >= 0.60 and malignant prediction rate
   between 0.10 and 0.90;
3. the mean-replacement lesion-specificity gap is positive in all three seeds,
   and at least two seeds have a gap >= 0.015;
4. the three-seed ensemble has original AUROC >= 0.65, mean-replacement gap >=
   0.02 with 95% bootstrap lower bound above zero, and differential AUROC loss
   >= 0.03; and
5. the zero-replacement specificity gap is positive for every seed and the
   ensemble bootstrap lower bound is above zero.

Failure is **NO-GO** for extending Qwen token faithfulness to BI-RADS finding
tokens. Passing supports that next development experiment but still requires a
future untouched cohort for an external claim. BUSI-WHU, UDIAT, the official
BUS-CoT test split, and the BUSBRA Toshiba held device remain unopened.

## Required artifacts

- immutable fixed train/validation manifests and their hashes;
- seed-43 and seed-44 training results and adapters;
- per-seed token-audit results and three-seed ensemble summary;
- decision document, tests, and README ledger update.
