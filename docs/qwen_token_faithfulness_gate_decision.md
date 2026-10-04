# Qwen2.5-VL token-faithfulness Gate decision

**Decision:** narrow GO. The frozen adapted Qwen2.5-VL malignancy score shows
statistically supported lesion-token dependence, but the effect is modest and
must be replicated across adapter seeds before becoming a paper claim.

## Frozen setup and integrity

The protocol in `docs/qwen_token_faithfulness_gate_protocol.md` was frozen
before Qwen inference on BrEaST.

- Model: Qwen2.5-VL-3B-Instruct plus the previously completed rank-8
  language-and-visual-merger classification adapter.
- Adapter training data: a 512-image BUS-CoT development subset; the adapter
  was selected before this target evaluation because it was the strongest
  prespecified Qwen classification adapter.
- Score: normalized next-token probability over the single tokens `0` and `1`
  after the fixed `<answer>` prompt.
- Reused overlap audit: zero exact or pHash-near BrEaST matches among all 4,030
  BUS-CoT development images; nearest pHash distance 12.
- Dynamic-token eligible subset: 237 cases (149 benign, 88 malignant), from
  252 total cases.
- Visual grids contained 204–255 post-merger tokens; lesion masks were mapped
  at 25% coverage and limited to 64 selected tokens.

The custom no-intervention route, which explicitly inserts visual embeddings
before the language model, reproduced the library class logits exactly
(maximum absolute difference 0.0).

## Original external performance

On all 252 BrEaST cases, original-image next-token scoring achieved:

- AUROC 0.6868;
- balanced accuracy 0.5932;
- Brier score 0.2399; and
- malignant prediction rate 0.7024.

This passed the frozen minimum external AUROC of 0.65 and the non-collapse
prediction-rate rule. It remains a modest and malignancy-biased diagnostic
model, not a competitive clinical classifier.

## Primary mean-token intervention

| Condition | Mean absolute probability change | Label-flip rate | AUROC |
|---|---:|---:|---:|
| Original | — | — | 0.6838 |
| Replace lesion visual tokens | 0.0347 | 0.1097 | 0.6063 |
| Replace matched background tokens | 0.0140 | 0.0675 | 0.6772 |

The lesion-specificity gap was **0.02069** (95% label-stratified bootstrap CI
0.01638–0.02481), just above the frozen 0.02 effect-size threshold. The
differential AUROC loss was **0.07093**, above the required 0.03. The signed
probability changes were -0.0316 for lesion replacement and -0.0040 for the
background control, consistent with removing malignant visual evidence rather
than creating symmetric noise.

## Zero-token sensitivity analysis

Zeroing lesion and control tokens changed probabilities by 0.0450 and 0.0225,
respectively. The paired specificity gap was 0.02256 (95% CI
0.01731–0.02778), and differential AUROC loss was 0.10868. The direction
therefore did not depend on the mean-replacement rule.

All frozen conditions passed, so the formal verdict is **GO**.

## Interpretation and limitations

The defensible result is narrow:

> In one BUS-CoT-adapted Qwen2.5-VL-3B classification adapter with modest
> external BrEaST signal, internal lesion-token interventions perturb the
> malignancy score and discrimination more than equal-count, equal-shape
> background-token interventions.

This is weaker than the DINOv2 result: Qwen's primary specificity gap was
0.0207 versus 0.0960 for DINOv2 under their respective frozen grids. Additional
limitations are material:

- only one Qwen adapter seed exists;
- AUROC is only 0.687 and 70% of cases are called malignant at threshold 0.5;
- bfloat16 next-token logits yield only 13 distinct original probabilities,
  so ranking metrics contain ties;
- the intervention acts on post-merger hidden states and remains
  out-of-distribution; and
- this experiment audits binary diagnosis only, not BI-RADS signs or reports.

The next authorized step is a fixed-hyperparameter seed replication using the
same BUS-CoT training and validation cases. BrEaST is now an opened stability
set, not a new external confirmation set. No structured-sign or report claim
should be made unless the replicated adapters retain the effect.

## Reproduction

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m scripts.build_qwen_token_gate_manifest
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m scripts.evaluate_qwen_token_faithfulness_gate
```

Machine-readable results are in `outputs/qwen_token_gate/results.json`; the
versioned dynamic-token manifest is under `manifests/qwen_token_gate_v1`.
