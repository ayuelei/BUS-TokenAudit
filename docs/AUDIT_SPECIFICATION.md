# BUS-TokenAudit reproduction specification

This is a consolidated description of the completed paper analyses, prepared
on 2026-10-04. It is **not** a newly frozen protocol or retrospective
preregistration. The original protocols, decisions and superseded geometric or
inference snapshots remain in the local research archive. The public working
tree contains the current method, paper baselines and ablations, necessary
frozen inputs, and implementation/data-exposure disclosures.

## Fixed models and data roles

- Adapted DINOv2-Base and Qwen2.5-VL-3B-Instruct, seeds 42, 43 and 44; exact
  training arguments are in the six `configs/` files and their source reports.
- BUS-CoT development train/validation manifests are patient-disjoint.
- BrEaST and duplicate-audited BUS-UCLM are audit cohorts, not sources for
  checkpoint selection, calibration, prompt tuning or ensemble weighting.
- BUS-CoT official test, BUSI-WHU, UDIAT and the held Toshiba device are
  excluded. The earlier 20-case official-test exposure is disclosed separately;
  the split is not described as globally untouched.

## Hidden-token baselines

DINO interventions operate before its Transformer encoder on the 16-by-16
patch grid, leaving CLS unchanged. Qwen interventions operate after the visual
merger and before the language model, using the exact prompted processor path.
Scores are malignant probabilities from the two class logits, not parsed
free-text generations. No-intervention custom/library forward checks use an
absolute tolerance of 1e-4.

Masks select tokens with at least 25% lesion coverage. The initial
single-background analyses restrict the original mask to 1–64 selected tokens
and require an equal-shape, equal-count translated background with at most 1%
lesion overlap. Mean replacement uses the same image's unselected-token mean;
zero replacement is the initial sensitivity baseline. Existing filenames
containing `gate` or `lora` identify saved inputs/checkpoints, not separate
ongoing research directions.

## Main spatial analysis and ablations

Use `manifests/token_spatial_controls_v3` and completed
`outputs/token_spatial_controls_v4` predictions. A region must be nonempty,
occupy no more than 40% of the grid and allow four legal background controls.
The earlier 64-token original-mask restriction is **not reapplied** to dilated
boundary variants.

Four exact-shape translations are selected deterministically: first the
farthest centroid from the lesion, then maximal minimum centroid distance from
already selected controls, with top-row/left-column tie-breaking. With
D(R) = |p(original) - p(intervention at R)|, the main per-case endpoint is
D(lesion) minus the median of the four background effects. Pairwise lesion
superiority counts ties as 0.5.

Spatial ablations include equal-count nearest and farthest non-lesion tokens
(Chebyshev distance), and four deterministic random non-lesion samples.
Boundary ablations are one 8-connected erosion, the original mask, and one or
two 8-connected dilations. Each variant uses its own frozen eligible subset.
Original and one-token dilation support the confirmatory boundary comparison;
erosion and two-token dilation are descriptive. Do not interpret changing
subset means as a within-case monotonic boundary effect. The all-variant common
subset was too small for that claim. Qwen/BrEaST two-token dilation in the
final geometry includes 110 images; 109 belongs to an earlier geometry record.

## Same-image donor sensitivity and distribution diagnostics

For each lesion/background pair, donor positions are sampled without
replacement outside their union. The same ordered donor vectors replace the
lesion and background positions, controlling source image, count and values.
The donor endpoint is the median of four paired differences D(lesion,j) minus
D(background,j). This differs from subtracting a median of background effects
from a single lesion effect. Do not subtract the spatial and donor summary
values and interpret their difference as method improvement.

Geometric random samples and donor selection use deterministic hashes and
seed 20260929. Norm and cosine displacements are descriptive, not proof that
the resulting spatially rearranged token sequence is in-distribution. Qwen
spatial inference evaluates all conditions of a case in one call (up to 27);
donor inference evaluates the original and all eight donor conditions together.
This controls bfloat16 batch-composition effects. Superseded chunked predictions
are not analysis inputs; see the retained implementation errata.

## Pixel-editing paper controls

The quantitative artifact control compares feathered Gaussian suppression and
feathered local-mean occlusion. A frozen DINOv2 representation with standardized,
L2-regularized logistic regression detects original versus background-edited
images using five-fold case-grouped cross-validation; edited versions of one
case stay together. Early Telea inspection and saved full-image, oracle-ROI and
mask-attention diagnostics are retained as paper control evidence, not new
method claims. Legacy `lesion_grounding.py` and `mask_guided_model.py` provide
rendering or baseline checkpoint compatibility and are required by these
entry points. Their unrelated experiment ledgers are not shipped.

## Statistics and correctness boundary

Within a model family, average the three seeds' malignant probabilities before
calculating perturbation effects. Spatial, donor and external analyses use
2,000 patient-cluster bootstrap resamples with seed 20260929. BrEaST has one
image per case; BUS-UCLM keeps every image of a sampled patient together.

The correctness analysis uses the common geometry-eligible BrEaST cases from
the initial single-background results, not the later four-background endpoint.
For each family, rank its mean-replacement lesion-minus-background effect with
average ties; average the two percentile ranks. Diagnostic probability is the
unweighted mean of the two three-seed model-family ensembles, with threshold
0.5. Compare evidence-only, confidence-only and their fixed equal-weight
combination at ceil(0.8*n)/n coverage; ties use canonical case keys. Confidence
is |p - 0.5|. Also report coverages 100%, 90%, 80%, 70% and 60%. This analysis
uses 2,000 label-stratified bootstrap resamples, recomputing ranks and selections
inside each resample. Full-coverage rejected error rates are undefined (`NaN`),
not zero. The negative correctness result remains part of the paper.

## Runnable mapping and provenance

See [EXPERIMENTS.md](../EXPERIMENTS.md) for entry points,
[REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for environment/verification levels,
and [EXPORT_POLICY.md](../EXPORT_POLICY.md) for source-versus-export hashes.
Old descriptions embedded in saved training reports are retained verbatim;
actual arguments, sample counts and configs determine the training recipe.
Changing directory hygiene does not change predictions, cases, seeds, masks,
endpoints or reported numeric results.
