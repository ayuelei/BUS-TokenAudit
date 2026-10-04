# Token spatial-control protocol amendment 1

**Date:** 2026-09-29  
**Timing:** after geometry-only manifest generation and before loading any model
or generating any prediction for this gate.

## Geometry finding

`manifests/token_spatial_controls_v1/summary.json` applied the frozen protocol
without model inference. Two-token dilation substantially enlarges irregular
lesion shapes on the relatively small DINO/Qwen visual-token grids. Requiring
four exact-shape, at-most-1%-overlap translations left only:

- 117 DINO/BrEaST images;
- 109 Qwen/BrEaST images;
- 142 DINO/BUS-UCLM images; and
- 126 Qwen/BUS-UCLM images.

The common erosion-through-dilation2 subset was smaller still (19–39 images).
Thus the original 150-image confirmatory adequacy requirement cannot be met for
`dilate2` for geometric reasons. No probabilities, effects, or model outputs
were examined when making this amendment.

## Frozen amendment

1. The confirmatory boundary-robustness requirement now applies to `original`
   and `dilate1`, both of which pass the original adequacy thresholds in all
   four model/cohort combinations.
2. `erode1` and `dilate2` are still run and reported with patient-cluster
   confidence intervals, but are explicitly descriptive and cannot establish
   or defeat the overall boundary-robustness verdict.
3. Direct monotonic comparisons on the all-four-variant common subset are not
   claimed, because that subset fails the prespecified descriptive minimum of
   100 images. Variant-specific results remain valid on their frozen subsets.
4. All other protocol definitions and decision rules are unchanged.

The geometry REVIEW is preserved as v1. A v2 manifest records this amendment
and changes no case geometry, random seed, mask rule, or model input.

