# Data access and frozen selections

The paper uses only the BUS-CoT **development train/validation** subset and the
BrEaST / BUS-UCLM audit cohorts. Obtain images and masks from the original
dataset custodians; this repository does not mirror datasets or clinical text.

| Dataset | Role and source |
|---|---|
| BUS-CoT | Development adaptation; [original data paper](https://doi.org/10.1038/s41597-026-06702-9) |
| BrEaST | Case-level audit; [original data paper](https://doi.org/10.1038/s41597-024-02984-z), [TCIA collection](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) |
| BUS-UCLM | Patient-cluster audit; [original data paper](https://doi.org/10.1038/s41597-025-04562-3) |

Check the applicable terms at the original source; code visibility does not
grant permission to redistribute data or derived patient-level material.
Dataset release identifiers already present in the research manifests are
retained for matching; they must not be linked to real-world identities.

## Local layout

Exported `image_path` / `mask_path` entries are relative to the repository. Place
authorized files at the exact `data/...` paths given in the manifests, or mount
your dataset directory as `data/`. Do not edit frozen selections in place merely
to change root directories. If a different naming scheme is needed, create a
new versioned manifest and preserve the correspondence and hashes.

BUS-CoT manifests ship only fields needed for identity, grouping, binary labels
and image location. Structured descriptors, pathology subtype and report text
are not distributed. Row order is unchanged, so balanced sampling retains the
recorded behavior. Audit manifests additionally retain mask paths and geometry.

## Split and denominator rules

- BUS-CoT: 3,636 training images / 394 patient-disjoint validation images for
  the DINOv2 development recipe; Qwen uses a recorded 512/128 subset.
- BrEaST: 252 mask-available cases; multi-background eligibility yields 236
  DINOv2 / 235 Qwen cases. BrEaST case IDs are **not** independent patient IDs.
- BUS-UCLM: 264 lesion images / 36 patient codes before model-specific screening;
  main analysis uses 234 images / 35 codes for DINOv2 and 233 / 34 for Qwen.
- Original lesion selection requires 1–64 tokens. Spatial/boundary regions are
  nonempty, occupy at most 40% of the grid and admit four legal backgrounds.
  Dilated masks are not capped again at 64 tokens.
- Boundary variants use different eligible subsets. Do not infer a monotonic
  effect from unpaired cohort averages.

## Excluded/locked cohorts

Do not use BUS-CoT official test, BUSI-WHU, UDIAT or the held BUSBRA Toshiba
device in reproducing this paper. No such data/manifests are shipped. Before
this study, an abandoned pilot used 20 official-test cases; see the preserved
`docs/buscot_official_test_exposure_erratum.md`. This disclosure does not permit
new access to the excluded cohort.
