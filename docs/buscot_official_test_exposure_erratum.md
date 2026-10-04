# BUS-CoT official-test exposure erratum

## Correction

The official BUS-CoT test split is not globally pristine in this workspace.
On 2026-09-27, before the current protocol/decision convention became
systematic, an abandoned zero-shot Qwen2.5-VL pilot ran inference on 20
patient-unique, class-balanced official-test cases. The internal
machine-readable result is outputs/qwen_zero_shot/results.json (SHA-256
`e2afbdd5cffeb683e010bd8ca36e929300badddb1544ac4f4c68b410c7228297`); it is
not distributed because it contains official-test labels and predictions. Its
image keys begin with `test_` and map to `BUSCoT/BUS-Lesion/test/` in the frozen
manifest. A label-free provenance record is distributed as
`docs/buscot_official_test_exposure_record.json`.

No BUS-TokenAudit training, threshold selection, intervention design,
statistical analysis, or reported result uses those 20 cases or any other
official-test image. BUS-TokenAudit uses BUS-CoT train/validation images only
for model development and BrEaST plus BUS-UCLM for token auditing.

## Interpretation of later documents

Later frozen protocols and decisions sometimes state that the official test
split “remained unopened” or “remained untouched.” Those statements were
intended to mean that the split was not used in the gate being documented, but
they are too broad as workspace-level provenance claims. They must be read with
this erratum: the split had already been partially exposed by the earlier
20-case zero-shot pilot and is excluded from all subsequent development and
confirmation claims.

This correction does not change any BUS-TokenAudit metric or verdict. It does
change the appropriate wording: the official test split is **excluded from the
study**, not an untouched future confirmation cohort.
