# Token-faithfulness external-candidate audit protocol

**Frozen:** 2026-09-29, before computing candidate-to-BUS-CoT image hashes.

## Question

Is there a currently available, non-locked breast-ultrasound cohort that can
support a second-cohort replication of the DINOv2/Qwen lesion-token
faithfulness result without BUS-CoT source leakage?

This is a data-suitability and contamination gate only. It performs no model
inference and does not inspect any locked cohort.

## Candidate triage

- **BUSI:** ineligible by declared provenance because BUS-CoT development
  manifests contain patients with the `BUSI` source prefix.
- **BUSBRA:** ineligible by declared provenance because BUS-CoT development
  manifests contain patients with the `BUSBRA` source prefix. The prospectively
  held Toshiba subset additionally remains locked.
- **BUS-UCLM:** sole hash-audit candidate. Its metadata contains 264 lesion
  images with non-normal labels (174 benign, 90 malignant), tumor masks, and
  36 patient codes inferred from the filename prefix before the final frame
  index. BUS-UCLM is not a declared BUS-CoT source.

BUSI-WHU, UDIAT, the official BUS-CoT test split, and BUSBRA Toshiba are not
candidates and remain unopened.

## Frozen audit

1. Load all 4,030 images in the frozen BUS-CoT development train and validation
   manifests used by the current DINOv2/Qwen checkpoints.
2. Load all 264 benign or malignant BUS-UCLM images and their masks from
   `INFO.csv`; exclude the 419 normal frames because the current question is
   lesion evidence and no benign/malignant diagnostic endpoint exists for
   those frames.
3. Compute SHA-256 and 64-bit DCT perceptual hashes using the repository's
   frozen implementation.
4. Record every exact match and every cross-cohort pHash pair with Hamming
   distance <= 4, plus the global minimum distance.
5. Freeze a patient-coded manifest containing image, mask, label, Doppler,
   marks, and combined-image indicators only if the gate passes.

## Frozen decision rule

The audit is **GO** for a separately prespecified external token-faithfulness
replication only if all conditions hold:

1. at least 200 labeled lesion images, at least 50 malignant images, and at
   least 25 patient codes are available;
2. every image and mask exists and every mask has foreground;
3. there are zero exact image matches to BUS-CoT development;
4. there are zero cross-cohort pHash pairs with Hamming distance <= 4; and
5. patient codes and label counts are frozen so any later uncertainty analysis
   can use patient-cluster resampling.

A GO establishes data suitability, not independence of institutions or a
clinical validation claim. The 36 patient codes are a small effective sample,
and five contain both benign and malignant images; a later protocol must treat
the patient as the resampling cluster and must not split this cohort for model
selection. Failure is **NO-GO** for currently available external replication.

## Required artifacts

- versioned candidate manifest and SHA-256 hash;
- source and candidate provenance/count summary;
- exact/perceptual overlap report; and
- decision document plus README ledger update.
