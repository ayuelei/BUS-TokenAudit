# Token-faithfulness external-candidate audit decision

**Decision:** GO. BUS-UCLM is suitable for a separately frozen second-cohort
replication of the lesion-token faithfulness measurement.

## Candidate triage

BUSI and BUSBRA were rejected without inference because both appear as source
prefixes in the 4,030-image BUS-CoT development manifests used to train the
frozen DINOv2 and Qwen adapters. They cannot provide an independent external
test of those models. The BUSBRA Toshiba subset also remains prospectively
locked.

BUS-UCLM was the only currently available non-locked candidate with all three
required elements: benign/malignant labels, pixel-level lesion masks, and a
source not declared in BUS-CoT.

## Frozen BUS-UCLM cohort

- 264 lesion images: 174 benign and 90 malignant;
- 36 filename-derived patient codes;
- 5 patient codes contain both benign and malignant lesion images;
- every image and mask exists and every selected mask has foreground; and
- the manifest is frozen at
  `manifests/token_external_candidate_v1/bus_uclm.csv` with SHA-256
  `19724aa3cd184662e9fcb2e481015ecaf7ec1cea069247966616f8b8cb0aa995`.

The 419 normal BUS-UCLM frames were excluded before hashing because this gate
requires a lesion mask and a benign/malignant endpoint.

## Contamination audit

All 264 candidate images were compared with every image in the frozen BUS-CoT
development train and validation manifests:

- reference images: 4,030;
- exact SHA-256 matches: 0;
- perceptual-hash pairs at Hamming distance <= 4: 0; and
- minimum cross-cohort perceptual-hash distance: 12.

Every frozen condition passed. No model inference was performed in this audit.

## Interpretation

BUS-UCLM can test whether the lesion-versus-matched-background token effect
seen on BrEaST is cohort-stable. It cannot provide a large independent patient
sample: 264 frames reduce to only 36 patient codes. Any next gate must therefore
report patient-cluster bootstrap intervals and treat image-level intervals as
invalid. The five mixed-label patient codes must remain intact as clusters.

A useful next experiment is now well defined: run the unchanged three-seed
DINOv2 and Qwen token interventions on BUS-UCLM, require original diagnostic
signal first, and test effect direction and magnitude using patient-cluster
resampling. No threshold or adapter may be tuned on BUS-UCLM.

## Integrity

BUSI-WHU, UDIAT, the official BUS-CoT test split, and the BUSBRA Toshiba cohort
remained unopened. Machine-readable evidence is in
`outputs/token_external_candidate_audit/results.json`.
