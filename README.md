# BUS-TokenAudit

**Lesion-Matched Hidden-Token Auditing of Foundation Models for Breast Ultrasound**

Research code for auditing lesion versus matched-background dependence in
adapted **DINOv2-Base** and **Qwen2.5-VL-3B-Instruct**. Three training seeds
(42, 43, 44) and two audit cohorts (BrEaST and BUS-UCLM) are retained.

This is an unpublished research-software release, not a clinical diagnostic
system. Lesion dependence does **not** establish diagnostic correctness,
biological causality, or in-distribution interventions. The software is licensed
under [MIT](LICENSE). Publication metadata and trained-weight redistribution
are still pending.

## Install

Python 3.12 on Linux is recommended. For offline statistics and figures:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For CPU token tests and the synthetic demo, also install:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

For GPU model adaptation/inference, use a **separate** environment:

```bash
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements-models.txt
```

Do not install multiple OpenCV wheel variants together. Historical model
experiments used two NVIDIA L20 GPUs. See [reproducibility](REPRODUCIBILITY.md).

## Reproduce without patient images or model weights

```bash
python -m scripts.verify_public_package
python -m pytest tests/ -q
python -m scripts.demo_token_audit
python -m scripts.reproduce_saved_results --output-dir verification
```

The last command recomputes spatial/boundary, donor-replacement and correctness
analyses from the included per-case predictions and compares **every numeric
field** in the regenerated summaries to the saved summaries. It neither runs
model inference nor changes the committed evidence. The synthetic demo is a
wiring check only and contributes no clinical result.

Undefined rejected-case error rates at 100% coverage are preserved as `NaN`
and explicitly matched, not treated as zero. The comparison report counts them.

To regenerate quantitative figures and tables from the saved summaries:

```bash
python -m scripts.make_bus_token_audit_figures --output-dir verification/figures
```

Figures go to the requested directory; this legacy entry point also regenerates
`paper/tables/`. The verified result summaries are not overwritten. The preferred
AI-assisted manuscript schematic and the Word manuscript are intentionally
not part of this code-only repository; a deterministic schematic is generated
by the plotting entry point as a backup, not as measured image evidence.

## Full image/model reruns

1. Obtain data from their original custodians; see [DATASETS.md](DATASETS.md).
2. Mount the authorized development/audit images under `data/` using the paths
   in the exported manifests. No raw images or clinical report text are shipped.
3. Download the **recorded** upstream models. Do not substitute Qwen3-VL for
   Qwen2.5-VL. See [MODEL_CARD.md](MODEL_CARD.md).
4. Review [the reproduction specification](docs/AUDIT_SPECIFICATION.md) and
   the retained implementation/data-exposure disclosures in `docs/`.
5. Inspect and execute [the recorded training recipes](configs/README.md) via
   `python -m scripts.run_recorded_training --family dino --seed 42 --print-only`.
   Repeat for Qwen and seeds 43/44; remove `--print-only` only when ready to train.
6. Use the audit entry points listed in [EXPERIMENTS.md](EXPERIMENTS.md).

The `data/` and trained-weight directories are ignored by Git. BUS-CoT official
test, BUSI-WHU, UDIAT and the held Toshiba device cohort are excluded. A prior
20-case official-test exposure is explicitly documented; that split is not
called globally untouched.

## Repository contents

| Directory/file | Purpose |
|---|---|
| `src/` | Token geometry/interventions, metrics and statistical analysis |
| `scripts/` | Manifest preparation, training, inference, summaries and figures |
| `tests/` | CPU-only tests using synthetic or temporary inputs |
| `configs/` | Six recorded training configurations, seeds 42/43/44 |
| `manifests/` | Frozen development/audit selections, no locked cohorts |
| `outputs/` | Saved aggregate and per-case outputs, no weights/images |
| `docs/` | Reproduction specification, implementation corrections and exposure record |
| `PUBLIC_EXPORT_MANIFEST.json` | Source/export hashes and transformation scope |

Some historical filenames/JSON fields use earlier experimental names. They
are retained for traceability, not proposed as new academic terminology. The
source SHA-256 and portable-export SHA-256 are distinguished; see
[EXPORT_POLICY.md](EXPORT_POLICY.md).

The working tree is limited to BUS-TokenAudit, paper baselines and ablations.
Historical protocol/decision snapshots and the pre-cleanup export are preserved
in the local research archive, not shipped as extra active directions. Saved
prediction files and frozen inputs are retained because they support numerical
reproduction. Pixel-editing failure and the negative correctness analysis are
paper findings and have not been removed. This directory cleanup does not
rewrite Git commit history.

## Publication and reuse

See [CITATION.cff](CITATION.cff) for a repository citation; paper authors and DOI
are not invented. Original software and associated documentation are licensed
under [MIT](LICENSE); see [license scope](LICENSE_STATUS.md).
Dataset/model licenses and third-party rights are independent.

Repository-structure references were inspected on 2026-10-04 and collected in
[RELATED_REPOSITORIES.md](RELATED_REPOSITORIES.md). No third-party implementation
was copied as part of this release. Checks actually completed and remaining
installation limits are listed in [VALIDATION.md](VALIDATION.md).
Support: use this repository's Issues tab.
