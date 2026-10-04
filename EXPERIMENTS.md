# Paper-to-code map

All entries are executed from the repository root as `python -m scripts.NAME`.
Use `--help` to inspect arguments. Read
[the reproduction specification](docs/AUDIT_SPECIFICATION.md) first. Original
protocol/decision snapshots are retained in the local research archive; this
public document summarizes completed analyses, not a new preregistration.

| Analysis | Entry points |
|---|---|
| Development training | `run_recorded_training`, `train_visual_encoder`, `train_qwen_lora` |
| Pixel-editing feasibility | `build_bus_faithbench_gate0_manifest`, `evaluate_bus_faithbench_gate0`, `evaluate_bus_faithbench_gate1` |
| Initial DINO token audit | `build_dino_token_gate_manifest`, `evaluate_dino_token_faithfulness_gate` |
| Initial Qwen token audit | `build_qwen_token_gate_manifest`, `evaluate_qwen_token_faithfulness_gate`, `summarize_qwen_token_replication` |
| External overlap/geometry audit | `audit_token_external_candidate`, `build_token_external_replication_manifests`, `summarize_token_external_replication` |
| Spatial/boundary controls | `build_token_spatial_controls_manifests`, `evaluate_dino_token_spatial_controls`, `evaluate_qwen_token_spatial_controls`, `summarize_token_spatial_controls` |
| Real background-token donors | `build_token_distribution_manifests`, `evaluate_dino_token_distribution`, `evaluate_qwen_token_distribution`, `summarize_token_distribution_diagnostic` |
| Correctness/selection analysis | `build_token_reliability_manifest`, `analyze_token_reliability_gate` |
| Offline reproduction | `verify_public_package`, `reproduce_saved_results` |
| Cleanup verification against an archived export | `verify_cleanup_consistency --before /path/to/previous-export` |
| Quantitative figures/tables | `make_bus_token_audit_figures` |

## Illustrative audit commands (require authorized data and adapted weights)

```bash
python -m scripts.evaluate_dino_token_spatial_controls --cohort breast
python -m scripts.evaluate_dino_token_spatial_controls --cohort bus_uclm
python -m scripts.evaluate_qwen_token_spatial_controls --cohort breast --seed 42
python -m scripts.evaluate_qwen_token_spatial_controls --cohort bus_uclm --seed 42
python -m scripts.evaluate_dino_token_distribution --cohort breast
python -m scripts.evaluate_qwen_token_distribution --cohort breast --seed 42
```

DINO audit entry points evaluate all three recorded checkpoint seeds. Qwen
entries use one explicit seed at a time; repeat for 43 and 44. Equivalent
BUS-UCLM and donor runs follow the same arguments. Defaults write to historical
`outputs/` locations: use a fresh clone or override output locations to avoid
overwriting the published evidence. Do not change masks, coverage thresholds,
selection rules or seeds based on test performance.

Some retained legacy audit scripts import shared helpers from other entry
points. Those dependencies are included and verified; the old ResNet training
script is no longer needed by the DINOv2 training entry point. Model-free
statistics do not import those model inference entry points.
