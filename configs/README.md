# Recorded training configurations

`dino_seed42.json` / 43 / 44 and `qwen_seed42.json` / 43 / 44 are exported from
the arguments of the six completed training reports, not invented new presets.
The recorded hardware-specific device can be overridden without changing the
scientific configuration.

```bash
python -m scripts.run_recorded_training --family dino --seed 42 --print-only
python -m scripts.run_recorded_training --family qwen --seed 43 --device cuda:0 --print-only
```

Remove `--print-only` to actually train. All data/model licenses, excluded-cohort
rules and patient-disjoint checks still apply. Training can take hours and was
not rerun merely to prepare this repository. Existing adapters/checkpoints are
not bundled. Output defaults retain the historical checkpoint locations used
by the audit scripts. Protect the committed evidence by using a fresh working
copy for training and retain the original recorded results separately.
