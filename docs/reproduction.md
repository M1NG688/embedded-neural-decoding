# Reproduction guide

## Data and route identifiers

`D0` denotes the primary mental-arithmetic data, `DA` denotes the motor-imagery analysis, and `DB` denotes word generation. `T1` uses held-out participants; `T2` uses held-out sessions within a participant. The frozen files under `项目规划/` retain their original bytes so the training code can check their hashes. Set the environment variable `EEG_FNIRS_SHIN2017_ROOT` to the extracted Shin 2017 signal directory before reading real data. The Python loader documents the expected MATLAB filenames and directory structure.

The training modules reflect the original analysis, including multiple generations of models and intermediate artifacts. The archived SNN2, SNN3 and VAL2 entry points expect earlier outputs, original run registrations, or preprocessed caches. These source files are included for inspection and reuse. A clean run from the provider archives through all neural checkpoints and VAL2 has not been validated for this release.

## Derived tables

- `data/offline/D0_balanced_accuracy.csv` contains the primary participant-level BA for the 18 route–protocol combinations. Form each contrast within participant before computing its mean and t interval. Table 2 uses t intervals rather than the older bootstrap field in `data/benchmark/nine_routes_archive.csv`.
- The corresponding `DA` and `DB` files contain follow-up results. `validation_latency.json` contains the fitted and held-out inference checks. Each follow-up fit used its own training configurations.
- `data/benchmark/ml_ann_240_trials.csv` and `snn_120_trials.csv` contain estimated replay-window boundaries and energy integrations for one original segment per route and protocol. Energy columns ending in `_J` are joules. D0 denotes model execution; D1, D2 and D3 mark EEG preprocessing, fNIRS preprocessing and feature preparation. The manuscript's neural execution point estimates weight representative measurements by architecture frequency. Within-segment dispersion is a separate quantity.
- `waiting_power_and_scenarios.json` contains the waiting-state power and scenario arithmetic. PPK2 current was sampled at 100 kHz and converted using the nominal 5 V supply setting. `ppk2_archive_inventory.json` records file size and SHA-256 for the retained original acquisitions. The originals total about 1.81 GiB and are candidates for a separate data release.

## ESP32-S3 workflows

The target board is `esp32s3_n8r8` in `board_deploy/boards.json`. The recorded settings include 921600 baud, TX/RX GPIO 17/18, and processing markers on GPIO 4–7. For board CLI setup copy `local_config.example.json` to `local_config.json` under `board_deploy/` and configure Arduino CLI and paths. The fold models require the corresponding offline checkpoints. All-participant models are suitable for demonstration; manuscript BA is based on held-out folds.

```sh
python board_deploy/tools/bci_deploy.py --help
python board_deploy/tools/export_models.py --help
python board_deploy/tools/replay.py --help
python ppk2/analyze_ppk2_v2_2.py --help
```

The older helpers under `ppk2/archive/` retain the run-specific alignment logic, including historically recorded windows and local path references. The published CSVs allow numerical review without accessing those local paths. The current PPK2 analysis entry point accepts paths explicitly. No firmware flashing or new board measurement was performed for this release.
