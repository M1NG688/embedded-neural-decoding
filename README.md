# Embedded Neural Decoding

A research benchmark of EEG and fNIRS decoders on the ESP32-S3. It compares nine pipelines across three input groups and three decoder families, combining offline balanced accuracy with board-level latency, memory, and energy measurements during signal replay.

This repository contains research source code and derived evidence. The primary experiment uses the mental-arithmetic task from Shin et al. (2017). Follow-up analyses use the motor-imagery task from the same cohort and word generation from a separate Shin et al. study.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/` | Offline preprocessing, conventional and neural models, training, and follow-up analyses |
| `board_deploy/` | C inference and signal processing, Arduino firmware, host replay and model export |
| `ppk2/` | Power Profiler Kit II container and analysis utilities |
| `data/` | Derived benchmark tables, participant-level metrics with study IDs, and acquisition checksums |
| `figures/` | Regenerable archival plots and their source data |

## Reproduce the archived outputs

Use Python 3.11 in an isolated environment. On Windows, set `PYTHONUTF8=1` to keep the original scripts' console text readable.

```sh
python -m pip install -r requirements.txt
python code/selfcheck_abc.py
python code/selfcheck_dl.py
python board_deploy/tests/test_replay_schedule.py
python board_deploy/tests/test_replay_eval.py
python figures/draw_figures.py
```

The figure command writes to `generated/figures/`. These reproduce an earlier figure layout from the archived CSVs. Consult [the reproduction guide](docs/reproduction.md) for table mapping, data setup, firmware, and limits of the verified workflows.

## Measurement scope

Reported working-stage energy is gross board energy over marked processing stages. The sleep experiment measured waiting power separately. Whole-trial savings under periodic light sleep are scenario estimates based on that measured power. Continuous lossless reception in that state was not verified. The primary route rankings are exploratory because outer-test balanced accuracy informed route selection.

## Source data and license

Download Shin 2017 MA/MI from the [TU Berlin project page](https://doc.ml.tu-berlin.de/hBCI/) and Shin 2018 WG from [TU Berlin DepositOnce](https://doi.org/10.14279/depositonce-5830.2), following the conditions listed by each provider. Raw participant signal recordings are obtained from the original providers.

The original project code is released under the [MIT License](LICENSE). Third-party data, tools, and dependencies retain their original terms. See [CITATION.cff](CITATION.cff) for how to cite this repository.
