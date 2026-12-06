# Pipeline Overview

HIVE is built around pipelines ran via scripts, each driven by a JSON input file and writing outputs to a structured folder. The core chain is `run_handle_data` → `run_validate` → `run_metric`, with `run_identify` to build new models. 

## Roles

| Script | What it does | Config location | Output location |
|---|---|---|---|
| `run_handle_data` | Reads raw CFD time series, applies cut times and optional resampling, computes wave parameters, decomposes the wave and computes hydrodynamic quantities, saves one processed dataset per case | `inputs/handle_case/<name>.json` | `data/handled/<name>/` |
| `run_validate` | Loads processed datasets (or generates synthetic waves) and `model.json` files, runs the forward simulations via `SimRun` and saves the simulated time series. No metric, no plot | `inputs/validate_case/<name>.json` | `out/validated_case/<name>/` |
| `run_metric` | Reloads a `run_validate` output folder, computes all metrics against the CFD or a model reference, and makes the time series and metric plots | `inputs/metric_case/<name>.json` | `out/validated_case/<validated_case>/` (metric/, plots/) |
| `run_identify` | Uses a scheme module (`viscous_drag` or `pi_gain`) to identify model parameters from CFD data or synthetic waves, writes the identified `model.json` (viscous drag) and the results | `inputs/identify_case/<name>.json` | `out/identified_case/<name>/` |

Each script reads the input `.json` file given by the `--case <name>.json` argument. The stem of that filename becomes the output folder name — choose stems that are short, lowercase, and use underscores.

All input files are strict: every key must be present (`null` means "none"), and a missing or unknown key stops the script with an error. There are no silent defaults.

---

## Project structure

```
code/                      ← repo root
├── source/                ← classes, functions, config
│   ├── classes/           ← Model, SimRun, DataHandle, HydroSphere, Wave, Metric, Plotter, …
│   ├── function/          ← sea state utils, error utils, fe_conv, …
│   └── models/            ← .pkl based BEM model and physics based models
│       ├── bem/
│       │   └── 🔵 r5_m40/
│       │       ├── r5_m40.pkl   ← HydroSphere (run_makeHydroSphere output)
│       │       └── *.png
│       ├── 🔵 lin/
│       │   └── model.json       ← JSON model definition
│       └── 🔵 test_9_viscous_lin/
│           └── model.json       ← identified model, copied from out/identified_case/
├── script/                ← run_*.py entry points
├── inputs/                ← JSON config files
│   ├── handle_case/
│   │   └── 🔵 test_0_handle_case.json
│   ├── validate_case/
│   │   └── 🔵 test_2_physics.json
│   ├── metric_case/
│   │   └── 🔵 test_2_metric.json
│   └── identify_case/
│       └── 🔵 test_9_viscous_lin.json
├── data/
│   ├── bem/               ← raw WAMIT files, converted to .pkl by run_makeHydroSphere
│   │   └── r5/
│   ├── cfd/               ← raw CFD case folders
│   │   ├── out_Case_65_20_120000_-430000_example/
│   │   └── 🔴 out_Case_66_20_emptybasin/
│   └── handled/           ← processed time series and figures
│       └── 🔴 test_0_handle_case/
│           ├── data/
│           └── plots/
├── out/
│   ├── validated_case/
│   │   └── 🔴 test_2_physics/   ← run_validate (data/) + run_metric (metric/, plots/)
│   └── identified_case/
│       └── 🔴 test_9_viscous_lin/
└── doc/                   ← this documentation
```

> 🔵 input files    🔴 outputs written by the `run_*` scripts

---

## Output

The outputs are data (`.csv`), metrics (`.csv`), results (`.json`) and plots (`.png` and `.pkl`). Every plot is saved as both `.png` (for quick viewing) and `.pkl` (interactive Matplotlib figure), then closed: the scripts show no figure during a run. Each script always makes its standard plots, with no plot switch; `run_handle_data` and `run_metric` take a `variable` list for extra time series plots. Reload a `.pkl` interactively with the "load saved figures" option at the rerun prompt, or directly:

```python
import pickle, matplotlib.pyplot as plt

fig = pickle.load(open("plots/spectrum.pkl", "rb"))
plt.show()
```

Every script also writes a copy of its input config and a `run.log` (`metric.log` for `run_metric`) next to its outputs.
