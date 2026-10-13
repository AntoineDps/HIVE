# Pipeline Overview

HIVE is built around three pipelines ran via scripts, `run_handle_data`, `run_validate` and `run_identify`, each driven by a JSON input file and
writing outputs to a structured folder. 

## Roles

| Script | What it does | Config location | Output location |
|---|---|---|---|
| `run_handle_data` | Reads raw CFD time series, applies cut times and optional resampling, computes wave parameters and hydrodynamic quantities, saves one processed dataset per case | `inputs/handle_case/<name>.json` | `data/handled/<name>/` |
| `run_validate` | Loads processed datasets and a `model.json`, runs forward simulations via `SimRun`, computes metrics against the CFD reference, produces scatter plots over the $(H_s, T_e)$ parameter space | `inputs/validate_case/<name>.json` | `out/validated_case/<name>/` |
| `run_identify` | Uses a scheme module (`viscous_drag`, `pi_gain`, or `linear_si`) to identify model parameters from CFD data, updates `model.json` with the result | `inputs/identify_case/<name>.json` | `models/<name>/` + `models/<name>/identification/` |

Each script read the input .json file `--case <name>.json` argument. The stem of that filename becomes the output folder name — choose stems that are short, lowercase, and use underscores (e.g. `r5_reg`).


---

## Project structure

```
code/                      ← repo root
├── source/                ← classes, functions, config
│   ├── classes/           ← Model, SimRun, DataHandle, Plotter, …
│   ├── function/          ← sea state utils, error utils, …
│   └── models/            ← .pkl based BEM model and other physics based models and identified models
│       ├── bem/
│       │   └── r5.pkl     ← base BEM HydroSphere file
|       ├── 🔵 linear_sphere_r5
|       |   └── model.json ← JSON model definition
│       └── 🔴 example_identify/     ← run_identify output
│           ├── model.json
│           └── identification/
├── script/                ← run_*.py entry points
├── inputs/                ← JSON config files
│   ├── handle_case/
│   │   └── 🔵 example_cases.json
│   ├── validate_case/
│   │   └── 🔵 example_validate.json
│   └── identify_case/
│       └── 🔵 example_identify.json
├── data/
│   ├── bem/               ← raw BEM files to be converted to .pkl
│   ├── cfd/               ← raw CFD case folders
│   │   └── out_Case_8p0_2p0_120000_-280000/
│   └── handled/           ← processed time series and figures
│       └── 🔴 example_cases/
│           ├── data/
│           └── plots/
├── out/                   ← validation outputs
│   └── validated_case/
│       └── 🔴 example_validate/
└── doc/                   ← this documentation
```

> 🔵 input config files &nbsp;&nbsp; 🔴 outputs written by the `run_*` scripts

---

## Output

The outputs are data (.csv), metrics (.json) and plots (.png and .pkl). Every plot is saved as both `.png` (for quick viewing) and `.pkl` (interactive Matplotlib
figure). Reload a `.pkl` interactively with option `[3]` at the rerun prompt, or directly:

```python
import pickle, matplotlib.pyplot as plt

fig = pickle.load(open("plots/sea_state.pkl", "rb"))
plt.show()
```
