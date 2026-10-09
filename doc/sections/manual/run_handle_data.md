# run_handle_data

Processes raw CFD time series into a standardised format ready for validation and identification.

---

## Run

### first run

```bash
python -m script.run_handle_data --case <name>.json
```

Config files ´<name>.json´ live in `inputs/handle_case/`. The filename stem becomes the output folder name under `data/handled/`.

### rerun options

When the output folder already exists, the script prompts:

```
[1] erase and redo all     — reprocess + replot from scratch
[2] stop, do nothing
[3] load saved figures     — reopen existing .pkl plots interactively
[4] remake figures only    — reuse processed CSVs, regenerate plots
```

Option `[4]` is useful when tuning plot parameters without reprocessing data.

### what it does

1. Reads each CFD case folder from `data/cfd/`
2. Instantiates a `DataHandle` object per case
3. Calls `processData()` — computes radiation force, hydrostatic force, linear excitation force (`fe_lin`), and absorbed power
4. Optionally resamples to a target `dt`
5. Saves processed data and wave parameters to `data/handled/<name>/data/`
6. Generates and saves plots to `data/handled/<name>/plots/`

---

## Input JSON config

```json
{
  "wave_type": "regular",
  "cut_time": [50, 0],
  "duration": null,
  "hydro_sphere_pkl": "r5",
  "dt": 0.05,
  "cases": [
    {
      "T": 8.0,
      "H": 2.0,
      "damping": 120000,
      "stiffness": -280000,
      "tag": "example",
      "plot": true
    }
  ],
  "plot_options": {
    "sea_state": true,
    "power": true,
    "dynamics": true,
    "hydro": false,
    "3d": false,
    "variable": ["fe_lin", "x"]
  }
}
```

### top-level fields

| Field | Type | Description |
|---|---|---|
| `wave_type` | `"regular"` \| `"irregular"` | Type of wave used in the CFD simulation |
| `cut_time` | `[float, float]` | Seconds to discard from `[start, end]` of the raw signal. Use `0` to keep to the edge |
| `duration` | `float` \| `null` | Maximum duration (s) to retain after the start cut. `null` keeps all remaining data |
| `hydro_sphere_pkl` | `string` | Stem of the BEM `.pkl` file in `source/models/bem/`. e.g. `"r5"` loads `r5.pkl` |
| `dt` | `float` \| `null` | Target resampling timestep (s). `null` keeps the original CFD timestep |
| `cases` | `list` | List of CFD cases to process (see below) |
| `plot_options` | `dict` | Controls which plots are generated (see below) |

### case labels

Each CFD case is assigned a label derived from its parameters. The label is used as the CSV filename stem and as the series label in plots:

```
Hs{H}p{dec}_Te{T}p{dec}_d{damping}_k{stiffness}
```

Example: `Hs2p0_Te8p0_d120000_k-280000`

An optional `"tag"` field in the case config appends a suffix: `Hs2p0_Te8p0_d120000_k-280000_example`.

### `plot_options` fields

| Field | Type | Description |
|---|---|---|
| `sea_state` | `bool` | Wave spectrum, elevation time series, and sea state grid |
| `power` | `bool` | Absorbed power time series, power grid, and accumulated energy |
| `dynamics` | `bool` | Displacement, velocity time series, and phase plot (x vs ẋ) |
| `hydro` | `bool` | Hydrodynamic force breakdown: draft, linear forces, CFD forces, linear vs nonlinear comparisons |
| `3d` | `bool` | 3D scatter of displacement, velocity, and wave elevation |
| `variable` | `list of strings` \| `false` | One time-series plot per named column from `_data.csv`. e.g. `["fe_lin", "x"]` |

---

## Outputs

```
data/handled/<name>/
├── <name>.json               ← copy of the config used
├── run.log
├── data/
│   ├── <label>_data.csv      ← full time series per CFD case
│   └── <label>_wave.csv      ← scalar wave parameters (Hs, Te, J, …)
└── plots/
    ├── <label>_sea_state.png / .pkl
    ├── <label>_power.png / .pkl
    ├── <label>_dynamics.png / .pkl
    ├── <label>_hydro.png / .pkl
    └── <label>_<variable>.png / .pkl
```

### time-series (`_data.csv`)

| Column | Units | Description |
|---|---|---|
| `t` | s | Time |
| `x` | m | Displacement |
| `xdot` | m/s | Velocity |
| `eta` | m | Wave elevation |
| `fe_lin` | N | Linear excitation force (BEM convolution) |
| `fr` | N | Radiation force |
| `fhs_lin` | N | Linear hydrostatic force |
| `fpto` | N | Total PTO force |
| `fd_pto` | N | PTO damping component |
| `fs_pto` | N | PTO spring component |
| `Pabs` | W | Instantaneous absorbed power |
| `Pd` | W | Damping power component |
| `Ps` | W | Spring power component |

### wave parameters (`_wave.csv`)

| Column | Description |
|---|---|
| `Hs` | Significant wave height [m] |
| `Te` | Energy period [s] |
| `J` | Wave energy flux [W/m] |
| `eps` | Wave steepness |









