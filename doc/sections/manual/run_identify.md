# run_identify

Identifies model parameters from CFD reference data or synthetic waves, using a pluggable scheme system.

---

## Run

### first run

```bash
python -m script.run_identify --case <name>.json
```

Config files `<name>.json` live in `inputs/identify_case/`. The filename stem becomes the output folder name under `out/identified_case/`.

### rerun options

When the output folder already exists, the script prompts:

```
[1] erase and redo
[2] stop, do nothing
[3] load saved figures     — reopen existing .pkl plots interactively
[4] save with date suffix  — run and save under <name>_YYYYMMDD (keeps existing folder)
```

Option `[4]` is useful to keep previous identification results while running a new one with the same JSON input.

### available schemes

| Scheme | Description | Note |
|---|---|---|
| `"viscous_drag"` | identify a viscous drag coefficient given a base model to fit CFD reference data | see [Scheme: `viscous_drag`](#scheme-viscous_drag) |
| `"pi_gain"` | find optimal PI gains (PTO stiffness and damping) per sea state that maximize the mean absorbed power | see [Scheme: `pi_gain`](#scheme-pi_gain) |

### what it does

Runs an optimization depending on the chosen identification scheme and based on a chosen model. More explicitly:

1. Loads the base model definition from `source/models/<base_model>/model.json` and its HydroSphere
2. Creates a `DDFeed` — loads the training waves (handled CFD cases or synthetic waves at the BEM water depth) and runs `scheme.prep()`
3. Creates an `Optimizer` — owns the simulation helpers and delegates to `scheme.run()`
4. Computes time margins (`t_warmup`, `t_causal`) from the base model and BEM data
5. Saves the identified model (viscous drag), result JSON, data CSVs and plots to `out/identified_case/<name>/`

---

## Scheme: `viscous_drag`

Identifies the quadratic drag coefficient \(c_v\) in \(f_{visc} = -c_v |\dot{x}| \dot{x}\) for:

- **per-case** — \(c_v\) fitted independently to each wave case
- **global** — single \(c_v\) fitted across all cases pooled together → corresponds to the model output **written to `model.json`**

Every method uses the valid window only: the first `t_warmup` and last `t_causal` seconds (see [Model notes](model.md#notes)) are excluded, from the simulations (`response`) and from the force data (`force`: there the BEM force `base_force` of the handled data is wrong, radiation states start at zero and the excitation convolution is truncated). Global cost: `force` pools every sample of every case (least squares, longer cases weigh more); `response` takes the mean over cases of the objective (each case weighs the same).

### input JSON config

```json
{
  "scheme": "viscous_drag",
  "waves_train": ["test_0_handle_case"],
  "base_model": "lin",
  "scheme_params": {
    "type": ["force", "response"],
    "search": ["opt", "grid"],
    "base_force": "fhyd_lin",
    "c_v_min": 0,
    "c_v_max": 150000,
    "n_points": 10,
    "objective": "rmse_x"
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {"restoring": "linear", "excitation": "linear", "cfd": "linear"}
  },
  "plot_options": {}
}
```

#### top-level entries

| Field | Type | Options / values | Multiple entry (list) | Description |
|---|---|---|---|---|
| `scheme` | `string` | `"viscous_drag"` | No | Identification scheme |
| `waves_train` | `string` | Handled data folder name under `data/handled/` | Yes. All entries are loaded and merged into a single flat pool of wave cases; a folder that cannot be loaded, or two cases with the same label, stop the run | Identification data (CFD cases with a body) |
| `base_model` | `string` | model folder name under `source/models/`. See [Model](model.md) | No | Physics-based model to augment with viscous drag. Its PTO is always replaced by the reference PTO (`{"stiffness": "cfd", "damping": "cfd"}`, a warning is logged if it differed), also in the written `model.json`. Required: its `model.json` must exist and define `body.hydro_sphere_pkl`, otherwise the run stops at config loading |
| `scheme_params` | `dict` | see [`scheme_params`](#scheme_params) below | No | Scheme-specific parameters |
| `solver` | `dict` | see [Solver](solver.md) | No | Simulation solver settings (`method`, `dt`, `interpolation`, all required) |
| `plot_options` | `dict` | `{}` | No | Reserved |

All six top-level keys and the three `solver` keys are required; a missing or unknown key stops the script with an error.

#### `scheme_params`

All fields are required.

| Field | Type | Options / values | Multiple entry (list) | Description |
|---|---|---|---|---|
| `type` | `string` | `"force"`, `"response"` | Yes | Identification type. `"force"` fits \(c_v\) to match \(F_{hyd}\) ; `"response"` fits \(c_v\) to match the motion (objective on the simulated response) |
| `search` | `string` | `"opt"`, `"grid"` | Yes | Search method. `"opt"` uses a bounded scalar optimiser on \([c_{v,min}, c_{v,max}]\) ; `"grid"` sweeps a uniform grid over the same range |
| `base_force` | `string` | any column present in the handled dataset | No | Force column \(f_{col}\) of the base model evaluated on the CFD motion, used by `type = "force"`: \(f_{hyd,cfd} = f_{col} + f_{visc}\). Only `fhyd_lin` (linear model) exists in the handled data. A case without this column or `fhyd_cfd` stops the run |
| `c_v_min` | `float` | non-negative [N·s²/m²] | No | Lower bound of the \(c_v\) search range. `0 ≤ c_v_min < c_v_max` is checked |
| `c_v_max` | `float` | positive [N·s²/m²] | No | Upper bound of the \(c_v\) search range |
| `n_points` | `int` | any positive integer | No | Grid resolution — used only when `search = "grid"` |
| `objective` | `string` | Any available metric, e.g. `"rmse_x"` | No | Metric used to score \(c_v\) candidates |

The four possible `type` × `search` method combinations are: `force_opt`, `force_grid`, `response_opt`, `response_grid`. Pass lists to run several at once. The `model.json` is always written, with the global \(c_v\) of the best method: best `metric_global` for the objective direction (lowest for `"minimize"`, highest for `"maximize"`). Metrics are stored as objective values; a diverged run gives NaN, ranked worst.

---

### Output

The output structure is described below.

```
out/identified_case/<name>/
├── <name>.json               ← copy of the config used
├── model.json                ← base model + viscous drag, with the identified parameters
├── run.log
└── identification/
    ├── result.json           ← identified parameters and objective value per method
    ├── data/
    │   └── *.csv             ← cost curves (force_grid: rmse_force [N], response_grid: objective), simulated time series at best parameter values, sea state grid
    └── plots/
        ├── *.png
        └── *.pkl             ← interactive figure snapshots
```

#### identified model (model.json)

The base model with `"drag": "viscous"`, renamed after the config, and the identification result:

```json
{
  "name": "test_9_viscous_lin",
  "type": "physics",
  "description": "Linear",
  "body": {"hydro_sphere_pkl": "r5_m40", "rho": 1025, "g": 9.81},
  "force_terms": {
    "restoring": "linear",
    "radiation": "state_space",
    "fk": "linear_conv",
    "diffraction": "linear_conv",
    "pressure_field": null,
    "drag": "viscous",
    "pto": {"stiffness": "cfd", "damping": "cfd"}
  },
  "identified": {
    "c_v": 27912.7,
    "method": "response_opt",
    "metric": "rmse_x",
    "metric_value": 0.868,
    "identified_from": "...\\out\\identified_case\\test_9_viscous_lin"
  }
}
```

#### viscous drag and metrics (identification/result.json)

```json
{
  "scheme": "viscous_drag",
  "base_model": "lin",
  "base_force_col": "fhyd_lin",
  "objective": {"name": "rmse_x", "direction": "minimize"},
  "n_cases": 1,
  "results": {
    "response_opt": {
      "c_v_global": 27912.7,
      "metric_global": 0.868,
      "metric_label": "rmse_x",
      "c_v_per_case": {"Hs2p23_Te6p58_d120000_k-430000_example": 27912.7},
      "metric_per_case": {"Hs2p23_Te6p58_d120000_k-430000_example": 0.868},
      "c_v_mean": 27912.7,
      "c_v_std": 0.0,
      "identification_elapsed_s": {
        "per_case": {"Hs2p23_Te6p58_d120000_k-430000_example": 20.1},
        "global": 19.8
      }
    }
  },
  "t_warmup": 30.0,
  "t_causal": 30.0
}
```

One entry per method in `results`.

#### data (identification/data/*.csv)

Contains the data used to generate the figures associated with the identification. A mix of matrix and time series in `.csv` format.

#### plots (identification/plots/*.pkl *.png)

Contains the figures associated with the identification in `.png` and `.pkl` python loadable format.

---

## Scheme: `pi_gain`

Identifies per-sea-state PI controller gains \((B_{pto}, K_{pto})\) that maximise a mean PTO power, computed on the valid window (warm-up and end margins excluded, as in the saved time series). Each training wave gets its own pair of gains (no global gains). The power target is chosen with `objective.name` (direction always `"maximize"`):

| Target | Power | Column |
|---|---|---|
| `"mean_Pabs"` | \(\overline{P_{abs}} = \overline{-f_{pto}\,\dot x} = \overline{P_d + P_s}\), total PTO power | `Pabs` |
| `"mean_Pd"` | \(\overline{P_d} = \overline{B_{pto}\,\dot x^2}\), damper power | `Pd` |

!!! note "Choosing the target: `mean_Pabs` or `mean_Pd`"
    - **`mean_Pabs`** is the power through the whole PTO. It stays correct for any PTO model (nonlinear spring, losses, saturation) since it is computed from the PTO force. But over a finite window it also contains the spring power \(\overline{P_s} = K\,[x^2(t_{end}) - x^2(t_{start})]/(2T)\): energy still stored in the spring at the window edges, not absorbed. It vanishes only over a whole number of cycles in steady state. It is large for short windows and strong reactive control (large \(|K|\) and motion): in `test_8` (90 s window, 13.8 periods) it is −3 % of the power, and the `opt` gains end 6 % away from the analytical ones because the optimiser also acts on where the window ends in the cycle.
    - **`mean_Pd`** is the damper power only: free of the stored-energy term, so the best choice for a linear PTO (it is the power the complex-conjugate theory maximises). It misses any loss not modelled as the linear damper, so it is not suited to a nonlinear or lossy PTO.
    - Rule of thumb: linear PTO → `mean_Pd`; nonlinear / lossy PTO → `mean_Pabs` with a long window (many periods) so the stored-energy term stays small.

### input JSON config

```json
{
  "scheme": "pi_gain",
  "waves_train": [
    {"type": "cfd_case", "case_name": "test_13_handle_emptybasin"},
    {
      "type": "synthetic",
      "wave_type": "reg",
      "T": 6.5,
      "H": 2.0,
      "gamma": null,
      "duration": 150,
      "dw": 0.01,
      "w_end": 8.0,
      "wave_energy_fraction": 0.999,
      "seed": null
    }
  ],
  "base_model": "lin_syn",
  "scheme_params": {
    "method": ["analytical", "opt", "grid"],
    "B_min": 0,
    "B_max": 400000,
    "K_min": -600000,
    "K_max": 200000,
    "n_B": 5,
    "n_K": 5,
    "B_init": 200000,
    "K_init": -200000,
    "objective": {"name": "mean_Pabs", "direction": "maximize"},
    "stability": {"enabled": false, "r": 5.0},
    "n_jobs": 1
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {"restoring": "linear", "excitation": "linear", "cfd": "linear"}
  },
  "plot_options": {}
}
```

#### top-level entries

Identification runs on all waves together — there is no separate pass per entry.

| Field | Type | Options / values | Multiple entry (list) | Description |
|---|---|---|---|---|
| `scheme` | `string` | `"pi_gain"` | No | Identification scheme |
| `waves_train` | `dict` | See [`waves_train`](#waves_train) | Yes. All entries are loaded and merged into a single flat pool of wave cases | Sea states, synthetic or CFD based, on which the PTO gain identification is based |
| `base_model` | `string` | model folder name under `source/models/`. See [Model](model.md) | No | Model on which the PTO gain identification is based. Its PTO is replaced by the gains being optimised |
| `scheme_params` | `dict` | see [`scheme_params`](#scheme_params-fields) below | No | Scheme-specific parameters |
| `solver` | `dict` | see [Solver](solver.md) | No | Simulation solver settings |
| `plot_options` | `dict` | `{}` | No | Reserved |

#### `waves_train`

**CFD case** — `{"type": "cfd_case", "case_name": <handled folder under data/handled/>}`. Every case of the folder is used, including wave-only cases (empty basin): only the wave elevation and its components are needed.

**Synthetic wave** — same keys as in [run_validate](run_validate.md#wave_sources), all required:

| Field | Type | Description |
|---|---|---|
| `type` | `"synthetic"` | Wave generated as a sum of regular components |
| `wave_type` | `"reg"` · `"irr"` | Regular sinusoid or irregular JONSWAP |
| `T` | `float` | Wave period (regular) or energy period (irregular) [s] |
| `H` | `float` | Wave height (regular) or significant wave height (irregular) [m] |
| `gamma` | `float` \| `null` | JONSWAP peak enhancement factor (`null` for regular) |
| `duration` | `float` | Signal duration [s] |
| `dw` | `float` | Frequency step of the components [rad/s] |
| `w_end` | `float` | Highest component frequency [rad/s] |
| `wave_energy_fraction` | `float` | Energy fraction of the components kept around the peak |
| `seed` | `int` \| `null` | Seed of the random phases of an irregular wave (integer: same wave at every run; `null`: new phases at each run). No effect on a regular wave |

The synthetic wave is generated at the solver `dt`, at the BEM water depth of the base model.

#### `scheme_params` fields

| Field | Type | Default | Options / values | Multiple entry (list) | Description |
|---|---|---|---|---|---|
| `method` | `string` | `"opt"` | `"analytical"` (complex-conjugate gains from linear potential flow, `HydroSphere.pi_gain(Te)`, does not consider bounds) · `"opt"` using an optimizer · `"grid"` doing a grid-search · or a list of several | Yes | Identification method(s). Pass a list to run and compare multiple methods in one execution |
| `B_min` | `float` | `0.0` | any float [N·s/m] | No | Lower bound for \(B_{pto}\) search |
| `B_max` | `float` | `1e6` | any float [N·s/m] | No | Upper bound for \(B_{pto}\) search |
| `K_min` | `float` | `-1e6` | any float [N/m] | No | Lower bound for \(K_{pto}\) search |
| `K_max` | `float` | `1e6` | any float [N/m] | No | Upper bound for \(K_{pto}\) search |
| `n_B` | `int` | `20` | any positive integer | No | Grid points along \(B\) axis — used only when `method = "grid"` |
| `n_K` | `int` | `20` | any positive integer | No | Grid points along \(K\) axis — used only when `method = "grid"` |
| `B_init` | `float` | midpoint of `[B_min, B_max]` | any float [N·s/m] | No | Initial value for the `"opt"` optimiser |
| `K_init` | `float` | midpoint of `[K_min, K_max]` | any float [N/m] | No | Initial value for the `"opt"` optimiser |
| `objective` | `dict` | `{"name": "mean_Pabs", "direction": "maximize"}` | `"name"`: `"mean_Pabs"` or `"mean_Pd"`; `"direction"`: `"maximize"` only | No | Power target to maximize (see the note above on choosing it); any other value stops the run |
| `stability` | `dict` | `{"enabled": false, "r": 5.0}` | `enabled`: `true` / `false` · `r`: float (m) | No | Early-stop check: aborts integration if \(|x - \eta| > r\). `r` defaults to buoy radius if not set. A run that stops early, at any time, counts as unstable (no power, never selected) |
| `n_jobs` | `int` | `1` | any integer · `-1` = all CPU cores | No | Parallel workers for `"grid"` search via joblib |

The `"analytical"` method is based on linear potential flow theory and hence limited to regular waves. For irregular waves the energy period is used.

### Output

The output structure is described below. No `model.json` is written: the gains are per sea state.

```
out/identified_case/<name>/
├── <name>.json               ← copy of the config used
├── run.log
└── identification/
    ├── result.json           ← identified gains and objective value per method and case
    ├── data/
    │   ├── *.csv             ← simulated time series at best gains, (B, K) power grids, sea state grids
    │   └── wave/             ← synthetic waves: time series, components, parameters
    └── plots/
        ├── *.png
        └── *.pkl             ← interactive figure snapshots
```

#### PI gains and metrics (result.json)

```json
{
  "scheme": "pi_gain",
  "base_model": "lin_syn",
  "objective": {"name": "mean_Pabs", "direction": "maximize"},
  "stability": {"enabled": false, "r": 5.0},
  "n_cases": 1,
  "results": {
    "analytical": {
      "B_per_case": {"synthetic T=6.5 H=2.0": 82091.5},
      "K_per_case": {"synthetic T=6.5 H=2.0": -435375.3},
      "metric_per_case": {"synthetic T=6.5 H=2.0": 4.96},
      "metric_label": "mean_Pabs",
      "identification_elapsed_s": {"synthetic T=6.5 H=2.0": 3.2e-05}
    }
  },
  "t_warmup": 30.0,
  "t_causal": 30.0
}
```

One entry per method in `results`. Metric values returned as `NaN` correspond to unstable simulations where the stability criterion given in the JSON input config is violated.

#### data (identification/data/*.csv)

Contains the data used to generate the figures associated with the identification. A mix of matrix and time series in `.csv` format.

#### plots (identification/plots/*.pkl *.png)

Contains the figures associated with the identification in `.png` and `.pkl` python loadable format.
