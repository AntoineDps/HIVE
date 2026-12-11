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
[3] save with date suffix  — run and save under <name>_YYYYMMDD (keeps existing folder)
```

Option `[3]` is useful to keep previous identification results while running a new one with the same JSON input.

### available schemes

| Scheme | Description | Note |
|---|---|---|
| `"viscous_drag"` | identify a viscous drag coefficient given a base model to fit CFD reference data | see [Scheme: `viscous_drag`](#scheme-viscous_drag) |
| `"pi_gain"` | find optimal PI gains (PTO stiffness and damping) per sea state that maximize the mean absorbed power | see [Scheme: `pi_gain`](#scheme-pi_gain) |
| `"surrogate"` | identify a data-driven model, grey (learned force in Newton's law) or black (discrete map of the motion), with a hyperparameter search; learners: `narx`, `nn` | see [Scheme: `surrogate`](#scheme-surrogate). Own input keys |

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
  }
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
        └── *.png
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
    "pto": {"stiffness": "cfd", "damping": "cfd"},
    "learned": null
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

#### plots (identification/plots/*.png)

Contains the figures associated with the identification in `.png` format.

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
  }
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
        └── *.png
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

#### plots (identification/plots/*.png)

Contains the figures associated with the identification in `.png` format.

---

## Scheme: `surrogate`

Identifies a data-driven model from CFD runs, with a hyperparameter search. Two choices define a surrogate:

- **structure** (how the learned part enters the equations): [`grey`](#structure-grey) or [`black`](#structure-black);
- **model** (the learner, the algorithm that fits the learned part): [`narx`](#model-narx) or [`nn`](#model-nn).

Both structures are control oriented: the PTO force is always explicit (grey: PTO term; black: PTO force from the gains, fed back as an input). Every learner works with both structures: the structure, the data, the regressor, the search and the outputs are common; only `hyperparameter.specific` and the `learned/` files depend on the learner.

### workflow

1. `DDFeed` loads the train, validation and test cases and builds the learned output of each sample:
    - grey: the `target` column, as is. Samples inside the time margins of the physics terms are left out;
    - black: \(x(k+1)\).
2. `Regressor` builds the regressor vector \(\varphi(k)\) from the windows `t_past` / `t_future` (lag spacing = data `dt`). Training and simulation use the same layout (offline matrix, online buffer).
3. `Optimizer.search` runs the trials (`none`, `grid` or `bayesian`). Each trial fits the learner on the training samples (one-step) and computes its cost on train, validation and test; the validation cost selects the best trial. A failed trial (too large model, diverged simulation) is recorded and skipped.
4. The best model is simulated on every case (`Optimizer.simulate`, stopped if it diverges) and scored with the HIVE metrics (`Metric.compute_all`) on the test waves and on train + validation.
5. `model.json` + `learned/` are written, ready to copy to `source/models/<name>/` and use in [run_validate](run_validate.md); the [report](#report) is built.

### input JSON config

Same layout for every structure and learner; only `hyperparameter.specific` depends on the learner.

```json
{
  "scheme": "surrogate",
  "model": "narx",
  "structure": {
    "type": "grey",
    "body": "r5_m40",
    "force_terms": {"restoring": "nonlinear_eta"},
    "solver": {"method": "RK4", "dt": 0.05,
               "interpolation": {"restoring": "linear", "excitation": "linear", "cfd": "linear"}}
  },
  "data": {
    "train": ["test_0_handle_case"],
    "validation": {"cases": null, "fraction": 0.2},
    "test": ["all_cases/Hs2p0_Te8p0_d140000_k-480000"]
  },
  "target": "fhd_nl_eta_r",
  "inputs": ["eta", "x", "xdot"],
  "hyperparameter": {
    "search": "grid",
    "n_trials": null,
    "cost": "response",
    "t_past": {"eta": [0.5, 1.0], "x": 0.1, "xdot": [0.1, 0.5], "fhd_nl_eta_r": [0, 0.1]},
    "t_future": {"eta": [0, 0.5]},
    "normalization": "zscore",
    "specific": {"degree": [1, 2]}
  },
  "training": {"mode": "one_step", "horizon": null},
  "tracking": {"mlflow": false, "experiment": null}
}
```

Every key is required (`null` = none); a missing or unknown key stops the run.

#### top-level entries

| Field | Type | Options / values | Description |
|---|---|---|---|
| `scheme` | `string` | `"surrogate"` | Identification scheme |
| `model` | `string` | `"narx"`, `"nn"` | Learner, see [Model: `narx`](#model-narx), [Model: `nn`](#model-nn) |
| `structure` | `dict` | see [`structure`](#structure) | Grey or black structure |
| `data` | `dict` | see [`data`](#data) | Train, validation and test cases |
| `target` | `string` | grey: a force column of the handled data · black: `"x"` | What the model must reproduce |
| `inputs` | `list` | grey: `eta`, `x`, `xdot`, `xddot` · black: `eta`, `x`, `xdot`, `fpto` | Signals of the regressor |
| `hyperparameter` | `dict` | see [`hyperparameter`](#hyperparameter) | Search and hyperparameters |
| `training` | `dict` | `{"mode": "one_step", "horizon": null}` | `"one_step"`: fit on the one-step prediction. `"rollout"` (multi-step cost over `horizon` s): not implemented yet |
| `tracking` | `dict` | `{"mlflow": bool, "experiment": string \| null}` | MLflow view of the run, see [MLflow tracking](#mlflow-tracking) |

#### `structure`

| Field | Description |
|---|---|
| `type` | `"grey"` or `"black"`, see below |
| `body` | name of the `HydroSphere` pickle (`source/models/bem/<name>/<name>.pkl`, e.g. `"r5_m40"`): body geometry and mass (restoring, divergence check), and the BEM data used by the physics terms that need it (`added_mass`, `radiation`, `fk`, `diffraction`). `rho` and `g` are the pickle's |
| `force_terms` | grey: the physics force terms of the solver, see below. black: `null` |
| `solver` | grey: [solver](solver.md) settings, `dt` must be the data `dt`. black: `null` |

##### structure: `grey`

Newton's law kept, a learned force \(G\) added to the physics force terms, solved by the RK solver:

\[
m\,\ddot x = \sum F_{physics}(x, \dot x, \eta) + G(\varphi(k)) + F_{pto}
\]

(\(m + m_{a,\infty}\) on the left only with the physics term `added_mass`, see [Model](model.md#added_mass)). \(G\) is evaluated once per time step and held over the solver stages.

- `force_terms`: the physics terms of the solver only, as in a [model](model.md): keys among `restoring`, `radiation`, `added_mass`, `fk`, `diffraction`, `pressure_field`, `drag`; a missing key = not included; `{}` = no physics term (then the target must also hold gravity, which is in `restoring`).
- `target`: \(G\) learns this column of the handled data **as is**. The physics terms only define the solver: the target must be the part of the fluid force they do not give. Reference choice (tests 13, 16): `restoring: "nonlinear_eta"` (nonlinear hydrostatic force of the full submerged volume under the measured free surface, gravity included) and the target `fhd_nl_eta_r` \(= f_{hyd,cfd} - \rho g V_{sub}(x, \eta)\) (see [run_handle_data](run_handle_data.md)): \(G\) is the whole hydrodynamic force (radiation incl. added mass, excitation, viscous effects).
- `inputs`: `eta`, `x`, `xdot`, `xddot` (the handled `xddot`; in simulation the central difference of the previous steps). The past values of the target can be fed back (output feedback, `t_past` of the target): true values in training, the model's own outputs in simulation.
- Written `model.json`: type `physics`, the force terms, PTO `"cfd"` and the force term `"learned": {"type", "structure", "target", "inputs", "path": "learned", "t_past_max", "t_future_max"}`.

##### structure: `black`

A discrete map of the motion, solved by the `discrete` solver at the data `dt`:

\[
x(k+1) = G(\varphi(k)), \qquad \dot x(k) = \frac{x(k) - x(k-1)}{\Delta t}, \qquad F_{pto}(k) = -K x(k) - B \dot x(k)
\]

- `force_terms` and `solver`: `null`; `target`: `"x"`.
- `inputs`: `eta`, `x`, `xdot`, `fpto`. `fpto` is computed from the gains of the case and the backward-difference velocity, in training as in simulation (the first velocity is the CFD one, the initial state of a simulation), so that the PTO effect is identifiable from cases with different gains.
- Written `model.json`: type `discrete`, `"force_terms": null`, `"pto": {"stiffness": "cfd", "damping": "cfd"}` and `"learned"`.

#### `data`

Entries are handled folders under `data/handled/` (every wave of the folder) or `"<folder>/<case>"` for one wave (`<case>` = the file stem, e.g. `Hs2p0_Te6p5_d120000_k-430000`). A wave may appear in one split only. Validation: give exactly one of

- `cases`: a list of entries;
- `fraction`: the last fraction (in time) of every training record.

#### `hyperparameter`

| Field | Description |
|---|---|
| `search` | `"none"`: every hyperparameter one value, one trial · `"grid"`: every combination of the lists · `"bayesian"`: Optuna, `n_trials` trials, see [search: `bayesian`](#search-bayesian) |
| `n_trials` | number of trials of `"bayesian"` (`null` otherwise) |
| `cost` | validation cost that selects: `"target"` = one-step NRMSE of the learned output · `"response"` = NRMSE of the simulated \(x\) against the CFD (a diverged simulation fails the trial) |
| `t_past` | `{signal: seconds}` past window of every input, plus (grey) the target for output feedback (0 = no feedback). Multiples of the data `dt` |
| `t_future` | `{"eta": seconds}` future window (exogenous wave only) |
| `normalization` | `"none"`, `"zscore"`, `"minmax"`, `"maxabs"`: one normaliser per signal (all its lags share it), fitted on the training data only; the output uses the normaliser of its signal and predictions are mapped back to physical units |
| `specific` | hyperparameters of the learner, see the learner's section |

Each hyperparameter (`t_past.<signal>`, `t_future.eta`, `normalization`, `specific.<name>`) takes one of three forms:

| Form | Meaning | Searches |
|---|---|---|
| value, e.g. `0.1` | fixed | all |
| list, e.g. `[1, 2]`, `["zscore", "minmax"]` | categorical choice (no order) | `grid` (every combination), `bayesian` |
| range `{"low", "high", "step", "log"}` | numeric range: integer when `low`, `high` (and `step`) are integers, float otherwise; `"step"`: grid of the range; `"log": true`: log scale (needs `low` > 0, no `step`) | `bayesian` only |

A window range is always float seconds on the data grid (`step` = `dt` by default, a multiple of `dt`, no log scale). The rules are checked before the first trial.

!!! note "One-step cost and simulation"
    A one-step fit with output feedback (past target values, true values in training) can reach a very low one-step cost and still diverge when simulated with its own outputs (test 16). Use `cost: "response"` to select on the simulated motion; the best model is simulated anyway, and its response cost and HIVE metrics are in `result.json`.

##### search: `bayesian`

Optuna with the TPE sampler (Tree-structured Parzen Estimator), seed 0 (reproducible). Each hyperparameter has a prior: uniform over a list (categorical) or over a range (uniform in log with `"log": true`, on the grid with `"step"`). The first 10 trials are drawn at random from the priors. After that, TPE sorts the finished trials by cost and splits them into the best 10 % (at most 25 trials, "good") and the rest ("bad"); it fits one density per group, \(\ell(h)\) on the good and \(g(h)\) on the bad hyperparameter values (a Parzen estimator: a sum of small Gaussian kernels centred on the observed values, a weighted frequency for a categorical), draws 24 candidates from \(\ell\) and picks the one with the largest ratio \(\ell(h)/g(h)\): a value that often gave good costs and rarely bad ones. The hyperparameters are modelled independently. A failed trial returns cost \(+\infty\) and counts as bad. Fewer than about 10 trials is therefore a random search.

#### `training` and `tracking`

`training.mode`: `"one_step"` only (each sample predicted from true past values). `"rollout"` (cost on a simulated horizon) is planned. `tracking`: see [MLflow tracking](#mlflow-tracking).

### Model: `narx`

Kolmogorov–Gabor polynomial of the regressor vector, full expansion up to `degree` (constant included, no term selection), fitted by linear least squares (`numpy.linalg.lstsq`, SVD, accurate when lags are nearly collinear). `degree: 1` is an ARX model. Notation of the report: `t_past` of the output = \(n_a\), of an input = \(n_b\), `t_future` = input advance.

| `specific` key | Values | Description |
|---|---|---|
| `degree` | 1, 2, 3 | polynomial degree; \(\binom{n+d}{d}\) terms for \(n\) regressor entries |

- Size guard: a trial whose regression matrix exceeds 2 GiB fails with a clear error. The rank and condition number of every fit are in `trials.csv`.
- Normalisation: a full polynomial with a constant is unchanged by the per-signal affine maps, so `normalization` only changes the conditioning of the least squares, not the fitted model (`none` can fail at degree 3 with forces of order \(10^5\) N). Keep it fixed (`"zscore"`) rather than searched.
- Deterministic: one fit per hyperparameter set.
- `learned/narx.json`: degree, normalisers (per signal and output), coefficients \(\theta\) (on the normalised regressor and output), term names, fit info; `learned/regressor.json`: the window layout.
- Stability: the learned force is explicit (held over the step). Long collinear windows can give large cancelling coefficients that act as a strong negative damping: the simulation then diverges (unstable when \(c\,\Delta t/(m + m_a) > 2\)). The cost `"response"` rejects such models.

### Model: `nn`

Neural network (PyTorch, `source/classes/NN.py`) from the regressor vector \(\varphi(k)\) to the learned output, on both structures. It needs `torch` in the environment (see [Getting started](../getting_started.md)); it is imported only when an `nn` model is used.

Every `specific` key is required (`null` where unused). Each can be a value, a list or a range (see [`hyperparameter`](#hyperparameter)).

| `specific` key | Values | Description |
|---|---|---|
| `network` | `"mlp"`, `"resnet"`, `"tcn"` | architecture, see below |
| `n_layers` | int ≥ 0 | mlp: hidden layers; resnet, tcn: residual blocks |
| `n_units` | int ≥ 1 | width: units per layer (mlp, resnet), channels (tcn) |
| `kernel_size` | int ≥ 1 | tcn only: kernel of the convolutions |
| `dilation_base` | int ≥ 1 | tcn only: block \(i\) has dilation `dilation_base`\(^i\) |
| `activation` | `"tanh"`, `"relu"`, `"gelu"`, `"silu"`, `"mish"` | hidden activation (`silu` = swish \(x\,\sigma(x)\); `mish` = \(x \tanh(\ln(1 + e^x))\)) |
| `dropout` | 0 ≤ p < 1 | dropout after each hidden layer / block (0 or `null` = none) |
| `optimizer` | `"adam"`, `"adamw"` | `adamw`: decoupled weight decay |
| `learning_rate` | float | initial learning rate (peak for `onecycle`) |
| `weight_decay` | float | L2 (`adam`) or decoupled (`adamw`) weight decay, 0 or `null` = none |
| `batch_size` | int | mini-batch size |
| `max_epochs` | int | maximum epochs |
| `patience` | int | early stopping: epochs without a better validation loss before a run stops |
| `grad_clip` | float | maximum gradient norm, per run (`null` = no clipping) |
| `scheduler` | `"none"`, `"step"`, `"exponential"`, `"cosine"`, `"plateau"`, `"onecycle"` | learning rate scheduler, see below |
| `scheduler_gamma` | float | factor of `step`, `exponential`, `plateau` |
| `scheduler_step` | int | epochs: period of `step`, patience of `plateau` |
| `min_lr` | float | floor of `cosine` and `plateau` |
| `loss` | `"mse"`, `"huber"` | training loss on the normalised output (`huber`: \(\delta = 1\), less sensitive to peaks) |
| `n_run` | int ≥ 1 | trainings of the same hyperparameter set, see [Repeated trainings](#nn-repeated-trainings) |
| `seed` | int | random seed (initialisation, mini-batch order): results are reproducible |

**Networks** (all end with a linear output layer, one output):

- `mlp`: `n_layers` fully connected hidden layers of `n_units`, activation and dropout after each.
- `resnet`: an input layer to `n_units`, then `n_layers` residual blocks \(h \leftarrow h + W_2\,a(W_1\,a(h))\). The skip connections make deeper networks easier to train.
- `tcn` (temporal convolution network): \(\varphi(k)\) is rearranged as a short sequence, one channel per signal, one position per lag (from the largest past lag to the largest future lag; zero where a signal has no lag at that position). A 1×1 convolution to `n_units` channels, then `n_layers` residual blocks of two dilated convolutions (`kernel_size`, dilation `dilation_base`\(^i\), same length, non causal: the sequence is only the regressor window), then the flattened sequence to the output. It uses the time order of the lags, which the mlp ignores. Slower to train than the mlp.

**Training**: mini-batches of the training samples, Adam or AdamW, optional gradient clipping, and the scheduler:

| `scheduler` | Learning rate |
|---|---|
| `none` | constant |
| `step` | × `scheduler_gamma` every `scheduler_step` epochs |
| `exponential` | × `scheduler_gamma` every epoch |
| `cosine` | cosine decay from `learning_rate` to `min_lr` over `max_epochs` |
| `plateau` | × `scheduler_gamma` when the validation loss (mean over the runs) has not improved for `scheduler_step` epochs, down to `min_lr` |
| `onecycle` | rises to `learning_rate` then decays, per mini-batch, over `max_epochs` |

Early stopping: after every epoch the validation loss of each run is computed (the validation split of [`data`](#data), so an `nn` always needs a validation split); each run keeps the weights of its best epoch, and training stops when every run has gone `patience` epochs without improving. A run that stops improving keeps training until all runs stop, but its best weights are not changed.

#### NN: repeated trainings

A network fit depends on its random initialisation and mini-batch order. With `n_run` > 1, each hyperparameter set is trained `n_run` times (each run its own initialisation and batch order), and:

- the trial cost (`target` or `response`, every split) is the **mean over the runs**; `trials.csv` also has `cost_validation_std`, `cost_validation_min` and `best_run`;
- one run whose simulation diverges (cost `response`) **fails the trial**;
- the **delivered model** is the run of the best trial with the lowest validation cost; the other runs are dropped (`model.json` + `learned/` hold one network).

So the search selects a hyperparameter set that trains well on average, not one lucky initialisation.

The runs are trained together as one ensemble (weights with a leading run dimension, independent gradients): on the GPU (CUDA) when the estimated memory of the whole ensemble is below 80 % of the free GPU memory, otherwise on the CPU (logged). The device is in `trials.csv` (`device`). The GPU runs in full float32 (TF32 disabled), so training is reproducible and a simulation (on the CPU, one step at a time) gives the same outputs as on the GPU to round-off.

!!! note "No pruning"
    Optuna can stop poor trials partway through training (pruning). It is not used: with `n_run` runs trained together and a cost that is the mean over the runs (and with cost `response`, a simulation after training), there is no reliable intermediate value to prune on.

- Normalisation: one normaliser per signal fitted on the training data, output included (as NARX). Unlike NARX it changes the fit: keep `"zscore"` unless searched on purpose.
- `trials.csv` NN columns: `n_params` (one network), `epochs` (trained), `best_epoch_mean`, `device` (and `fit_time`, `time`, as every learner: see [Output](#output)).
- `learned/nn.json`: hyperparameters, normalisers, feature names, tcn layout, fit info, learning curves (per run, train and validation loss per epoch); `learned/nn.pt`: weights of the delivered network; `learned/regressor.json`: the window layout.
- Stability: as NARX, a learned force held over the step or a discrete map can diverge in simulation although its one-step cost is low. Select with cost `"response"` when the model feeds back its own outputs (black, or grey with output feedback).

### Output

```
out/identified_case/<name>/
├── <name>.json, run.log
├── model.json                ← best model (grey: physics + learned term; black: type discrete)
├── learned/                  ← learner files (narx.json, or nn.json + nn.pt), regressor.json
└── identification/
    ├── result.json           ← search, best trial, costs, simulated response cost, HIVE metrics, timing
    ├── data/
    │   ├── trials.csv        ← one row per trial: hyperparameters, costs, fit info, fit_time, time, status
    │   ├── onestep_<split>_<case>.csv   ← best model one-step prediction (t, y, y_hat)
    │   ├── <case>_simulation.csv        ← best model simulated on each case
    │   └── metrics.csv       ← HIVE metrics per case (test, train_validation)
    ├── plots/                ← search, hyperparameters, fit (one-step), response (simulated x)
    ├── report.pdf            ← identification report (below)
    └── report/               ← report.tex and figures/ (vector PDF)
```

Computation time, for every learner:

- `trials.csv`: `fit_time` = training of the learner only (NARX: normalisation, expansion and least squares; NN: the `n_run` trainings of the set, together), `time` = the whole trial (training + costs, with the simulations of cost `"response"`);
- `result.json` `"timing"`: `fit_time_best` (training of the delivered model's trial), `fit_time_total` (sum over the trials), `trial_time_mean`, `search_time` (the whole search, wall clock); also logged to MLflow (`timing.*`, and `fit_time` per trial).

To use the model, copy `model.json` and `learned/` to `source/models/<name>/`. The time margins of the model add the regressor history (`t_past_max`, held constant before the start) and the wave future (`t_future_max`).

#### report

`source/classes/IdentifyReport.py`: a LaTeX document built like the [run_metric report](metric.md) (same layout and requirements: `pdflatex` on the PATH; without it only `report/report.tex` and the figures are written). A failed report is logged and never fails the identification. Sections:

- **Cover**: case, model, structure, target, inputs, search, selection cost, date, git commit, contents.
- **1 Setup**: the structure equation (grey or black), the regressor, the structure table (body, physics force terms, solver, training mode, time margins), the cases per split (duration, regression samples) and the search space.
- **2 Summary**: best trial and its hyperparameters; one-step and simulated x NRMSE per split; size of the fit (NARX: features, terms, samples, rank, condition number; NN: parameters, runs, epochs, device) and its training time; computation time (training of the best model, training of all trials, mean trial, whole search); HIVE metrics of the simulated response (mean ± std over the test cases and over train + validation), with the number of diverged cases.
- **3 Hyperparameter search**: cost of every trial per split and validation vs test; cost against each searched hyperparameter; parallel coordinates (one line per trial through its hyperparameter values and validation cost, colored by the cost, best trial in black, failed trials dashed); the 10 best trials; the failed trials grouped by reason.
- **4 One-step fit**: target and one-step prediction per split (60 s window and scatter of all cases), one-step NRMSE per case.
- **5 Simulated response**: simulated x of the best model against the CFD per case (60 s after the warm-up, divergence time when it diverged), main HIVE metrics per case.
- **6 Learned model**: learner specific. NARX: the largest terms (coefficients on the normalised regressor and output, share of the sum of their magnitudes). NN: the architecture (network, layers, width, activation, parameters, delivered run), the training settings, and the learning curves of the delivered run (train and validation loss per epoch, best epoch marked).
- **Appendix A**: every trial (one-step and response costs per split; last column: condition number for NARX, standard deviation of the validation cost over the runs for NN; training time). **Appendix B**: the identify config and `model.json`, verbatim.

### MLflow tracking

With `"tracking": {"mlflow": true}` the run is also logged to MLflow (`out/` stays the reference): one parent run per identification (search settings, best hyperparameters and costs, HIVE metric means, plots, `result.json`, `model.json`, `report.pdf`, tag `out_dir`) and one nested run per trial (hyperparameters, costs, fit info, status). Store: `MLFLOW_DIR` of `source/config.py` (SQLite `mlflow.db` + `artifacts/`), overridden by the environment variable `HIVE_MLFLOW_DIR`. Experiment: `tracking.experiment` (default `"surrogate"`; the tests use `"hive_tests"`). To browse, start the server and open http://127.0.0.1:5000:

```bash
mlflow ui --backend-store-uri sqlite:///C:/Users/<user>/PhD/research/projects/mlflow_data/wec_modeling_benchmark/mlflow.db
```
