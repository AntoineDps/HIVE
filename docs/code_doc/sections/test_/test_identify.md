# Identify model test

The available identify model tests are listed and summarized in the table below:

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 8 | PI gain identification | synthetic regular wave | `lin_syn` | r5_m40.pkl |
| test 9 | single model viscous drag identification, all methods | test_0_handle_case | `lin` | r5_m40.pkl |
| test 10a | viscous drag on the nonlinear restoring model | test_0_handle_case | `nlr_eta_z0` | r5_m40.pkl |
| test 10b | viscous drag on the nonlinear FK model | test_0_handle_case | `nlfk_x` | r5_m40.pkl |
| test 13 | grey NARX surrogate (learned force on the linear model), grid search, one-step cost | test_0_handle_case (validation: last 20 %), test: all_cases 8 s | body `lin` | r5_m40.pkl |
| test 14 | black NARX surrogate (discrete map), grid search, response cost | all_cases: 2 train, 1 validation, 1 test wave | body `lin` | r5_m40.pkl |

Run with `python -m script.run_identify --case <test>.json`. Outputs land in `out/identified_case/<test>/`. The identified models of tests 9, 10a and 10b are validated in [test 11](test_validate.md#test-11-identified-viscous-drag), after copying each `model.json` to `source/models/<test>/model.json`.

## test 8: PI gain identification

This test identifies the PI gains \((B_{pto}, K_{pto})\) maximising the mean damper power (`mean_Pd`, the right target for a linear PTO, see [run_identify](../manual/run_identify.md#scheme-pi_gain)) of the linear model in a synthetic regular wave, with all methods: analytical (complex-conjugate control from the BEM), optimiser and 5 × 5 grid. Output: `out/identified_case/test_8_pi_gain/` (no `model.json`: gains per sea state).

`test_8_pi_gain.json`:

```json
{
  "scheme": "pi_gain",
  "waves_train": [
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
    "method": [
      "analytical",
      "opt",
      "grid"
    ],
    "B_min": 0,
    "B_max": 400000,
    "K_min": -600000,
    "K_max": 200000,
    "n_B": 5,
    "n_K": 5,
    "B_init": 200000,
    "K_init": -200000,
    "objective": {
      "name": "mean_Pd",
      "direction": "maximize"
    },
    "stability": {
      "enabled": false,
      "r": 5.0
    },
    "n_jobs": 1
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {
      "restoring": "linear",
      "excitation": "linear",
      "cfd": "linear"
    }
  }
}
```

## test 9: single model viscous drag identification, all methods

This test identifies the viscous drag coefficient \(c_v\) of the linear model on the CFD case of test 0, with every type (force, response) and search (opt, grid). The force type fits the residual `fhyd_cfd` − `fhyd_lin` directly; the response type runs one simulation per candidate. Output: `out/identified_case/test_9_viscous_lin/`, with `model.json` from the best method.

`test_9_viscous_lin.json`:

```json
{
  "scheme": "viscous_drag",
  "waves_train": [
    "test_0_handle_case"
  ],
  "base_model": "lin",
  "scheme_params": {
    "type": [
      "force",
      "response"
    ],
    "search": [
      "opt",
      "grid"
    ],
    "base_force": "fhyd_lin",
    "c_v_min": 0,
    "c_v_max": 150000,
    "n_points": 10,
    "objective": "rmse_x"
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {
      "restoring": "linear",
      "excitation": "linear",
      "cfd": "linear"
    }
  }
}
```

## test 10a: viscous drag on the nonlinear restoring model

Viscous drag identification on the nonlinear restoring model, response type only: the force type needs the model's fluid force on the CFD motion as a data column, which exists only for the linear model (`fhyd_lin`).

`test_10a_viscous_nlr.json`:

```json
{
  "scheme": "viscous_drag",
  "waves_train": [
    "test_0_handle_case"
  ],
  "base_model": "nlr_eta_z0",
  "scheme_params": {
    "type": [
      "response"
    ],
    "search": [
      "opt"
    ],
    "base_force": "fhyd_lin",
    "c_v_min": 0,
    "c_v_max": 150000,
    "n_points": 10,
    "objective": "rmse_x"
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {
      "restoring": "linear",
      "excitation": "linear",
      "cfd": "linear"
    }
  }
}
```

## test 10b: viscous drag on the nonlinear FK model

Viscous drag identification on the nonlinear FK model, response type only. Each simulation of the panel model takes about a minute: expect tens of minutes (one line printed per simulation).

`test_10b_viscous_nlfk_x.json`:

```json
{
  "scheme": "viscous_drag",
  "waves_train": [
    "test_0_handle_case"
  ],
  "base_model": "nlfk_syn_ncomp_5",
  "scheme_params": {
    "type": [
      "response"
    ],
    "search": [
      "opt"
    ],
    "base_force": "fhyd_lin",
    "c_v_min": 0,
    "c_v_max": 150000,
    "n_points": 10,
    "objective": "rmse_x"
  },
  "solver": {
    "method": "RK4",
    "dt": 0.05,
    "interpolation": {
      "restoring": "linear",
      "excitation": "linear",
      "cfd": "linear"
    }
  }
}
```

## test 13: grey NARX surrogate

Grey structure on the linear model (`lin` force terms: linear restoring, radiation state space, FK and diffraction convolutions, PTO of the case): a NARX force \(G\) is learned on the residual \(f_{hyd,cfd} - m g + m_{a,\infty}\ddot x - \sum F_{physics}\). Grid of 24 trials: wave past window, output feedback (0 or 0.1 s), wave future window, degree 1–3; one-step cost (`"target"`), validation on the last 20 % of the training record, test on the 8 s wave of `all_cases`. Runs in a few seconds; the best model is then simulated on each case and scored with the HIVE metrics. Output: `out/identified_case/test_13_narx_grey/`.

`test_13_narx_grey.json`: see the example of [run_identify](../manual/run_identify.md#scheme-surrogate).

Expected (12/2026, handled data of `main`): best trial = degree 3 with output feedback, one-step NRMSE ≈ 0.014 / 0.021 / 0.072 (train / validation / test). Its simulation diverges on every case: a one-step fit with output feedback is not a proof of a stable simulation (use `cost: "response"`). With a target consistent with the motion (\(m\ddot x + m g - f_{pto}\)), the response cost selects a stable ARX that improves on `lin` (x NRMSE 0.22 vs 0.57 on the training wave).

## test 14: black NARX surrogate

Black structure: discrete map \(x(k+1) = G(\eta, x, f_{pto})\). Two training waves with different PTO gains (so the PTO effect is identifiable), one validation wave, the 8 s wave as test, all from `all_cases`. Grid of 16 trials (wave past and future windows, \(x\) past window, degree 1–2), cost `"response"`: diverged trials fail. Takes about 1 min. Output: `out/identified_case/test_14_narx_black/`.

```json
{
  "scheme": "surrogate",
  "model": "narx",
  "structure": {"type": "black", "body": "lin", "force_terms": null, "solver": null},
  "data": {
    "train": ["all_cases/Hs2p0_Te6p5_d120000_k-430000", "all_cases/Hs3p0_Te5p0_d130000_k-270000"],
    "validation": {"cases": ["all_cases/Hs3p0_Te6p5_d140000_k-400000"], "fraction": null},
    "test": ["all_cases/Hs2p0_Te8p0_d140000_k-480000"]
  },
  "target": "x",
  "inputs": ["eta", "x", "fpto"],
  "hyperparameter": {
    "search": "grid", "n_trials": null, "cost": "response",
    "t_past": {"eta": [0, 0.2], "x": [0.1, 0.3], "fpto": 0.1},
    "t_future": {"eta": [0, 0.4]},
    "normalization": "zscore",
    "specific": {"degree": [1, 2]}
  },
  "training": {"mode": "one_step", "horizon": null},
  "tracking": {"mlflow": false, "experiment": null}
}
```

Expected (12/2026): 12 of 16 trials diverge; best = ARX with a 0.4 s wave future, simulated x NRMSE ≈ 0.41 (train / validation) and ≈ 2 on the 8 s test wave (poor extrapolation to a longer period).

