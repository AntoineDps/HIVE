# Identify model test

The available identify model tests are listed and summarized in the table below:

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 8 | PI gain identification | synthetic regular wave | `lin_syn` | r5_m40.pkl |
| test 9 | single model viscous drag identification, all methods | test_0_handle_case | `lin` | r5_m40.pkl |
| test 10a | viscous drag on the nonlinear restoring model | test_0_handle_case | `nlr_eta_z0` | r5_m40.pkl |
| test 10b | viscous drag on the nonlinear FK model | test_0_handle_case | `nlfk_x` | r5_m40.pkl |
| test 13 | grey NARX surrogate (learned force on the nonlinear hydrostatic model), grid search, response cost | test_0_handle_case (validation: last 20 %), test: all_cases 8 s | — | r5_m40.pkl |
| test 14 | black NARX surrogate (discrete map), grid search, response cost | all_cases: 2 train, 1 validation, 1 test wave | — | r5_m40.pkl |
| test 16 | grey NARX surrogate, Bayesian search (Optuna, 6 trials), target cost, MLflow on: code check of the search and tracking | as test 13 | — | r5_m40.pkl |
| test 17 | grey NARX surrogate with radiation state space and added mass in the solver, small grid, response cost | as test 13 | — | r5_m40.pkl |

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

Grey structure with the nonlinear hydrostatic force as the only physics term (`restoring: "nonlinear_eta"`, buoyancy of the full submerged volume under the measured free surface; PTO of the case): the NARX force learns the target column `fhd_nl_eta_r` \(= f_{hyd,cfd} - \rho g V_{sub}(x, \eta)\), the rest of the fluid force (radiation incl. added mass, excitation, viscous effects). Body: pickle `r5_m40`. Grid of 32 trials: wave past window (0.5, 1 s), velocity past window (0.1, 0.5 s), output feedback (0, 0.1 s), wave future window (0, 0.5 s), degree 1–2; cost `"response"` (simulated motion, diverged trials fail), validation on the last 20 % of the training record, test on the 8 s wave of `all_cases`. Takes about 40 s. Output: `out/identified_case/test_13_narx_grey/`. Validated in [test 15](test_validate.md#test-15-surrogate-models-against-the-linear-model).

`test_13_narx_grey.json`:

```json
{
  "scheme": "surrogate",
  "model": "narx",
  "structure": {
    "type": "grey",
    "body": "r5_m40",
    "force_terms": {
      "restoring": "nonlinear_eta"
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
  },
  "data": {
    "train": [
      "test_0_handle_case"
    ],
    "validation": {
      "cases": null,
      "fraction": 0.2
    },
    "test": [
      "all_cases/Hs2p0_Te8p0_d140000_k-480000"
    ]
  },
  "target": "fhd_nl_eta_r",
  "inputs": [
    "eta",
    "x",
    "xdot"
  ],
  "hyperparameter": {
    "search": "grid",
    "n_trials": null,
    "cost": "response",
    "t_past": {
      "eta": [
        0.5,
        1.0
      ],
      "x": 0.1,
      "xdot": [
        0.1,
        0.5
      ],
      "fhd_nl_eta_r": [
        0,
        0.1
      ]
    },
    "t_future": {
      "eta": [
        0,
        0.5
      ]
    },
    "normalization": "zscore",
    "specific": {
      "degree": [
        1,
        2
      ]
    }
  },
  "training": {
    "mode": "one_step",
    "horizon": null
  },
  "tracking": {
    "mlflow": false,
    "experiment": null
  }
}
```

Expected (12/2026, handled data of `main`): 24 of 32 trials diverge; best = ARX (degree 1) with 1 s wave past, 0.5 s wave future, 0.5 s velocity past and output feedback; simulated x NRMSE ≈ 0.55 / 0.59 / 0.62 (train / validation / test), close to `lin`. The run writes `identification/report.pdf` (identify report).

## test 14: black NARX surrogate

Black structure: discrete map \(x(k+1) = G(\eta, x, f_{pto})\). Two training waves with different PTO gains (so the PTO effect is identifiable), one validation wave, the 8 s wave as test, all from `all_cases`. Grid of 16 trials (wave past and future windows, \(x\) past window, degree 1–2), cost `"response"`: diverged trials fail. Takes about 1 min. Output: `out/identified_case/test_14_narx_black/`.

```json
{
  "scheme": "surrogate",
  "model": "narx",
  "structure": {"type": "black", "body": "r5_m40", "force_terms": null, "solver": null},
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

Expected (12/2026): 12 of 16 trials diverge; best = ARX with a 0.4 s wave future, simulated x NRMSE ≈ 0.41 (train / validation) and ≈ 2 on the 8 s test wave (poor extrapolation to a longer period). The run writes `identification/report.pdf` (identify report).

## test 16: Bayesian hyperparameter search

Small code check of the Bayesian search (Optuna TPE, seed 0) and of the MLflow tracking (`"tracking": {"mlflow": true, "experiment": "hive_tests"}`, store `MLFLOW_DIR`): the data, structure and target of test 13, 6 trials, cost `"target"` (one-step NRMSE, no simulation in the trials, so it runs in about 15 s). Ranges `{"low", "high", "step"}` for the wave past and future windows and the velocity past window (step 0.05 s = data `dt`), choices (lists) for the output feedback, the normalisation and the degree. Output: `out/identified_case/test_16_narx_bayesian/`.

`test_16_narx_bayesian.json` (hyperparameter part; the rest as test 13):

```json
"hyperparameter": {
  "search": "bayesian",
  "n_trials": 6,
  "cost": "target",
  "t_past": {"eta": {"low": 0.2, "high": 1.0, "step": 0.05}, "x": 0.1,
             "xdot": {"low": 0.05, "high": 0.5, "step": 0.05}, "fhd_nl_eta_r": [0, 0.1]},
  "t_future": {"eta": {"low": 0.0, "high": 0.5, "step": 0.05}},
  "normalization": ["zscore", "minmax"],
  "specific": {"degree": [1, 2]}
}
```

Expected (12/2026): 6 trials, none failed, values on the 0.05 s grid; best = trial 5 (ARX with output feedback), validation one-step NRMSE ≈ 0.003; its simulated x NRMSE ≈ 0.9 / 1.0 / 0.8 (train / validation / test): selecting on the one-step cost does not give a good simulation (see the note in [run_identify](../manual/run_identify.md)). The run writes `identification/report.pdf`.

## test 17: grey surrogate with radiation and added mass

Code check of the grey path with radiation states in the solver: `force_terms` `{"restoring": "nonlinear_eta", "radiation": "state_space", "added_mass": "bem_inf"}`, so the solver is \((m + m_{a,\infty})\ddot x = F_{hs}(x, \eta) + F_{rad,mem} + G + F_{pto}\), and the consistent target `fhd_nl_eta` \(= f_{hyd,cfd} - f_{b,nl,\eta} - f_{r,lin}\) (radiation, added mass included, removed). Data as test 13; ARX, grid of 8 trials (wave past 0.2 / 0.5 s, velocity past 0 / 0.1 s, wave future 0 / 0.5 s), cost `"response"`. About 20 s. Output: `out/identified_case/test_17_narx_grey_radiation/`.

Expected (12/2026, handled data of `main`): 8 trials, none diverged; best = trial 5 (0.5 s wave past and future, no velocity past), simulated x NRMSE ≈ 0.69 / 0.72 / 0.68. Long windows (1 s wave, 0.5 s velocity) give large cancelling lag coefficients (negative damping ≈ 1.9e7 N s/m) and the simulation diverges within 1 s: the explicit learned force, held over the step, is unstable when c·dt/(m + m_a) > 2. Replaying the target column instead of G runs stably (x NRMSE 0.60, the lag of the force.csv force).
