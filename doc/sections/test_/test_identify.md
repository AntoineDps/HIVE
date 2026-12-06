# Identify model test

The available identify model tests are listed and summarized in the table below:

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 8 | PI gain identification | synthetic regular wave | `lin_syn` | r5_m40.pkl |
| test 9 | single model viscous drag identification, all methods | test_0_handle_case | `lin` | r5_m40.pkl |
| test 10a | viscous drag on the nonlinear restoring model | test_0_handle_case | `nlr_eta_z0` | r5_m40.pkl |
| test 10b | viscous drag on the nonlinear FK model | test_0_handle_case | `nlfk_x` | r5_m40.pkl |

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
  },
  "plot_options": {}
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
  },
  "plot_options": {}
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
  },
  "plot_options": {}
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
  },
  "plot_options": {}
}
```
