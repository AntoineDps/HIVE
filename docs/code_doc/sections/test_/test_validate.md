# Validate model test

The available validate model tests are listed and summarized in the table below:

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 2 | physics-based model comparison | test_0_handle_case | "lin", "nl", "nlr_eta_z0", "nlr_eta_z0_x", "nlfk", "nlfk_x" | r5_m40.pkl |
| test 3 | CFD force-based model comparison | test_0_handle_case | "cfd_replay", "cfd_total", "cfd_residual" | r5_m40.pkl |
| test 4 | dt and solver type sensitivity analysis | synthetic wave | "lin_syn" | r5_m40.pkl |
| test 5 | mesh convergence for nonlinear FK | synthetic wave | "nlfk_x_mesh_10", "nlfk_x_mesh_20", "nlfk_x_mesh_40", "nlfk_x_mesh_60", "nlfk_x_mesh_80" | r5_m10, r5_m20, r5_m40, r5_m60, r5_m80.pkl |
| test 6 | interpolation impact | test_0_handle_case | "lin", "nlr_eta_z0", "nlfk" | r5_m40.pkl |
| test 7 | number of wave components for nonlinear FK | synthetic wave | "nlfk_syn_ncomp_5", "nlfk_syn_ncomp_10", "nlfk_syn_ncomp_30", "nlfk_syn_ncomp_all" | r5_m40.pkl |
| test 11 | identified viscous drag | test_0_handle_case | "lin", "nlr_eta_z0", "nlfk_x", "test_9_viscous_lin", "test_10a_viscous_nlr", "test_10b_viscous_nlfk_x" | r5_m40.pkl |
| test 12 | physics-based models on two waves | test_1_handle_mcase | "lin", "nlr_eta_z0", "nlfk_x" | r5_m40.pkl |
| test 15 | surrogate models against the linear model | all_cases | "lin", "test_13_narx_grey", "test_14_narx_black", "test_18_nn_grey" | r5_m40.pkl |

Run with `python -m script.run_validate --case <test>.json`, then the metric of [test metric](test_metric.md).

## test 2: physics-based model comparison

This test compares and validates the main physics-based WEC models, from full linear to nonlinear FK, using the CFD case from test 0 as reference. The `forces` plots show the role columns, with `fhyd_cfd` overlaid on `F_hyd`.

`test_2_physics.json`:

```json
{
  "models": [
    {
      "name": "lin"
    },
    {
      "name": "nl"
    },
    {
      "name": "nlr_eta_z0"
    },
    {
      "name": "nlr_eta_z0_x"
    },
    {
      "name": "nlfk"
    },
    {
      "name": "nlfk_x"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "test_0_handle_case"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 3: CFD force-based model comparison

This test compares and validates non-physical models by using CFD reference forces directly in the solver. This is a way to compare the CFD solver to the environment solver: `cfd_replay` (all forces from CFD) should reproduce the CFD motion, `cfd_total` and `cfd_residual` check the consistency of solver and data in closed loop. `cfd_total` may diverge with a negative PTO stiffness (no hydrostatic feedback).

`test_3_cfd_force.json`:

```json
{
  "models": [
    {
      "name": "cfd_full_replay"
    },
    {
      "name": "cfd_lin_residual"
    },
    {
      "name": "cfd_nl_residual"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "test_0_handle_case"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "cubic",
        "excitation": "cubic",
        "cfd": "cubic"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 4: dt and solver type sensitivity analysis

In this test, the impact of solver type and dt is observed through the convergence to a reference simulation with the lowest dt and highest order solver (RK4, dt 0.01) in a synthetic irregular wave.

`test_4_dt.json`:

```json
{
  "models": [
    {
      "name": "lin_syn"
    }
  ],
  "wave_sources": [
    {
      "type": "synthetic",
      "wave_type": "irr",
      "T": 6.5,
      "H": 2.0,
      "gamma": 3.3,
      "duration": 150,
      "dw": 0.01,
      "w_end": 8.0,
      "wave_energy_fraction": 0.999,
      "seed": 42
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.01,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    },
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    },
    {
      "method": "RK4",
      "dt": 0.1,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    },
    {
      "method": "RK4",
      "dt": 0.5,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    },
    {
      "method": "RK4",
      "dt": 0.5,
      "interpolation": {
        "restoring": "cubic",
        "excitation": "cubic",
        "cfd": "cubic"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 5: mesh convergence for nonlinear FK

The buoy mesh convergence is studied here in terms of the resulting WEC dynamics using a nonlinear FK model, with the finest mesh as reference. Note that the mesh convergence of the nonlinear FK force is tested, not that of the hydrodynamic coefficients. This test requires different `.pkl` BEM models holding the different mesh resolutions.

`test_5_mesh.json`:

```json
{
  "models": [
    {
      "name": "nlfk_x_mesh_10"
    },
    {
      "name": "nlfk_x_mesh_20"
    },
    {
      "name": "nlfk_x_mesh_40"
    },
    {
      "name": "nlfk_x_mesh_60"
    },
    {
      "name": "nlfk_x_mesh_80"
    }
  ],
  "wave_sources": [
    {
      "type": "synthetic",
      "wave_type": "irr",
      "T": 6.5,
      "H": 2.0,
      "gamma": 3.3,
      "duration": 150,
      "dw": 0.01,
      "w_end": 8.0,
      "wave_energy_fraction": 0.999,
      "seed": 42
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 6: interpolation impact

The impact of interpolating the exogenous inputs of the model (wave elevation, linear excitation force series, CFD-based force) within the solver sub-steps is studied, with all keys `"linear"`, `"cubic"` and `null`. `lin` uses the `excitation` key, `nlr_eta_z0` the `restoring` key, `nlfk` the `excitation` key (wetted panels). The effect grows with dt: a coarser dt (e.g. 0.1) makes it more visible.

`test_6_interp.json`:

```json
{
  "models": [
    {
      "name": "lin"
    },
    {
      "name": "nlr_eta_z0"
    },
    {
      "name": "nlfk"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "test_0_handle_case"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": null,
        "excitation": null,
        "cfd": null
      }
    },
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    },
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "cubic",
        "excitation": "cubic",
        "cfd": "cubic"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 7: number of wave components for nonlinear FK

This test studies the impact of the number of wave components considered in the dynamic pressure of the nonlinear FK force, with all components as reference. It is useful to find a computation time / accuracy trade-off (`time_ratio`).

`test_7_ncomp.json`:

```json
{
  "models": [
    {
      "name": "nlfk_syn_ncomp_5"
    },
    {
      "name": "nlfk_syn_ncomp_10"
    },
    {
      "name": "nlfk_syn_ncomp_30"
    },
    {
      "name": "nlfk_syn_ncomp_60"
    },
    {
      "name": "nlfk_syn_ncomp_100"
    },
    {
      "name": "nlfk_syn_ncomp_all"
    }
  ],
  "wave_sources": [
    {
      "type": "synthetic",
      "wave_type": "irr",
      "T": 6.5,
      "H": 2.0,
      "gamma": 3.3,
      "duration": 150,
      "dw": 0.01,
      "w_end": 8.0,
      "wave_energy_fraction": 0.999,
      "seed": 42
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 11: identified viscous drag

This test compares the three base models with the same models augmented with their identified viscous drag (tests 9, 10a, 10b), against the CFD case of test 0. Effect of the identified drag per model: `F_drag`, and `F_hyd` against `fhyd_cfd` in the `forces` plots. Before running: run tests 9, 10a and 10b, and copy each `out/identified_case/<test>/model.json` to `source/models/<test>/model.json`.

`test_11_viscous.json`:

```json
{
  "models": [
    {
      "name": "lin"
    },
    {
      "name": "nlr_eta_z0"
    },
    {
      "name": "nlfk_x"
    },
    {
      "name": "test_9_viscous_lin"
    },
    {
      "name": "test_10a_viscous_nlr"
    },
    {
      "name": "test_10b_viscous_nlfk"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "test_0_handle_case"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 12: physics-based models on two waves

This test validates the three physics-based model types (linear, nonlinear restoring, nonlinear FK) against two CFD waves at once: a `cfd_case` source runs every case of the handled folder.

`test_12_physics_mwave.json`:

```json
{
  "models": [
    {
      "name": "lin"
    },
    {
      "name": "nlr_eta_z0"
    },
    {
      "name": "nlfk_x"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "test_1_handle_mcase"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

## test 15: surrogate models against the linear model

This test compares the identified surrogate models with the linear model on the six CFD waves of `all_cases`. **Update it as surrogates are added**: identify the new surrogate ([identify tests](test_identify.md)), copy its `model.json` and `learned/` to `source/models/<test>/`, add `{"name": "<test>"}` to `models`.

| model | identified in | trained on |
|---|---|---|
| `test_13_narx_grey` | [identify test 13](test_identify.md#test-13-grey-narx-surrogate) | the 6.5 s, H 2 m wave (`test_0_handle_case`, its last 20 % as validation) |
| `test_14_narx_black` | [identify test 14](test_identify.md#test-14-black-narx-surrogate) | 6.5 s H 2 m and 5 s H 3 m waves (validation 6.5 s H 3 m) |
| `test_18_nn_grey` | [identify test 18](test_identify.md#test-18-grey-nn-surrogate-three-networks) (best: mlp) | as test 13 |

The other waves are unseen by the surrogate. The surrogates run at the `dt` of their training (0.05 s); the black model uses the `discrete` solver whatever the solver of the run.

`test_15_surrogate.json`:

```json
{
  "models": [
    {
      "name": "lin"
    },
    {
      "name": "test_13_narx_grey"
    },
    {
      "name": "test_14_narx_black"
    },
    {
      "name": "test_18_nn_grey"
    }
  ],
  "wave_sources": [
    {
      "type": "cfd_case",
      "case_name": "all_cases"
    }
  ],
  "solvers": [
    {
      "method": "RK4",
      "dt": 0.05,
      "interpolation": {
        "restoring": "linear",
        "excitation": "linear",
        "cfd": "linear"
      }
    }
  ],
  "eta_inputs": [
    {
      "type": "true"
    }
  ],
  "simulation": [
    {
      "type": "closed_loop"
    }
  ]
}
```

Expected (12/2026, handled data of `main`): x NRMSE (`nrmse_true_x`) per wave

| wave | lin | test_13_narx_grey | test_14_narx_black | test_18_nn_grey |
|---|---|---|---|---|
| Te 5.80 Hs 2.00 | 0.641 | 0.593 | 0.399 | 0.912 |
| Te 5.74 Hs 2.89 | 0.564 | 0.540 | 0.366 | 0.830 |
| Te 7.36 Hs 2.00 | 0.569 | 0.558 | 0.448 | 0.764 |
| Te 7.04 Hs 2.95 | 0.571 | 0.523 | 0.429 | 0.778 |
| Te 8.47 Hs 1.88 | 0.604 | 0.617 | 1.894 | 0.726 |
| Te 8.48 Hs 2.88 | 0.554 | 0.542 | diverges | 0.723 |

The black surrogate diverges on the 8 s, H 3 m wave (outside its training range) at t = 63 s, 3 s after the record start: the log reads `Simulated: 24/24 succeeded (1 diverged)` and the CSV holds the run up to 63 s with the column `t_diverged`. The grey NN (mlp, response cost 0.81 on its validation) is stable on every wave but less accurate than the linear model: one training wave and a small network do not generalise; it is a code check of the NN in run_validate, not a tuned model.

