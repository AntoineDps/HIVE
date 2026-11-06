# Handle data test

The available handle data tests are listed and summarized in the table below:

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 0 | handle single CFD case | case out_Case_65_20_120000_-430000 | -- | r5_m40.pkl |
| test 1 | handle multi CFD case | cases out_Case_65_20_120000_-430000 and out_Case_80_20_140000_-480000_example | -- | r5_m40.pkl |

Run with `python -m script.run_handle_data --case <test>.json`.

## test 0: single case handling

This test handles and processes the single CFD case out_Case_65_20_120000_-430000. Its output `test_0_handle_case` is the CFD reference of most validate and identify tests.

`test_0_handle_case.json`:

```json
{
  "wave_type": "irr",
  "cut_time": [
    30,
    0
  ],
  "duration": null,
  "hydro_sphere_pkl": "r5_m40",
  "dt": 0.05,
  "water_depth": 50,
  "wave_energy_fraction": 0.999,
  "n_wave_components": 100,
  "cases": [
    {
      "T": 6.5,
      "H": 2.0,
      "damping": 120000,
      "stiffness": -430000,
      "tag": null,
      "plot": true
    }
  ],
  "plot_options": {
    "sea_state": true,
    "power": true,
    "dynamics": true,
    "hydro": true,
    "3d": true,
    "variable": [
      "fe_lin",
      "x"
    ]
  }
}
```

## test 1: multi-case handling

This test handles and processes two CFD cases, out_Case_65_20_120000_-430000 and out_Case_80_20_140000_-480000. Its output `test_1_handle_mcase` is the reference of test 12. The two cases must differ in `T`, `H`, `damping` or `stiffness`, since the output names are built from them.

`test_1_handle_mcase.json`:

```json
{
  "wave_type": "irr",
  "cut_time": [
    30,
    0
  ],
  "duration": null,
  "hydro_sphere_pkl": "r5_m40",
  "dt": 0.05,
  "water_depth": 50,
  "wave_energy_fraction": 0.999,
  "n_wave_components": 100,
  "cases": [
    {
      "T": 6.5,
      "H": 2.0,
      "damping": 120000,
      "stiffness": -430000,
      "tag": null,
      "plot": true
    },
    {
      "T": 8.0,
      "H": 2.0,
      "damping": 140000,
      "stiffness": -480000,
      "tag": null,
      "plot": true
    }
  ],
  "plot_options": {
    "sea_state": true,
    "power": true,
    "dynamics": true,
    "hydro": true,
    "3d": true,
    "variable": [
      "fe_lin",
      "x"
    ]
  }
}
```
