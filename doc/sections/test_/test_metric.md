# Metric model test

The metric tests are directly associated with the validation tests, with one metric test per validation test. The test description can be found in the [validate test](test_validate.md) section. Here are presented the metric input `.json`. Synthetic-wave tests use a model reference (there is no CFD data).

Run with `python -m script.run_metric --case test_<n>_metric.json`.

| test | validated case | reference |
|---|---|---|
| test 2 | `test_2_physics` | CFD |
| test 3 | `test_3_cfd_force` | CFD |
| test 4 | `test_4_dt` | `lin_syn`, `RK4 0.01 linlinlin` |
| test 5 | `test_5_mesh` | `nlfk_x_mesh_80`, `RK4 0.05 linlinlin` |
| test 6 | `test_6_interp` | CFD |
| test 7 | `test_7_ncomp` | `nlfk_syn_ncomp_all`, `RK4 0.05 linlinlin` |
| test 11 | `test_11_viscous` | CFD |
| test 12 | `test_12_physics_mwave` | CFD |

## test 2: physics-based model comparison

`test_2_metric.json`:

```json
{
  "validated_case": "test_2_physics",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": "cfd"
}
```

## test 3: CFD force-based model comparison

`test_3_metric.json`:

```json
{
  "validated_case": "test_3_cfd_force",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": "cfd"
}
```

## test 4: dt and solver type sensitivity analysis

`test_4_metric.json`:

```json
{
  "validated_case": "test_4_dt",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": {
    "model": "lin_syn",
    "solver": "RK4 0.01 linlinlin"
  }
}
```

## test 5: mesh convergence for nonlinear FK

`test_5_metric.json`:

```json
{
  "validated_case": "test_5_mesh",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": {
    "model": "nlfk_x_mesh_80",
    "solver": "RK4 0.05 linlinlin"
  }
}
```

## test 6: interpolation impact

`test_6_metric.json`:

```json
{
  "validated_case": "test_6_interp",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": "cfd"
}
```

## test 7: number of wave components for nonlinear FK

`test_7_metric.json`:

```json
{
  "validated_case": "test_7_ncomp",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": {
    "model": "nlfk_syn_ncomp_all",
    "solver": "RK4 0.05 linlinlin"
  }
}
```

## test 11: identified viscous drag

`test_11_metric.json`:

```json
{
  "validated_case": "test_11_viscous",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": "cfd"
}
```

## test 12: physics-based models on two waves

`test_12_metric.json`:

```json
{
  "validated_case": "test_12_physics_mwave",
  "plot_options": {
    "states": true,
    "forces": true,
    "variable": [],
    "metrics": true
  },
  "reference": "cfd"
}
```
