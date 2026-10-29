# Solver

Documents the solver entry used in `run_identify` and `run_validate` configs.

---

## input JSON config

```json
{
  "method": "rk4",
  "dt": 0.05,
  "interpolation": {
    "eta_hs": true,
    "fe":     true,
    "fk":     true
  }
}
```

| Field | Type | Default | Options / values | Description |
|---|---|---|---|---|
| `method` | `string` | `"rk4"` | `"euler"`, `"rk2"`, `"rk4"` | Integration method |
| `dt` | `float` | `0.05` | any positive float (s) | Fixed timestep |
| `interpolation` | `dict` | `{"fe": true, "eta_hs": true}` | keys: `"fe"`, `"fk"`, `"eta_hs"` — values: `true` / `false` | Sub-step interpolation flags passed to the model. `"fe"` interpolates the excitation force; `"eta_hs"` interpolates the wave elevation for hydrostatic correction |

## Interpolation options (`solver.interpolation`)

Set in the validate/identify solver config. For force terms driven by a measured time series: `true` interpolates the input at each RK sub-stage time, `false` freezes it at the start of the step. Post-processing always interpolates.

| Key | Terms | Input |
|---|---|---|
| `eta_hs` | `nonlinear_eta`, `nonlinear_eta_z0` | measured η(t) |
| `fk` | `linear_conv` | precomputed `fe(t)` series |
| `fk` | `fk_nonlinear`, `airy` | measured η(t) for the mask and Wheeler (the wave phase always uses the exact time) |

All other terms depend only on the state, or evaluate the wave components analytically (`_x` terms), and need no key. The former key `fe` is rejected: rename it to `fk`.

## Notes

**dt mismatch** — if a solver `dt` differs from the CFD reference `dt` by more than 1 %, the script warns and asks to continue. Metrics are still computed via resampling, but accuracy may be reduced.

IRF and dt: fe_conv interpolates the IRF onto the η time step and convolves once, before the simulation. The result is a series on the wave grid. The old version could return one sample too many, which caused the test 4 error and a hidden one-step shift; that’s fixed.
During the simulation: at every RK sub-step, the solver reads the series and the measured η at the exact time, using linear or cubic interpolation, or the start-of-step value with null. _x terms evaluate the wave components exactly, so they need no interpolation. The radiation state space is integrated by the solver itself.
Synthetic waves: there’s no wave dt any more. The wave is generated once and sampled on each solver’s grid, so every solver sees the same wave.
Interpolation order: linear limits RK4 to second order, because the middle stages read the inputs between samples. Cubic gets fourth order back.
Output: every CSV column is on the solver grid. Plots show each run on its own grid. The metrics compare on the coarser of the model and reference grids, so there’s no interpolation error on nested grids. The cross-correlation and phase curves stay on the reference grid.
Flat-surface nonlinear FK: the pressure is always recomputed at every sub-step. The interpolation setting only affects the measured η used for the wet panels and Wheeler stretching.