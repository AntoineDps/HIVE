# Solver

Documents the solver entry used in `run_validate` (`solvers` list) and `run_identify` (`solver`) configs.

---

## input JSON config

```json
{
  "method": "RK4",
  "dt": 0.05,
  "interpolation": {
    "restoring": "linear",
    "excitation": "linear",
    "cfd": "linear"
  }
}
```

All fields are required.

| Field | Type | Options / values | Description |
|---|---|---|---|
| `method` | `string` | `"euler"`, `"rk2"`, `"rk4"` (any case) | Fixed-step integration method. A discrete model (black surrogate) always uses the `discrete` solver \(X(k+1) = \text{map}(X(k))\), whatever the method |
| `dt` | `float` | any positive float (s) | Fixed timestep. The run covers the whole steps that fit in the input record (η, CFD forces): it ends up to one `dt` before the record end when the duration is not a multiple of `dt`, so no input is ever extrapolated |
| `interpolation` | `dict` | keys `"restoring"`, `"excitation"`, `"cfd"`, all required — values `"linear"`, `"cubic"`, `null` | How measured inputs are read inside a time step. See [interpolation](#interpolation-options) |

In `run_validate`, the solver appears in the run label and the CSV name as `<method> <dt> <interp>`, with the three interpolation options as `lin` / `cub` / `nul` in the order restoring, excitation, cfd (e.g. `RK4 0.05 linlinlin`). Two solvers with the same method, `dt` and interpolation are an error.

---

## Interpolation options

For force terms driven by a measured time series, `"linear"` or `"cubic"` interpolates the input at each RK sub-stage time, and `null` freezes it at the start of the step. Post-processing always interpolates.

| Key | Terms | Input |
|---|---|---|
| `restoring` | `restoring`: `nonlinear_eta`, `nonlinear_eta_z0` | measured η(t) |
| `excitation` | `fk` / `diffraction`: `linear_conv` | precomputed `f_fk_lin` / `fd_lin` series |
| `excitation` | `fk`: `nonlinear`; `pressure_field`: `airy` | measured η(t) for the wetted panels and Wheeler stretching (the wave phase always uses the exact time) |
| `cfd` | any `{"type": "cfd", ...}` term | prescribed CFD columns |

Each key covers one family of sampled inputs. The input is interpolated, then the term computes its force from it as usual.

**`restoring` — measured η(t) in the nonlinear static force**

| Term | What is interpolated | How it is used |
|---|---|---|
| `restoring`: `nonlinear_eta` | measured η at the reference gauge | submerged volume of the sphere below the flat surface at height η: \(F = \rho g V_{sub}(x, \eta) - m g\) |
| `restoring`: `nonlinear_eta_z0` | same | Giorgi form: \(F = \rho g (V_{sub} - \eta A_{WP}) - m g\) |

**`excitation` — the wave excitation inputs**

| Term | What is interpolated | How it is used |
|---|---|---|
| `fk`: `linear_conv` | the series `f_fk_lin`, computed once before the simulation by convolving η with the FK IRF (`fe_conv`) | the force is read directly from the series |
| `diffraction`: `linear_conv` | the series `fd_lin` (η convolved with the diffraction IRF) | same |
| `fk`: `nonlinear` | measured η, **only** for the free-surface height | η sets which panels are wetted (below the flat surface) and the Wheeler stretching of the pressure profile. The dynamic pressure itself, \(\rho g \sum A f_k(z) \cos(\omega t + \varphi)\), is computed from the wave components at the exact time: it needs no interpolation |
| `pressure_field`: `airy` | measured η, same role | same as `fk` `nonlinear`, for the static + dynamic pressure integrated together |

**`cfd` — prescribed CFD forces**

| Term | What is interpolated | How it is used |
|---|---|---|
| any `{"type": "cfd", "force": <column>}` (and `pressure_field` `static_force` / `dynamic_force`) | the CFD column (e.g. `ftot`, `fpto`, `fhd_lin_r`) | the force is read directly from the column |

**Terms with no key** — they read no sampled input:

| Term | Why |
|---|---|
| `restoring`: `linear`, `nonlinear` | depend only on the body position \(x\) |
| `radiation`: `state_space` | depends on the body velocity and the radiation states, integrated by the solver |
| `drag`: `viscous`, `pto` gains | depend only on the body state |
| `_x` terms (`nonlinear_eta_z0_x`, `nonlinear_eta_x`, `fk` `nonlinear_x`, `pressure_field` `airy_x`) | the wave η(x, t) and the pressure are rebuilt from the wave components at the exact time, so there are no samples to interpolate between |

All other terms depend only on the state, or evaluate the wave components analytically (`_x` terms), and need no key.

**Order of accuracy.** Linear interpolation limits RK4 to second order, because the middle stages read the inputs between samples. Cubic interpolation gives fourth order back. `null` is first order.


