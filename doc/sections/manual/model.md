# Model

Defines the parameter, structure of force variant of the model. Consumed by `run_identify` and `run_validate`.

Config files `model.json` lives in `source/model/<name>/`.

---

## JSON config

This is an example of model.json for a linear WEC augmented with viscous drag.

```json
{
  "name": "linear_sphere_r5",
  "body": {
    "rho": 1025,
    "g": 9.81
  },
  "force_terms": {
    "restoring":  "linear",
    "radiation":  "state_space",
    "excitation": "linear_conv",
    "drag":       null
  },
  "identified": {
    "c_v": 14.2
  }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | `string` | Yes | folder name containing ´model.json´ |
| `body` | `dict` | Yes | `hydro_sphere_pkl`: name of the `HydroSphere` pickle in `models/bem/` (BEM data, mass, radius, stiffness, panel mesh). `rho`, `g`: physical constants (defaults 1025, 9.81) |
| `force_terms` | `dict` | Yes | Composable force model — see [`force_terms`](#force_terms) |
| `identified` | `dict` | No | Parameters written back by `run_identify`. Required if `drag: "viscous"` |

## `force_terms`

Five categories, each holding at most one term. **A missing key means no term** (there are no defaults). Any combination is accepted. When two terms produce the same column name, the second is saved with a `_2` suffix.

| Key | Physics |
|---|---|
| [`restoring`](#restoring) | Static (hydrostatic) pressure, including gravity |
| [`radiation`](#radiation) | Radiation damping and added mass |
| [`excitation`](#excitation) | Wave excitation: dynamic pressure only |
| [`pressure_field`](#pressure_field) | Static + dynamic incident pressure in one panel integration (full nonlinear Froude-Krylov) |
| [`drag`](#drag) | Viscous drag |

A term is written as a string, or as a dict when it takes parameters.

### Conventions

- **Wave components** (A, ω, k, φ), deep water k = ω²/g, waves along +x, x = 0 at the buoy centre (wave gauge position):

  η(x, t) = Σ A·cos(ωt − kx + φ)

  They come from the reconstructed wave elevation from handled CFD case (`_wave_recon.csv`) or directly from the genertaed synthetic wave.
- **Wetted surface** is always determined using the true wave: the measured η(t) for flat terms, the recomposed wave with full component for `_x` terms. 
- **Dynamic pressure** is determined using the `n_wave_components` largest components of the reconstructed wave.
- **Wheeler stretching** in every dynamic pressure: the decay is e^{k(z−η)}, measured from the actual surface. The dynamic pressure equals ρgη at the surface and never grows above it, and static A + dynamic is exactly 0 at the waterline.

### `restoring`

Static pressure, gravity included.

| Option | Free surface over the body | Pressure | Method | Wave components | Interpolation key | Column |
|---|---|---|---|---|---|---|
| `"linear"` | — (mean surface) | linearised: F = −K·x | analytic | no | — | `fhs_lin` |
| `"nonlinear"` | η = 0 (still water) | F = ρg·V_sub(x) − mg | analytic (spherical cap) | no | — | `fhs_nl` |
| `"nonlinear_eta"` | flat η(t), measured | F = ρg·V_sub(x, η) − mg | analytic | no | `eta_hs` | `fhs_nl_eta` |
| `"nonlinear_eta_z0"` | flat η(t), measured | F = ρg·(V_sub − η·A_WP) − mg, from divergence theorem with p(z=0)=0 | analytic | no | `eta_hs` | `fhs_nl_eta_z0` |
| `"nonlinear_eta_x"` | η(x, t), recomposed | p = ρg·(η(x_c, t) − z) corresponds to p(z=η)=0| panels | full set (surface) | — | `fhs_nl_eta_x` |
| `"nonlinear_eta_z0_x"` | η(x, t), recomposed | p = −ρg·z corresponds to p(z=0)=0| panels | full set (surface) | — | `fhs_nl_eta_z0_x` |

V_sub: submerged volume below the free surface. A_WP: waterplane area at the free-surface height. K = ρg·πr².

### `radiation`

| Option | Formula | Method | Columns |
|---|---|---|---|
| `"state_space"` | F = −(Cr·z + Dr·ẋ), matrices from `HydroSphere`, added mass `ma_inf` folded into the left-hand side (m + ma_inf)·ẍ | state space, radiation states z integrated with the body | `fr_damp` (damping/memory part), `fr_lin` = `fr_damp` − ma_inf·ẍ (total, output only) |

### `excitation`

Dynamic pressure only. The static part is the `restoring` term.

| Option | Free surface (mask + Wheeler) | Dynamic pressure | Method | Parameters | Interpolation key | Column |
|---|---|---|---|---|---|---|
| `"linear_conv"` | — (mean surface, linear BEM) | linear excitation (FK + diffraction): fe = IRF ∗ η | convolution, IRF from `HydroSphere` | — | `fk` | `fe_lin` |
| `"fk_nonlinear"` | flat η(t), measured | ρg·Σ A·e^{k(z−η)}·cos(ωt + φ) | panels | `n_wave_components` | `fk` | `f_fk_nl` |
| `"fk_nonlinear_x"` | η(x, t), recomposed | ρg·Σ A·e^{k(z−η)}·cos(ωt − kx + φ) | panels | `n_wave_components` | — | `f_fk_nl_x` |

`n_wave_components`: Number of largest-amplitude wave components used for the dynamic pressure. Lever on computation time

### `pressure_field`

Full incident pressure (static (p(z=0)=0) + dynamic) integrated in **one panel pass**, as in Giorgi's NLFK. The static and dynamic parts are still saved as two separate columns. The static column includes gravity, so no `restoring` term is needed with it.

| Option | Free surface | Pressure | Method | Parameters | Interpolation key | Columns |
|---|---|---|---|---|---|---|
| `"airy"` | flat η(t), measured | −ρg·z + ρg·Σ A·e^{k(z−η)}·cos(ωt + φ) | panels | `n_wave_components` | `fk` | `fhs_nl_eta_z0` + `f_fk_nl` |
| `"airy_x"` | η(x, t), recomposed | −ρg·z + ρg·Σ A·e^{k(z−η)}·cos(ωt − kx + φ) | panels | `n_wave_components` | — | `fhs_nl_eta_z0_x` + `f_fk_nl_x` |

`airy_x` gives exactly `nonlinear_eta_z0_x` + `fk_nonlinear_x`, in one loop instead of two. `airy` differs from `nonlinear_eta_z0` + `fk_nonlinear` only by the panel error of the static part (analytic in `nonlinear_eta_z0`).

`n_wave_components`: Number of largest-amplitude wave components used for the dynamic pressure. Lever on computation time

### `drag`

| Option | Formula | Requires | Column |
|---|---|---|---|
| `"viscous"` | F = −c_v·\|ẋ\|·ẋ (Morison-type) | `identified.c_v` (from `run_identify`, scheme `viscous_drag`) | `f_visc` |

---

## Notes

**Time margins** — `t_warmup` and `t_causal` are derived automatically from the BEM IRF data of each loaded model and are **not** JSON inputs. The most conservative values across all models are applied uniformly to clip every simulation before metric computation, so all models are compared on the same window. The computation-time metric (`time_ratio`) uses the full simulated duration, margins included.
- radiation `state_space`: `t_warmup` ≥ 30 s;
- `linear_conv`, `fk_nonlinear*`, `pressure_field`: IRF margins (`t_warmup` = t_irf end, `t_causal` = |t_irf start|).

**Panel mesh accuracy.** The panel static force differs slightly from the exact sphere, so a panel model floats at a slightly shifted equilibrium. `HydroSphere.make_mesh()` stores this **equilibrium offset** [m] in `panels["equilibrium_offset"]`, in the pickle. Static A alone on panels (`nonlinear_eta_z0_x`) is the most mesh-sensitive term, because its pressure at the waterline (−ρgη) is not zero; `pressure_field` terms are less sensitive. A mesh finer than 20×20 is recommended for panel hydrostatics.

The nonlinear FK terms contain no diffraction (a diffraction category will be added).








