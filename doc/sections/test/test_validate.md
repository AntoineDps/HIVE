# Model comparison test set

Copy the three folders into the project (same structure):

- `models/test_*/model.json`: the test models
- `inputs/validate_case/test_validate_*.json`: run with `python -m script.run_validate --case <file>`
- `inputs/metric_case/metric_test_validate_*.json`: run with `python -m script.run_metric --case <file>`

## Before running

1. **Mesh:** regenerate `models/bem/r5.pkl` with `run_makeHydroSphere` (mesh on). This stores the equilibrium offset, and the panel terms need the mesh. A mesh finer than 20×20 (e.g. 40×40) is recommended for panel hydrostatics.
2. **Wave components:** rerun `run_handle_data` on `example_cases`, so the case has `_wave_recon.csv`.
3. **Runtime:** linear models take seconds; panel models (`_x`, `nlfk`) take about 1–2 min per CFD case with a 40×40 mesh and 100 components, more with `test_nlfk_x_all`.

## Models

| Model | restoring | excitation | pressure_field | Purpose |
|---|---|---|---|---|
| `test_lin` | `linear` | `linear_conv` | — | Linear reference |
| `test_nl_still` | `nonlinear` | `linear_conv` | — | Nonlinear hydrostatics, still water (η = 0) |
| `test_nlr` | `nonlinear_eta_z0` | `linear_conv` | — | Giorgi NLR, flat η(t), analytic |
| `test_nlr_x` | `nonlinear_eta_z0_x` | `linear_conv` | — | Giorgi NLR, η(x, t), panels |
| `test_old_nl_eta_lin` | `nonlinear_eta` | `linear_conv` | — | Old combination, double counts ρgη (reference only) |
| `test_longwave` | `nonlinear_eta` | — | — | Long-wave model: Archimedes under flat η(t) |
| `test_longwave_x` | `nonlinear_eta_x` | — | — | Long-wave model, η(x, t), panels |
| `test_nlfk` | — | — | `airy` (100 comp.) | Giorgi NLFK, flat η(t) |
| `test_nlfk_x` | — | — | `airy_x` (100 comp.) | Giorgi NLFK, η(x, t) |
| `test_nlfk_split` | `nonlinear_eta_z0` | `fk_nonlinear` (100) | — | NLFK flat as two terms (analytic static) |
| `test_nlfk_x_split` | `nonlinear_eta_z0_x` | `fk_nonlinear_x` (100) | — | NLFK x as two terms |
| `test_nlfk_x_n20` / `_n50` / `_all` | — | — | `airy_x` (20 / 50 / all) | Number of wave components |

All models use `radiation: state_space`. No diffraction term yet: the nonlinear FK models (`nlfk*`) miss the diffraction force, while `linear_conv` includes it (linear). Viscous drag is not included because it needs an identified `c_v`; add your identified models to the lists if needed.

## Validate cases and what to look at

| Case | Waves | Models | What to check |
|---|---|---|---|
| `test_validate_hydrostatic` | CFD `example_cases` | lin, nl_still, nlr, nlr_x, old_nl_eta_lin, longwave, longwave_x | Effect of the static treatment with the same linear excitation. `nlr` ≈ `nl_still` ≈ `lin` at first order. `old_nl_eta_lin` overestimates the response (double counting). `longwave` vs `lin`: the long-wave approximation |
| `test_validate_nlfk` | CFD | lin, nlr, nlfk, nlfk_x, nlfk_split, nlfk_x_split | Linear vs NLR vs NLFK. Regression: `nlfk_x` and `nlfk_x_split` must be **identical**. `nlfk` vs `nlfk_split`: difference = panel error of the static part. Effect of η(x) (flat vs `_x`). Missing diffraction in NLFK |
| `test_validate_ncomp` | CFD | nlfk_x with 20 / 50 / 100 / all | Convergence with the number of components, and `time_ratio` cost |
| `test_validate_synthetic` | synthetic regular (T = 7 s, H = 3 m) and irregular (JONSWAP, γ = 3.3) | lin, nlr, nlr_x, nlfk, nlfk_x | Model-to-model comparison without CFD reference (metrics need a reference, so only timeseries/force plots are meaningful) |
| `test_validate_interp` | CFD | nlr, nlfk × 3 solvers | Interpolation on/off (`fk`, `eta_hs`) and RK4 vs RK2 |

Useful force columns to overlay (in `forces` plots or `variable`): `fhs_*` (static), `f_fk_nl*` (dynamic), `fe_lin`, `fr_lin`.

## Known behaviour: divergence with a negative PTO stiffness

The CFD cases use a **negative PTO stiffness** (`k = -430 kN/m`). With nonlinear hydrostatics, once the buoy is fully submerged or fully out of the water (|x − η| > r), the static force saturates and the **hydrostatic stiffness drops to zero**. The negative PTO spring is then the only stiffness left and pulls the body away without bound, so the simulation diverges. The linear model cannot show this, because −K·x never saturates.

In the test runs on synthetic data, `test_nlfk` and `test_nlfk_split` diverged on case `Hs3p0` after the buoy reached x ≈ −5 m; `test_nlfk_x` reached −5.7 m and recovered. If it happens with real data, the run is physically unstable rather than buggy. `run_validate` has no early-stop guard yet (Pi_gain uses |x − η| > r).
