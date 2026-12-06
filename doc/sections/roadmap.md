# Roadmap & Known Gaps

This page tracks planned features, missing integrations, and known issues in HIVE.

---

## Priority

### 4. compute PI gains (need Bona)
### 8. Metric and plot option (add metric, documentation, how to choose metric, etc)
### 5. report

### 6. console print fix: last run not displayed, progression bar instead
### 5. read plot option, run_metric, etc
### 9. adapt code for multi wave gauge data (need Bona)

## Known bugs

Found in the code review of 12/2026, not fixed yet (kept on hold on purpose).

### `linear_si` scheme (`source/classes/Linear_si.py`, `vectfit.py`): never run end to end, not usable as is

Registered in `run_identify` but untested (no data, no input case). Known issues to solve before first use:

1. `save()` receives the output folder path but treats it as a name (`MODEL_DIR / output_name`) and writes a `Path` into the JSON: crash, truncated `model.json`.
2. The saved state-space drops the vector-fitting direct term `D` (set to 0), so the saved model is not the one selected by the error sweep. Same for the slope term `h` in `vectfit`.
3. `vectfit` solves its least squares in single precision (`complex64`).
4. The FFT frequency axis uses the solver `dt` instead of the CFD sampling `dt` (same for the N4SID continuous-time conversion).
5. The ETFE averages cases of different lengths over different frequency grids (crash or misaligned frequencies); `w_ref` comes from the last case.
6. The f2v delay `tau_f` and the direct terms are lost when cascading eta2f and f2v.
7. N4SID: the "best" order is simply the last of `order_list`; on failure a zero model is silently saved.
8. Vector-fitting failures are swallowed (debug log only); if all fail, `invres` crashes with an obscure error.

### `run_plot` (`script/run_plot.py`): on stand-by

Looks for runs in `out/validate_case/` instead of `out/validated_case/`, so it finds nothing. Not used at the moment.

### Metric plots (`source/classes/Metric.py`)

1. The `group` argument of the `metric_stat` / `metric_scalar` plots is never used: one global figure is made for all metrics instead of one per metric group.
2. With a single case, the standard deviation across cases is NaN (`model_stats.csv` `*_std`), so no ±std band is drawn in `metric_stat`.

### Model: `rho`, `g` not checked against the HydroSphere (`source/classes/Model.py`)

`Model.from_config` reads `rho` and `g` from `model.json` (`body`) but the mass from the HydroSphere pickle (computed with the pickle's `rho`). If they differ, the body is no longer in equilibrium at rest (restoring force ≠ 0 at x = 0). No effect today: every model and pickle uses 1025 and 9.81.

### Radiation state space not checked for passivity (`HydroSphere.fit_radiation_ss`)

The fit keeps the lowest stable order within tolerance, but does not check passivity: the fitted radiation damping \(\mathrm{Re}\,H_{fit}(i\omega)\) must be \(\geq 0\) at every frequency, otherwise the radiation term can feed energy to the body. Checked 12/2026 on every BEM pickle (order 4): **not passive**, minimum damping −213 N·s/m (`r5_m*`) and −17 N·s/m (`r5_wd45_m*`) at ω ≈ 6.8 rad/s, i.e. 0.2 % / 0.02 % of the peak damping (≈ 9.7·10⁴ N·s/m), far above the wave band. Expected effect on results: negligible, but not guaranteed for other bodies or fits.
`source/function/passify.py` (LMI passivity enforcement, Faedo et al. 2021; needs `cvxpy`) is unused and breaks on the 1-D `Br`, `Cr` stored by the HydroSphere.

Possible fixes: (1) in the order selection, keep the lowest order that is stable **and** passive (check \(\mathrm{Re}\,H_{fit} \geq 0\) on a dense frequency grid); (2) enforce passivity on the chosen fit with `passify.py` (reshape `Br`, `Cr` to 2-D) or by a constrained fit.

### `run_signals` (`script/run_signals.py`): signal 3 PTO not periodic

The signal 3 PTO multisine has its own frequency step (period 343.2 s) but is evaluated on the wave time vector (period 327.4 s): the record does not hold a whole number of PTO periods, so the PTO spectrum leaks between its lines (`tper_pto_3`, `t_pto_3` computed but unused). Matters for frequency-domain identification with signal 3.

---

## Pipeline gaps

### 1. merge system identification to run_identify pipeline. Plan on reference dataset type (specific signal) (need report)
### 2. merge SINDY to run_identify pipeline (need report)

---

## Technical matters

### 1. Wave prediction / forecast
### 2. No passivity enforcement
### 3. CWR larger than 1
### 4. Uncertainty quantification
