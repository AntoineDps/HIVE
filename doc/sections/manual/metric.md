# Metric

Metrics computed by [run_metric](run_metric.md) for every model against the reference (CFD case or reference model), per case.

## Scalar metrics

The scalar metrics are computed on the coarser of the model and reference time grids, within the valid window and the span of both runs. On nested grids (e.g. dt 0.2 vs 0.01) the finer run is then sampled exactly, without interpolation error. The cross-correlation and phase curves stay on the reference grid.

`{tag}` is one of `x`, `xdot`, `f_pto`, `P_abs` unless noted. `f_pto` is the `fpto` column and `P_abs` the `Pabs` column of each run (each run with its own PTO).

| Metric key | Applies to | Formula / Definition | Unit |
|---|---|---|---|
| `nrmse_range_{tag}` | x, xdot, f_pto, P_abs | NRMSE normalised by signal range: `RMSE / (max−min)` of reference | — |
| `nrmse_true_{tag}` | x, xdot, f_pto, P_abs | NRMSE normalised by RMS of reference: `RMSE / RMS(ref)` | — |
| `rel_error_mean_P_abs` | P_abs | `(mean(P_sim) − mean(P_ref)) / |mean(P_ref)|` (signed means: `Pabs = Pd + Ps` can be negative) | — |
| `error_min_{tag}` | f_pto, P_abs | `min(sim) − min(ref)` | same as signal |
| `error_max_{tag}` | f_pto, P_abs | `max(sim) − max(ref)` | same as signal |
| `peak_error_{tag}` | x, xdot, f_pto, P_abs | Mean positive-peak value of sim minus mean positive-peak value of ref | same as signal |
| `dist_mean_error_{tag}` | x, xdot, f_pto, P_abs | `mean(sim − ref)` — signed bias | same as signal |
| `dist_mae_{tag}` | x, xdot, f_pto, P_abs | `mean(|sim − ref|)` — mean absolute error | same as signal |
| `dist_std_{tag}` | x, xdot, f_pto, P_abs | `std(sim − ref)` — error standard deviation | same as signal |
| `dist_var_{tag}` | x, xdot, f_pto, P_abs | `var(sim − ref)` — error variance | same as signal² |
| `phase_lag_s_{tag}` | x, xdot | Lag [s] at peak of cross-correlation between sim and ref | s |
| `corr_peak_{tag}` | x, xdot | Peak cross-correlation coefficient (−1 to 1) | — |
| `phase_mean_deg_{tag}` | x, xdot | Mean instantaneous phase difference (Hilbert-based) | deg |
| `phase_std_deg_{tag}` | x, xdot | Std of instantaneous phase difference | deg |
| `time_ratio` | — | `physical_duration / wall_clock_time` — solver speed relative to real time | — |

Saved per case to `metric/scalar_<group>.csv`, rows = models.

---

## Default metric set

Plotted with `"metrics": true` in `plot_options`:

```
nrmse_range_x
nrmse_range_xdot
nrmse_range_f_pto
nrmse_range_P_abs
rel_error_mean_P_abs
time_ratio
```

---

## Statistical summary (`model_stats.csv`)

After all cases are computed, every scalar metric above is aggregated across cases per model. Four summary columns are written for each metric key:

| Suffix | Definition |
|---|---|
| `{metric}_mean` | Mean across cases |
| `{metric}_std` | Standard deviation across cases |
| `{metric}_min` | Minimum across cases |
| `{metric}_max` | Maximum across cases |

Example columns: `nrmse_range_x_mean`, `nrmse_range_x_std`, `rel_error_mean_P_abs_mean`, `time_ratio_mean`, …

Rows = models. Saved to `metric/model_stats.csv`.

---

## 1D outputs per case

These are not scalar metrics but are saved alongside them for plotting.

| File | Columns | Description |
|---|---|---|
| `cross_corr_<group>.csv` | `lag_s`, `ref_x`, `ref_xdot`, `{model}_x`, `{model}_xdot` | Normalised cross-correlation vs lag for each model |
| `inst_phase_<group>.csv` | `t`, `{model}_x_deg`, `{model}_xdot_deg` | Instantaneous phase difference [deg] vs time |

---

## Notes

**`nrmse_range` vs `nrmse_true`**: range-normalised NRMSE is the default because it is bounded and insensitive to DC offset. True-normalised collapses when the reference RMS is small (near-zero mean signals) — avoid it for `P_abs`.

**`time_ratio`**: values > 1 mean the solver runs faster than real time. Read from the `time_ratio` column written by `run_validate`.

**`peak_error`**: uses `scipy.find_peaks` on the raw (un-smoothed) signal. Unreliable for irregular wave cases with many small peaks — treat as indicative only.

**`phase_lag_s` / `corr_peak`**: computed from normalised cross-correlation over the full clipped window. Phase lag is positive when the model leads the reference.

**`phase_mean_deg` / `phase_std_deg`**: Hilbert-transform-based instantaneous phase difference. Meaningful only for near-monochromatic signals (regular waves); interpret with caution for irregular seas.

!! structure !! nrmse_true !! peak error find peaks !! plot not default metric?
