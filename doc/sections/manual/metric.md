# Metric

Metrics computed by [run_metric](run_metric.md) for every model against the reference (CFD case or reference model), per case.

## Comparison grid

The scalar metrics are computed on the coarser of the model and reference time grids, within the valid window and the span of both runs. On nested grids (e.g. dt 0.2 vs 0.01) the finer run is then sampled exactly, without interpolation error. The cross-correlation and phase curves stay on the reference grid.

---

## Scalar metrics

`{tag}` is one of `x`, `xdot`, `fpto`, `Pabs` unless noted. `fpto` is the PTO force column and `Pabs` the absorbed power column \(P_{abs} = -f_{pto}\,\dot x = P_d + P_s\) of each run (each run with its own PTO).

| Metric key | Applies to | Formula / Definition | Unit |
|---|---|---|---|
| `nrmse_range_{tag}` | x, xdot, fpto, Pabs | NRMSE normalised by signal range: `RMSE / (max−min)` of reference | — |
| `nrmse_true_{tag}` | x, xdot, fpto, Pabs | NRMSE normalised by RMS of reference: `RMSE / RMS(ref)` | — |
| `rel_error_mean_Pabs` | Pabs | `(mean(P_sim) − mean(P_ref)) / |mean(P_ref)|` (signed means: `Pabs = Pd + Ps` can be negative) | — |
| `error_min_{tag}` | fpto, Pabs | `min(sim) − min(ref)` | same as signal |
| `error_max_{tag}` | fpto, Pabs | `max(sim) − max(ref)` | same as signal |
| `dist_mean_error_{tag}` | x, xdot, fpto, Pabs | `mean(sim − ref)` — signed bias | same as signal |
| `dist_mae_{tag}` | x, xdot, fpto, Pabs | `mean(|sim − ref|)` — mean absolute error | same as signal |
| `dist_std_{tag}` | x, xdot, fpto, Pabs | `std(sim − ref)` — error standard deviation | same as signal |
| `dist_var_{tag}` | x, xdot, fpto, Pabs | `var(sim − ref)` — error variance | same as signal² |
| `dist_min_error_{tag}`, `dist_max_error_{tag}` | x, xdot, fpto, Pabs | `min(sim − ref)`, `max(sim − ref)` — range of the error | same as signal |
| `phase_lag_s_{tag}` | x, xdot | Lag [s] at peak of cross-correlation between sim and ref, positive = model lags | s |
| `corr_peak_{tag}` | x, xdot | Peak cross-correlation coefficient (−1 to 1) | — |
| `phase_mean_deg_{tag}` | x, xdot | Circular mean of the instantaneous phase difference (Hilbert-based), positive = model lags | deg |
| `phase_std_deg_{tag}` | x, xdot | Circular std of the instantaneous phase difference | deg |
| `peak_{side}_error_mean_{tag}` | crest, trough: x, xdot, fpto | mean of the per-peak errors \(e_i = p_{sim,i} - p_{ref,i}\) — peak bias (see [Peak metrics](#peak-metrics)) | same as signal |
| `peak_{side}_error_std_{tag}` | same | std of \(e_i\) | same as signal |
| `peak_{side}_error_var_{tag}` | same | var of \(e_i\) | same as signal² |
| `peak_{side}_error_min_{tag}`, `peak_{side}_error_max_{tag}` | same | min and max of \(e_i\) | same as signal |
| `nrmse_peak_true_{side}_{tag}` | same | \(\sqrt{\overline{e_i^2}} / \sqrt{\overline{p_{ref,i}^2}}\) — peak NRMSE, normalised like `nrmse_true` | — |
| `time_ratio` | — | `physical_duration / wall_clock_time` — solver speed relative to real time | — |

Saved per case to `metric/scalar_<group>.csv`, rows = models.

---

## Peak metrics

Peaks are compared one by one. The reference signal is split into cycles between the zero up-crossings of \(y_{ref} - \bar{y}_{ref}\). In each cycle window, for the reference and for each model (each about its own mean, so the pairs compare peak heights, not offsets):

- **crest**: \(\max(y - \bar{y})\)
- **trough**: \(-\min(y - \bar{y})\) (positive magnitude)

Cycle \(i\) gives one pair per side and one error \(e_i = p_{sim,i} - p_{ref,i}\): a vector of per-peak errors per case, saved in `peaks_<group>.csv`. The scalars are its mean, std and variance, and the dimensionless `nrmse_peak_true`, where large peaks weigh more (no threshold needed for the small ripples of irregular seas). All models use the same reference cycles (computed on the reference grid).

The model peak is assumed to stay in the reference cycle window, i.e. a phase lag small against the period (check `phase_lag_s`).

The identified peaks are drawn on the x time series of the `states` plot (crest ▲, trough ▼; reference black, models in their line colour; reference cycle boundaries dotted), to check the pairing.

Crest and trough are separate because the response is asymmetric for nonlinear models (sphere restoring force, reactive PTO).

---

## Plotted metrics

Plotted with `"metrics": true` in `plot_options`:

| Plot | Content |
|---|---|
| `metric_scalar` | bars per sea state and model, for the scalar metrics below |
| `metric_stat` | statistics **across sea states** per model (as in `model_stats.csv`): mean, ±std, min/max |
| `metric_grid_<metric>` | Te × Hs map per scalar metric, one subplot per model |
| `metric_stat_case` | statistics of the error vectors **within each case**: one subplot per vector (point-by-point error of x and ẋ, per-peak error of x and ẋ crest and trough), cases on the x axis, per model: mean, ±std, min/max, in physical units |
| `metric_cross_corr` | cross-correlation vs lag per case |
| `metric_phase_rose` | phase lag rose |
| `metric_spectrum` | Welch spectra of x and ẋ per case (see [Spectra](#spectra)) |

Scalar metrics plotted (fixed):

```
nrmse_true_x
nrmse_true_xdot
nrmse_true_fpto
nrmse_true_Pabs
rel_error_mean_Pabs
time_ratio
nrmse_peak_true_crest_x      nrmse_peak_true_trough_x
nrmse_peak_true_crest_xdot   nrmse_peak_true_trough_xdot
nrmse_peak_true_crest_fpto  nrmse_peak_true_trough_fpto
```

The other metrics are in the CSVs only.

---

## Statistical summary (`model_stats.csv`)

After all cases are computed, every scalar metric above is aggregated across cases per model. Four summary columns are written for each metric key:

| Suffix | Definition |
|---|---|
| `{metric}_mean` | Mean across cases |
| `{metric}_std` | Standard deviation across cases |
| `{metric}_min` | Minimum across cases |
| `{metric}_max` | Maximum across cases |

Example columns: `nrmse_range_x_mean`, `nrmse_range_x_std`, `rel_error_mean_Pabs_mean`, `time_ratio_mean`, …

Rows = models. Saved to `metric/model_stats.csv`.

---

## 1D outputs per case

These are not scalar metrics but are saved alongside them for plotting.

| File | Columns | Description |
|---|---|---|
| `cross_corr_<group>.csv` | `lag_s`, `ref_x`, `ref_xdot`, `{model}_x`, `{model}_xdot` | Normalised cross-correlation vs lag for each model |
| `inst_phase_<group>.csv` | `t`, `{model}_x_deg`, `{model}_xdot_deg` | Instantaneous phase difference [deg] vs time, in (−180°, 180°], positive = model lags; empty (NaN) within 2 periods of each end |
| `peaks_<group>.csv` | `t`, `signal`, `side`, `ref_t`, `ref`, `{model}_t`, `{model}`, `{model}_error` | Paired peaks: one row per reference cycle peak — cycle start `t`, peak times `*_t`, peak heights, error |
| `spectrum_<group>.csv` | `w`, `ref_x`, `ref_xdot`, `{model}_x`, `{model}_xdot` | Welch power spectral density of x [m²·s/rad] and ẋ [m²/s/rad] vs ω [rad/s] |

### Spectra

Welch power spectral density of x and ẋ for the reference and each model, on the reference time grid and valid window: Hann window, segments of 200 s (`WELCH_SEGMENT_S`, the whole record when shorter), 50 % overlap, frequency resolution \(2\pi / 200\) ≈ 0.031 rad/s. One-sided density on angular frequency. Data and plot only, no scalar metric. Plot `metric_spectrum`: one row per case, x and ẋ, reference in black, linear scale, up to 4 times the reference peak frequency.

---

## Notes

**`nrmse_range` vs `nrmse_true`**: the plots use the true-normalised NRMSE (RMS of the reference), less sensitive to the case than the range (a single extreme sets the range). It is large only when the reference RMS is small, which does not happen for x, ẋ, `fpto` and `Pabs` here.

**`time_ratio`**: values > 1 mean the solver runs faster than real time. Read from the `time_ratio` column written by `run_validate`.

**`phase_lag_s` / `corr_peak`**: computed from normalised cross-correlation over the full clipped window. Phase lag is positive when the model lags the reference.

**`phase_mean_deg` / `phase_std_deg`**: instantaneous phase difference \(\Delta\varphi = \varphi_{ref} - \varphi_{sim}\) from the Hilbert transform, wrapped to (−180°, 180°]; positive when the model lags, as `phase_lag_s` (a lag \(\tau\) at period \(T\) gives \(360\,\tau/T\) degrees). Averaged with circular statistics: mean \(= \arg \overline{e^{i\Delta\varphi}}\), std \(= \sqrt{-2 \ln R}\) with \(R = |\overline{e^{i\Delta\varphi}}|\), so a single 360° jump (where the wave envelope is near zero) does not bias them. The first and last 2 reference periods (mean zero up-crossing period, `PHASE_EDGE_PERIODS`) are discarded: the Hilbert transform uses the whole record, and its phase is wrong near the ends (up to tens of degrees in the first period). Meaningful mainly for near-monochromatic signals (regular waves); for irregular seas the spread is large by nature.

