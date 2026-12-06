# Metric

Metrics computed by [run_metric](run_metric.md) for every model against the reference (CFD case or reference model), per case.

## Comparison grid

The scalar metrics are computed on the coarser of the model and reference time grids, within the valid window and the span of both runs. On nested grids (e.g. dt 0.2 vs 0.01) the finer run is then sampled exactly, without interpolation error. The cross-correlation and phase curves stay on the reference grid.

---

## Scalar metrics

`{tag}` is `x` or `xdot` unless noted: the displacement and velocity of the body. `{side}` is `crest` or `trough` (see [Peak metrics](#peak-metrics)). `{stat}` is `mean`, `std`, `min` or `max`. All std are population std (over the samples or peaks of the case).

| Group | Metric key | Formula / Definition | Unit |
|---|---|---|---|
| Fit | `rmse_{tag}` | \(\sqrt{\overline{(y_{sim} - y_{ref})^2}}\) | same as signal |
| | `nrmse_range_{tag}` | `RMSE / (max−min)` of the reference | — |
| | `nrmse_true_{tag}` | `RMSE / RMS(ref)` | — |
| Point error | `dist_mean_error_{tag}` | `mean(sim − ref)`: signed bias (offset) | same as signal |
| | `dist_std_{tag}` | `std(sim − ref)` | same as signal |
| | `dist_min_error_{tag}`, `dist_max_error_{tag}` | `min(sim − ref)`, `max(sim − ref)` | same as signal |
| Peaks, absolute | `peak_{side}_error_{stat}_{tag}` | statistics of the per-peak errors \(e_i = p_{sim,i} - p_{ref,i}\) | same as signal |
| Peaks, relative | `peak_{side}_rel_error_{stat}_{tag}` | statistics of \(e_i / p_{ref,i}\) | — |
| Phase (Hilbert) | `phase_mean_deg_{tag}` | circular mean of the instantaneous phase difference, positive = model lags | deg |
| | `phase_std_deg_{tag}` | circular std of the instantaneous phase difference | deg |
| Phase (cross-correlation) | `phase_lag_s_{tag}` | lag at the peak of the cross-correlation of sim and ref, positive = model lags | s |
| | `corr_peak_{tag}` | peak cross-correlation coefficient (−1 to 1) | — |
| Power | `rel_error_mean_Pabs` | `(mean(P_sim) − mean(P_ref)) / |mean(P_ref)|`, signed: + = over-prediction. `Pabs` \(= -f_{pto}\,\dot x = P_d + P_s\) of each run, signed means (it can be negative) | — |
| Cost | `time_ratio` | `physical_duration / wall_clock_time`: solver speed relative to real time | — |

Min and max are not given for the phase: they are not defined for a circular quantity.

Saved per case to `metric/scalar_<group>.csv`, rows = models.

---

## Peak metrics

Peaks are compared one by one. The reference signal is split into cycles between the zero up-crossings of \(y_{ref} - \bar{y}_{ref}\). In each cycle window, for the reference and for each model (each about its own mean, so the pairs compare peak heights, not offsets):

- **crest**: \(\max(y - \bar{y})\)
- **trough**: \(-\min(y - \bar{y})\) (positive magnitude)

Cycle \(i\) gives one pair per side and one error \(e_i = p_{sim,i} - p_{ref,i}\): a vector of per-peak errors per case, saved in `peaks_<group>.csv`. The scalars are the mean, std, min and max of \(e_i\) (absolute, in the signal unit) and of \(e_i / p_{ref,i}\) (relative). All models use the same reference cycles (computed on the reference grid).

The relative error weighs every peak equally, so the small ripples of irregular seas (small \(p_{ref,i}\)) can give large relative errors, mostly visible in the relative min and max; the absolute statistics are not affected. Peaks with \(p_{ref,i} = 0\) are left out of the relative statistics.

The model peak is assumed to stay in the reference cycle window, i.e. a phase lag small against the period (check `phase_lag_s`).

The identified peaks are drawn on the x time series of the `states` plot (crest ▲, trough ▼; reference black, models in their line colour; reference cycle boundaries dotted), to check the pairing.

Crest and trough are separate because the response is asymmetric for nonlinear models (sphere restoring force, reactive PTO).

---

## Plotted metrics

Always plotted by [run_metric](run_metric.md#plots):

| Plot | Content |
|---|---|
| `metric_scalar` | bars per sea state and model, for the scalar metrics below |
| `metric_stat` | statistics **across sea states** per model (as in `model_stats.csv`): mean, ±std, min/max |
| `metric_grid_<metric>` | Te × Hs map per scalar metric, one subplot per model (only with 2 or more cases) |
| `metric_stat_case` | statistics of the error vectors **within each case**: one subplot per vector (point-by-point error of x and ẋ; per-peak error of x and ẋ, crest and trough, absolute and relative), cases on the x axis, per model: mean, ±std, min/max, in physical units |
| `metric_cross_corr` | cross-correlation vs lag per case |
| `metric_phase_rose` | phase lag rose |
| `metric_spectrum` | Welch spectra of x and ẋ per case (see [Spectra](#spectra)) |

Scalar metrics plotted (fixed):

```
nrmse_true_x                     nrmse_true_xdot
rel_error_mean_Pabs
peak_crest_rel_error_mean_x      peak_trough_rel_error_mean_x
peak_crest_rel_error_mean_xdot   peak_trough_rel_error_mean_xdot
phase_mean_deg_x                 phase_mean_deg_xdot
time_ratio
```

The other metrics are in the CSVs only.

---

## PDF report (`metric/report.pdf`)

One report per `run_metric` run, built from the same results as the CSVs and figures (`source/classes/MetricReport.py`, matplotlib `PdfPages`):

1. **Title page**: validated case, metric config, reference, cases, models, time window, date and git commit of the code (with "+ local changes" when the code differs from the commit).
2. **Summary per model**: mean ± std over the cases of the main metrics (NRMSE x and ẋ, RMSE x, offset x, crest and trough relative errors of x, Hilbert phase of x, correlation peak of x, mean power error, time ratio). Best model per column highlighted: smallest NRMSE / RMSE, closest to 0 for signed errors, largest correlation and time ratio.
3. **Summary per case**: the same metrics, mean ± std over the models.
4. **Across cases** (2 or more cases): statistics of the summary metrics over the cases, Te × Hs maps of NRMSE x, ẋ and the mean power error.
5. **Error statistics within each case**, cross-correlation and phase rose (all cases).
6. **Per case**: x over the valid window, a zoom on 6 reference periods with the paired peaks, Welch spectra of x and ẋ; then the table of all scalar metrics (best model per row highlighted).
7. **Appendix**: metric definitions.

The layout is a first version, to be refined on test runs.

---

## Statistical summaries (`model_stats.csv`, `case_stats.csv`)

After all cases are computed, every scalar metric above is aggregated twice:

| File | Rows | Statistics of each metric over |
|---|---|---|
| `metric/model_stats.csv` | models | the cases: how a model performs over the sea states |
| `metric/case_stats.csv` | cases | the models: how hard a sea state is for all models |

Two columns per metric key: `{metric}_mean` and `{metric}_std` (sample std, NaN for a single case or model). Example columns: `nrmse_true_x_mean`, `nrmse_true_x_std`, `rel_error_mean_Pabs_mean`, …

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

**`nrmse_range` vs `nrmse_true`**: the plots use the true-normalised NRMSE (RMS of the reference), less sensitive to the case than the range (a single extreme sets the range). It is large only when the reference RMS is small, which does not happen for x and ẋ here.

**`time_ratio`**: values > 1 mean the solver runs faster than real time. Read from the `time_ratio` column written by `run_validate`.

**`phase_lag_s` / `corr_peak`**: computed from normalised cross-correlation over the full clipped window. Phase lag is positive when the model lags the reference.

**`phase_mean_deg` / `phase_std_deg`**: instantaneous phase difference \(\Delta\varphi = \varphi_{ref} - \varphi_{sim}\) from the Hilbert transform, wrapped to (−180°, 180°]; positive when the model lags, as `phase_lag_s` (a lag \(\tau\) at period \(T\) gives \(360\,\tau/T\) degrees). Averaged with circular statistics: mean \(= \arg \overline{e^{i\Delta\varphi}}\), std \(= \sqrt{-2 \ln R}\) with \(R = |\overline{e^{i\Delta\varphi}}|\), so a single 360° jump (where the wave envelope is near zero) does not bias them. The first and last 2 reference periods (mean zero up-crossing period, `PHASE_EDGE_PERIODS`) are discarded: the Hilbert transform uses the whole record, and its phase is wrong near the ends (up to tens of degrees in the first period). Meaningful mainly for near-monochromatic signals (regular waves); for irregular seas the spread is large by nature.

