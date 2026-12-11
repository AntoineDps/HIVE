# Metric

Metrics computed by [run_metric](run_metric.md) for every model against the reference (CFD case or reference model), per case.

## Comparison grid

The scalar metrics are computed on the coarser of the model and reference time grids, within the valid window and the span of both runs. On nested grids (e.g. dt 0.2 vs 0.01) the finer run is then sampled exactly, without interpolation error. The cross-correlation and phase curves stay on the reference grid.

---

## Scalar metrics

Saved per case to `metric/scalar_<group>.csv`: one row per model, plus a first row `reference` that holds only the statistics of the reference power and PTO force, for comparison.

`{tag}` is `x` (displacement, m) or `xdot` (velocity, m/s). `{side}` is `crest` or `trough` (see [Peak metrics](#peak-metrics)). `{stat}` is `mean`, `std`, `min` or `max`. Std within a sea state are population std (over the samples or peaks of the case).

| Group | Metric key | Definition | Unit | Count |
|---|---|---|---|---|
| Fit | `rmse_{tag}` | \(\sqrt{\overline{(y_{sim} - y_{ref})^2}}\) | signal unit | 2 |
| | `nrmse_true_{tag}` | `RMSE / RMS(y_ref)` | — | 2 |
| | `nrmse_rge_{tag}` | `RMSE / (max − min)(y_ref)` | — | 2 |
| Offset | `offset_{tag}` | `mean(y_sim − y_ref)`: signed bias | signal unit | 2 |
| Peaks, absolute | `peak_{side}_error_{stat}_{tag}` | statistics of the per-peak errors \(e_i = p_{sim,i} - p_{ref,i}\) | signal unit | 4 × 2 × 2 = 16 |
| Peaks, relative | `peak_{side}_rel_error_{stat}_{tag}` | the absolute statistic divided by the mean reference peak \(\overline{p_{ref}}\) of the case | — | 16 |
| Phase, Hilbert | `phase_mean_deg_{tag}` | circular mean of the instantaneous phase difference, + = model lags | deg | 2 |
| | `phase_std_deg_{tag}` | circular std of the instantaneous phase difference | deg | 2 |
| Phase, cross-correlation | `phase_lag_s_{tag}` | one time shift for the whole record: the lag where the normalised cross-correlation of model and reference is highest, + = model lags | s | 2 |
| | `corr_peak_{tag}` | the value of that highest point of the correlation curve (−1 to 1); "peak" of the correlation curve, not a wave peak | — | 2 |
| Power | `rel_error_mean_Pabs` | `(mean P_sim − mean P_ref) / |mean P_ref|`, signed: + = over-prediction. `Pabs` \(= -f_{pto}\,\dot x = P_d + P_s\) of each run, signed means | — | 1 |
| | `Pabs_{stat}` | statistics of the absorbed power signal itself (model; and the `reference` row) | W | 4 |
| PTO force | `fpto_{stat}` | statistics of the PTO force signal itself (model; and the `reference` row) | N | 4 |
| Cost | `time_ratio` | `physical_duration / wall_clock_time`: solver speed relative to real time | — | 1 |

58 metrics per model and sea state. Min and max are not given for the phase: they are not defined for a circular quantity.

The signal statistics (`Pabs_{stat}`, `fpto_{stat}`) use each run's own samples in the valid window; the errors use the comparison grid. There is no relative error on the mean PTO force: the mean force is close to zero (about 8 % of its std in test 0), so such a ratio would be unstable. There are no peak metrics for the power and the force.

---

## Peak metrics

Peaks are compared one by one. The reference signal is split into cycles between the zero up-crossings of \(y_{ref} - \bar{y}_{ref}\). In each cycle window, for the reference and for each model (each about its own mean, so the pairs compare peak heights, not offsets):

- **crest**: \(\max(y - \bar{y})\)
- **trough**: \(-\min(y - \bar{y})\) (positive magnitude)

Cycle \(i\) gives one pair per side and one error \(e_i = p_{sim,i} - p_{ref,i}\): a vector of per-peak errors per case, saved in `peaks_<group>.csv`. The scalars are the mean, std, min and max of \(e_i\) (absolute, in the signal unit), and the same four divided by the mean reference peak height \(\overline{p_{ref}}\) of the case (relative). All models use the same reference cycles (computed on the reference grid).

The relative statistics use one scale per record, as NRMSE does: dividing each error by its own peak \(p_{ref,i}\) would make the small ripples of irregular seas explode. The relative mean is the relative bias of the peak heights.

The model peak is assumed to stay in the reference cycle window, i.e. a phase lag small against the period (check `phase_lag_s`).

The identified peaks are drawn on the x time series of the `states` plot (crest ▲, trough ▼; reference black, models in their line colour; reference cycles shaded alternately in light blue), to check the pairing.

Crest and trough are separate because the response is asymmetric for nonlinear models (sphere restoring force, reactive PTO).

---

## Plotted metrics

Always plotted by [run_metric](run_metric.md#plots):

| Plot | Content |
|---|---|
| `metric_scalar` | bars per sea state and model, for the scalar metrics below |
| `metric_stat` | statistics **across sea states** per model (as in `model_stats.csv`): mean, ±std, min/max |
| `metric_grid_<metric>` | Te × Hs map per scalar metric, one subplot per model (only with 2 or more cases) |
| `metric_stat_case` | statistics of the per-peak errors **within each case**: one subplot per vector (x and ẋ, crest and trough, absolute and relative), cases on the x axis, per model: mean, ±std, min/max |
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

One report per `run_metric` run, built from the same results as the CSVs (`source/classes/MetricReport.py`). It is a LaTeX document: Python writes `metric/report/report.tex` and its figures as vector PDF (`metric/report/figures/fig_NN.pdf`, matplotlib at the text width, STIX font), then `pdflatex` compiles it (2 to 3 runs, for the contents and page numbers) and the result is copied to `metric/report.pdf`. A4 portrait, STIX Two font, running header, page numbers, numbered sections, figures and tables with captions; long tables continue over pages. The model runs are numbered as in Table 1.

**Requires a LaTeX distribution** (MiKTeX or TeX Live, `pdflatex` on the PATH, packages: stix2, geometry, booktabs, longtable, xcolor, placeins, enumitem, caption, fancyhdr, lastpage, hyperref). Without `pdflatex`, or when the compilation fails, only `report/report.tex` and the figures are written and a warning names the LaTeX log; the CSVs and plots are not affected. The `.tex` can be edited and compiled by hand.

- **Cover**: validated case, metric config, reference, number of sea states and models, date, git commit of the code ("+ local changes" when the code differs from the commit), contents with page numbers.
- **1 Setup**: what is compared and how (window), table of model runs with their number and color (used in every figure and table), table of sea states (Hs, Te, PTO coefficients); figure of the sea states: Te × Hs plane colored by the steepness Hs/(g Te²), and the wave theory diagram after Le Méhauté (1976) (h/(g Te²) vs Hs/(g Te²), indicative for irregular waves; deep water placed at the right edge). Both panels are drawn by `source/function/sea_state_plot.py`.
- **2 Summary**: main metrics per model (mean ± std over the sea states, best highlighted). Diverged runs (column `t_diverged`, see [run_validate](run_validate.md)) are listed with their sea state and divergence time; they have no metric (scalars `diverged` = 1 and `t_diverged` only, NaN elsewhere) and the means are over the other sea states. Runs without valid metrics for another reason (NaN in the window) are named too.
- **3 Across sea states**: main metrics over the sea states per model; Te × Hs maps of NRMSE_true x, the mean power error, the Hilbert phase of x and the relative crest error of x (signed metrics on a scale centred on 0). With one sea state, a one-line note.
- **4 Across models**: per sea state, the main metrics of each model and their mean ± std over the models (figure and table, as `case_stats.csv`).
- **5 Time series**, one subsection per sea state: x and ẋ over the valid window and a zoom with the paired peaks (reference cycles shaded); Welch spectra of x and ẋ; absorbed power (valid window and zoom).
- **6 Hydrodynamic force**, one subsection per sea state with `F_hyd` in the data: table of the mean and std of the total fluid force `F_hyd` and of its parts; figure of the wave elevation η at the buoy (input of the excitation, the same for every run: a check), `F_hyd` (reference and models, valid window and zoom), its hydrostatic part `F_hyd − (F_exc + F_rad + F_drag)` (= `F_static + mg`) and its hydrodynamic part `F_exc + F_rad + F_drag` (models only: the CFD gives the total).
- **7 Phase and lag**, one subsection per sea state: table of the phase metrics (cross-correlation lag and peak, Hilbert circular mean and std, x and ẋ); cross-correlation curves; Hilbert phase roses with their circular mean.
- **8 Peak errors**: statistics of the per-peak errors within each sea state, absolute and relative.
- **Appendix A**: the table of all scalar metrics per sea state, with the reference column (power and force statistics).
- **Appendix B**: every metric, grouped as in the table above, with the aggregated files and the other outputs.
- **Appendix C**: the inputs, verbatim: metric config, validation config and each model definition (`model.json`), as copied in the validated case folder (lines longer than 95 characters are wrapped).

Relative errors (`*rel_error*`) are shown in % in the report; the CSVs keep fractions. The contents list the sections only.
Sections follow on without page breaks (only the title page stands alone). Tables up to 25 rows are floats; longer ones continue over pages.

Main metrics: NRMSE_true and NRMSE_rge (÷ RMS and ÷ range of the reference) of x and ẋ, RMSE x, offset x, crest and trough relative errors of x, Hilbert phase of x, correlation peak of x, mean power error, time ratio.

---

## Statistical summaries (`model_stats.csv`, `case_stats.csv`)

After all cases are computed, every scalar metric above is aggregated twice:

| File | Rows | Statistics of each metric over |
|---|---|---|
| `metric/model_stats.csv` | reference and models | the cases: how a model performs over the sea states (the reference row: its power and force statistics) |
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

**`nrmse_rge` vs `nrmse_true`**: the plots use the true-normalised NRMSE (RMS of the reference), less sensitive to the case than the range (a single extreme sets the range). It is large only when the reference RMS is small, which does not happen for x and ẋ here. NRMSE does not explode on small values: it divides one record-wide error by one record-wide scale.

**`time_ratio`**: values > 1 mean the solver runs faster than real time. Read from the `time_ratio` column written by `run_validate`.

**`phase_lag_s` / `corr_peak`**: computed from normalised cross-correlation over the full clipped window. Phase lag is positive when the model lags the reference.

**`phase_mean_deg` / `phase_std_deg`**: instantaneous phase difference \(\Delta\varphi = \varphi_{ref} - \varphi_{sim}\) from the Hilbert transform, wrapped to (−180°, 180°]; positive when the model lags, as `phase_lag_s` (a lag \(\tau\) at period \(T\) gives \(360\,\tau/T\) degrees). Averaged with circular statistics: mean \(= \arg \overline{e^{i\Delta\varphi}}\), std \(= \sqrt{-2 \ln R}\) with \(R = |\overline{e^{i\Delta\varphi}}|\), so a single 360° jump (where the wave envelope is near zero) does not bias them. The first and last 2 reference periods (mean zero up-crossing period, `PHASE_EDGE_PERIODS`) are discarded: the Hilbert transform uses the whole record, and its phase is wrong near the ends (up to tens of degrees in the first period). Meaningful mainly for near-monochromatic signals (regular waves); for irregular seas the spread is large by nature.

