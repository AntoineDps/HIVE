# run_metric

Computes all metrics and makes all plots (time series and metrics) from a finished [run_validate](run_validate.md) output folder. No simulation is run: the simulated CSVs are reloaded.

---

## Run

### first run

```bash
python -m script.run_metric --case <name>.json
```

Config files `<name>.json` live in `inputs/metric_case/`. The outputs are written into the validated case folder `out/validated_case/<validated_case>/`.

### rerun options

When metric results already exist in that folder, the script prompts:

```
[1] erase and rerun (metrics + plots)
[2] load existing plots
[3] stop, do nothing
```

### what it does

1. Reads the copy of the `run_validate` config (models, wave sources, solvers) in `out/validated_case/<validated_case>/`, and the copies of the model definitions in its `models/` folder (the models as simulated, even if `source/models/` was edited since; `source/models/` is used, with a warning, only when a copy is missing)
2. Reloads the simulated time series of every `(wave, model, solver)` run and the CFD reference cases
3. Sets the metric reference: the CFD case, or the simulation of one model and solver
4. Computes all metrics on the valid time window (time margins as in `run_validate` for a CFD reference; model simulations are already clipped)
5. Saves the metric CSVs to `metric/`, the plots to `plots/`, and the PDF report `metric/report.pdf` (see [Metric](metric.md#pdf-report-metricreportpdf))

---

## Input JSON config

```json
{
  "validated_case": "test_4_dt",
  "variable": [],
  "reference": {"model": "lin_syn", "solver": "RK4 0.01 linlinlin"}
}
```

All fields are required, and unknown keys are errors.

| Field | Type | Description |
|---|---|---|
| `validated_case` | `string` | Name of the `run_validate` config (= output folder under `out/validated_case/`) |
| `variable` | `list` | Extra time series plots of named columns, for a given look. A sub-list overlays its columns on one figure, e.g. `[["fpto", "fhyd_cfd"], "x"]`. `[]` for none. See [Plots](#plots) |
| `reference` | `"cfd"` \| `dict` | Metric reference. `"cfd"`: the CFD case. `{"model": <model name>, "solver": "<method> <dt> <interp>"}`: the simulation of that model with that solver, written as in the run label (e.g. `"RK4 0.05 linlinlin"`); it is removed from the compared models |

The reference only affects the metrics: the time series plots always show the CFD (when it has a body) and all models.

A model reference is needed for synthetic waves (no CFD data) and for wave-only CFD cases (empty basin: no body motion). `"cfd"` with a wave-only case stops with an error.

### Plots

The standard plots are always made, with no switch; `variable` only adds plots. Every figure is saved to `plots/` (PNG, and a pickle to reopen it interactively) and closed: nothing is shown on screen. Rerun option `[2]` reopens the saved figures.

| Plot | Content |
|---|---|
| states (per case) | Time series of displacement \(x\) and velocity \(\dot{x}\) (and η, PTO force, power). The x figure also shows the identified peaks of the [peak metrics](metric.md#peak-metrics) |
| forces (per case) | Time series of the force role columns, with the CFD `fhyd_cfd` overlaid on `F_hyd` |
| variable (per case) | One time series plot per entry of `variable` |
| metrics (once) | Scalar and statistics of the plotted metrics, peak error spread, cross-correlation, phase rose, spectra, and the Te × Hs maps when there are 2 or more cases (see [Metric](metric.md#plotted-metrics)) |

---

## Output

```
out/validated_case/<validated_case>/
├── <name>.json           ← copy of the metric config used
├── metric.log            ← this script's log (appended)
├── metric/
│   ├── scalar_<group>.csv        ← scalar metrics per case (rows = reference + models)
│   ├── cross_corr_<group>.csv    ← cross-correlation vs lag
│   ├── inst_phase_<group>.csv    ← instantaneous phase difference vs time
│   ├── peaks_<group>.csv         ← paired peaks, one row per reference cycle peak
│   ├── spectrum_<group>.csv      ← Welch spectra of x and ẋ
│   ├── model_stats.csv           ← each metric per model, over the cases (mean, std)
│   ├── case_stats.csv            ← each metric per case, over the models (mean, std)
│   ├── report/                   ← LaTeX source of the report
│   │   ├── report.tex            ← document (edit and recompile by hand if needed)
│   │   ├── report.log            ← pdflatex log
│   │   └── figures/fig_NN.pdf    ← vector figures of the report
│   └── report.pdf                ← PDF report (compiled with pdflatex): summaries, figures, per-case pages, definitions
└── plots/
    ├── *.png
    └── *.pkl             ← interactive figure snapshots
```

See [Metric](metric.md) for the metric definitions and file contents.

!!! note
    All figures are kept open and shown at the end. With many long cases (e.g. the 15 empty basin cases of 1200–2800 s), turn off the time series plots to limit memory use.
