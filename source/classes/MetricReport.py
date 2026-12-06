import logging
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from source.config import ROOT
from source.classes.Metric import (
    Metric,
    PEAK_SIDES,
    PEAK_SIGNALS,
    WELCH_SEGMENT_S,
    _mean_period,
)
from source.classes.SimRun import SimRun

"""
# -------------------------------------------------------------------------
# Name:            MetricReport.py
# Description:     PDF report of a run_metric run (metric/report.pdf), built
#                  with matplotlib PdfPages from the metric results:
#                  1. title page (case, reference, models, date, git commit)
#                  2. summary: per model (mean +- std over the cases, best
#                     highlighted) and per case (mean +- std over the models)
#                  3. across cases (2+ cases): statistics, bars, Te x Hs maps
#                  4. error statistics within each case, cross-correlation,
#                     phase rose
#                  5. per case: x time series (full window, zoom with the
#                     paired peaks), spectra, and the table of all scalars
#                  6. appendix: metric definitions
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

A4_LANDSCAPE = (11.69, 8.27)
A4_PORTRAIT = (8.27, 11.69)

# summary metrics: (key, column label, better). better: "low" (smallest is
# best), "abs" (closest to 0), "high" (largest)
SUMMARY_METRICS = [
    ("nrmse_true_x", "NRMSE x", "low"),
    ("nrmse_true_xdot", "NRMSE ẋ", "low"),
    ("rmse_x", "RMSE x\n[m]", "low"),
    ("dist_mean_error_x", "offset x\n[m]", "abs"),
    ("peak_crest_rel_error_mean_x", "crest x\nrel. err.", "abs"),
    ("peak_trough_rel_error_mean_x", "trough x\nrel. err.", "abs"),
    ("phase_mean_deg_x", "phase x\n[deg]", "abs"),
    ("corr_peak_x", "corr. peak\nx", "high"),
    ("rel_error_mean_Pabs", "mean Pabs\nrel. err.", "abs"),
    ("time_ratio", "time\nratio", "high"),
]

# Te x Hs maps in the report (all the plotted metrics are in plots/)
REPORT_GRID_METRICS = ["nrmse_true_x", "nrmse_true_xdot", "rel_error_mean_Pabs"]

# zoom window of the per-case x figure [reference periods]
ZOOM_PERIODS = 6

HIGHLIGHT = "#cdeccd"

DEFINITIONS = [
    ("Signals", "x displacement [m], ẋ velocity [m/s]; error = model − reference, on the coarser of the two time grids, valid window only"),
    ("rmse", "√mean((y_sim − y_ref)²)"),
    ("nrmse_true / nrmse_range", "RMSE / RMS(y_ref)   /   RMSE / (max − min)(y_ref)"),
    ("dist_*", "point error y_sim − y_ref: mean (offset, bias), std, min, max"),
    ("peak_{side}_error_*", "per reference cycle (zero up-crossings of y_ref − mean): crest = max(y − mean), trough = −min(y − mean),"),
    ("", "each run about its own mean; e_i = p_sim,i − p_ref,i: mean, std, min, max"),
    ("peak_{side}_rel_error_*", "e_i / p_ref,i: mean, std, min, max (small ripples can give large relative min / max)"),
    ("phase_mean_deg / phase_std_deg", "Hilbert instantaneous phase difference, circular mean and std, + = model lags; 2 periods cut at each end"),
    ("phase_lag_s / corr_peak", "lag [s] and value of the peak of the normalised cross-correlation, + = model lags"),
    ("rel_error_mean_Pabs", "(mean P_sim − mean P_ref) / |mean P_ref|, signed: + = over-prediction"),
    ("time_ratio", "simulated time / wall-clock time (> 1: faster than real time)"),
    ("Spectra", f"Welch PSD, Hann window, {WELCH_SEGMENT_S:.0f} s segments, 50 % overlap"),
    ("Summaries", "model_stats.csv: per model over the cases; case_stats.csv: per case over the models (mean, sample std)"),
]


# %% HELPERS


def _git_commit() -> str:
    """Short commit of the code, '+ local changes' when the tree differs."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD"], cwd=ROOT, timeout=10
        ).returncode
        return (sha or "unknown") + (" + local changes" if dirty else "")
    except Exception:
        return "unknown"


def _short_case(g: str) -> str:
    hs_te = [p for p in g.split("_") if p.startswith(("Hs", "Te"))]
    return "_".join(hs_te) if hs_te else g[:20]


def _wrap_label(label: str) -> str:
    """model | solver on two lines (table headers and rows)."""
    return label.replace(" | ", "\n", 1)


def _fmt(v) -> str:
    return "—" if v is None or not np.isfinite(v) else f"{v:.3g}"


def _mean_pm_std(vals: pd.Series) -> tuple:
    vals = pd.to_numeric(vals, errors="coerce").dropna()
    if vals.empty:
        return np.nan, "—"
    m, s = vals.mean(), vals.std()
    return m, _fmt(m) if not np.isfinite(s) else f"{_fmt(m)} ± {_fmt(s)}"


def _best_index(means: list, better: str):
    arr = np.array(means, dtype=float)
    if not np.isfinite(arr).any():
        return None
    if better == "high":
        return int(np.nanargmax(arr))
    if better == "abs":
        return int(np.nanargmin(np.abs(arr)))
    return int(np.nanargmin(arr))


def _table_page(pdf, title, row_labels, col_labels, cells, highlight=(),
                note=None, size=A4_LANDSCAPE, fontsize=7):
    """One page with a table; highlight = [(row, col)] cells."""
    fig = plt.figure(figsize=size)
    fig.suptitle(title, fontsize=12)
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.86])
    ax.axis("off")
    tab = ax.table(
        cellText=cells, rowLabels=row_labels, colLabels=col_labels,
        loc="upper center", cellLoc="center",
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(fontsize)
    tab.auto_set_column_width(list(range(-1, len(col_labels))))
    # row height: as for the font, but all rows within the axes
    n_lines = max(1, max(lbl.count("\n") + 1 for lbl in row_labels))
    h_row = 0.03 * n_lines * fontsize / 7
    h_head = 0.03 * 2.2 * fontsize / 7
    scale = min(1.0, 0.98 / (h_head + h_row * len(row_labels)))
    for (r, c), cell in tab.get_celld().items():
        cell.set_height((h_head if r == 0 else h_row) * scale)
        if (r - 1, c) in highlight:
            cell.set_facecolor(HIGHLIGHT)
    if note:
        fig.text(0.02, 0.02, note, fontsize=8, style="italic")
    pdf.savefig(fig)
    plt.close(fig)


def _save_figs(pdf, figs, title=None):
    """Add existing figures as pages (optionally retitled), then close them."""
    for fig in figs if isinstance(figs, list) else [figs]:
        if fig is None:
            continue
        if title:
            fig.suptitle(title)
            fig.subplots_adjust(top=1 - 1.0 / fig.get_figheight())  # room for it
        pdf.savefig(fig)
        plt.close(fig)


# %% PAGES


def _title_page(pdf, info: dict, metric_results: dict):
    models = sorted({l for d in metric_results.values() for l in d["scalars"]})
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.text(0.5, 0.80, "HIVE metric report", ha="center", fontsize=24, weight="bold")
    fig.text(0.5, 0.72, info.get("validated_case", ""), ha="center", fontsize=16)
    rows = [
        ("Metric config", info.get("config", "")),
        ("Reference", info.get("reference", "")),
        ("Cases", f"{len(metric_results)}: " + ", ".join(_short_case(g) for g in metric_results)),
        ("Models", f"{len(models)}"),
        ("Time window", f"warm-up {info.get('t_warmup', 0):.1f} s, causal end {info.get('t_causal', 0):.1f} s cut"),
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Code (git)", _git_commit()),
    ]
    y = 0.60
    for k, v in rows:
        fig.text(0.12, y, k, fontsize=11, weight="bold")
        fig.text(0.30, y, v, fontsize=11, wrap=True)
        y -= 0.045
    for m in models:
        fig.text(0.32, y, f"• {m}", fontsize=9, family="monospace")
        y -= 0.03
        if y < 0.04:
            fig.text(0.32, y, "…", fontsize=9)
            break
    pdf.savefig(fig)
    plt.close(fig)


def _summary_pages(pdf, metric_results: dict):
    per_model, per_case = {}, {}
    for group, data in metric_results.items():
        if not data["scalars"]:
            continue
        df = pd.DataFrame(data["scalars"]).T
        per_case[group] = df
        for label, vals in data["scalars"].items():
            per_model.setdefault(label, []).append(vals)
    if not per_model:
        return
    keys = [(k, lbl, b) for k, lbl, b in SUMMARY_METRICS]
    col_labels = [lbl for _, lbl, _ in keys]

    # per model, over the cases
    models = sorted(per_model)
    means = {k: [] for k, _, _ in keys}
    cells = []
    for m in models:
        df = pd.DataFrame(per_model[m])
        row = []
        for k, _, _ in keys:
            mean, txt = _mean_pm_std(df[k]) if k in df else (np.nan, "—")
            means[k].append(mean)
            row.append(txt)
        cells.append(row)
    highlight = []
    for c, (k, _, better) in enumerate(keys):
        i = _best_index(means[k], better)
        if i is not None:
            highlight.append((i, c))
    n_cases = len(per_case)
    _table_page(
        pdf,
        f"Summary per model — mean ± std over the {n_cases} case(s)",
        [_wrap_label(m) for m in models], col_labels, cells, highlight,
        note="Green: best model per column (smallest for NRMSE / RMSE, closest to 0 for "
        "signed errors, largest for corr. peak and time ratio). All metrics: model_stats.csv.",
    )

    # per case, over the models
    if n_cases >= 1:
        cells = []
        for g, df in per_case.items():
            cells.append([_mean_pm_std(df[k])[1] if k in df else "—" for k, _, _ in keys])
        _table_page(
            pdf,
            "Summary per case — mean ± std over the models",
            [_short_case(g) for g in per_case], col_labels, cells,
            note="How hard each sea state is for all models. All metrics: case_stats.csv.",
        )


def _case_timeseries_page(pdf, group: str, info: dict, data: dict,
                          t_warmup: float, t_causal: float):
    ref = info["reference"]
    t_ref_full = ref.dataset["t"].to_numpy()
    t_s, t_e = t_ref_full[0] + t_warmup, t_ref_full[-1] - t_causal
    m = (t_ref_full >= t_s) & (t_ref_full <= t_e)
    t_r, x_r = t_ref_full[m], ref.dataset["x"].to_numpy()[m]

    fig = plt.figure(figsize=A4_LANDSCAPE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1.2, 1])
    ax_full = fig.add_subplot(gs[0, :])
    ax_zoom = fig.add_subplot(gs[1, :])
    ax_sx = fig.add_subplot(gs[2, 0])
    ax_sv = fig.add_subplot(gs[2, 1])

    for ax in (ax_full, ax_zoom):
        ax.plot(t_r, x_r, color="k", lw=1.2, label="ref")
        for sr in info["models"]:
            if sr.label not in data["scalars"]:
                continue
            t = sr.dataset["t"].to_numpy()
            k = (t >= t_s) & (t <= t_e)
            ax.plot(t[k], sr.dataset["x"].to_numpy()[k], lw=0.9, alpha=0.85, label=sr.label)
        ax.set_ylabel("x [m]")
        ax.grid(True, alpha=0.4)
    ax_full.set_title("x, valid window", fontsize=9)
    ax_full.legend(fontsize=6, ncol=3, loc="upper right")

    # zoom: ZOOM_PERIODS reference periods in the middle, with the peaks
    T = _mean_period(x_r, t_r)
    if np.isfinite(T):
        mid = 0.5 * (t_r[0] + t_r[-1])
        ax_zoom.set_xlim(mid - ZOOM_PERIODS * T / 2, mid + ZOOM_PERIODS * T / 2)
    if data.get("peaks"):
        SimRun._draw_peaks(ax_zoom, data["peaks"])
    ax_zoom.set_title(f"x, zoom on {ZOOM_PERIODS} periods, paired peaks (crest ▲, trough ▼, cycles dotted)", fontsize=9)
    ax_zoom.set_xlabel("t [s]")

    sr = data.get("spec_ref")
    if sr is not None:
        w, s = np.asarray(sr["w"]), np.asarray(sr["x"])
        pos = w > 0
        w_pk = w[pos][np.argmax(s[pos])] if pos.any() else 0.0
        for ax, var, unit in ((ax_sx, "x", "m² s/rad"), (ax_sv, "xdot", "m²/s/rad")):
            ax.plot(sr["w"], sr[var], color="k", lw=1.2, label="ref")
            for label, d in data["spec"].items():
                ax.plot(d["w"], d[var], lw=0.9, alpha=0.85, label=label)
            if w_pk > 0:
                ax.set_xlim(0, 4 * w_pk)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("ω [rad/s]")
            ax.set_ylabel(f"S_{var} [{unit}]")
            ax.set_title(f"Welch spectrum of {var}", fontsize=9)
            ax.grid(True, alpha=0.4)

    fig.suptitle(f"Case {group}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def _case_table_page(pdf, group: str, data: dict):
    df = pd.DataFrame(data["scalars"])  # rows = metrics, cols = models
    if df.empty:
        return
    cells = [[_fmt(v) for v in row] for row in df.to_numpy(dtype=float)]
    # best model per row: closest to 0 (errors, offsets, phases), largest for
    # corr_peak and time_ratio, smallest for the std
    highlight = []
    for r, key in enumerate(df.index):
        if key.startswith(("corr_peak", "time_ratio")):
            better = "high"
        elif "_std" in key or key.startswith(("rmse", "nrmse")):
            better = "low"
        else:
            better = "abs"
        i = _best_index(list(df.loc[key].to_numpy(dtype=float)), better)
        if i is not None and df.shape[1] > 1:
            highlight.append((r, i))
    _table_page(
        pdf, f"All scalar metrics — {group}", list(df.index),
        [_wrap_label(c) for c in df.columns], cells, highlight,
        note="Green: best model per row. Same values as scalar_<case>.csv.",
        size=A4_PORTRAIT, fontsize=6,
    )


def _definitions_page(pdf):
    fig = plt.figure(figsize=A4_LANDSCAPE)
    fig.suptitle("Appendix — metric definitions", fontsize=12)
    y = 0.88
    for k, v in DEFINITIONS:
        fig.text(0.04, y, k, fontsize=8.5, weight="bold", family="monospace")
        fig.text(0.33, y, v, fontsize=8.5)
        y -= 0.05
    fig.text(0.04, y - 0.02,
             f"Peak signals: {', '.join(PEAK_SIGNALS)}; sides: {', '.join(PEAK_SIDES)}. "
             "Full definitions: documentation, Manual > Metric.", fontsize=8.5, style="italic")
    pdf.savefig(fig)
    plt.close(fig)


# %% MAIN


def build_report(metric_results: dict, groups: dict, pdf_path: Path, info: dict):
    """
    Write the PDF report. groups: the metric groups ({group: {"reference",
    "models"}}, as given to Metric.compute_all) for the time series. info:
    validated_case, config, reference, t_warmup, t_causal.
    """
    if not metric_results:
        log.warning("No metric results: no report")
        return
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    t_w, t_c = info.get("t_warmup", 0.0), info.get("t_causal", 0.0)
    with PdfPages(pdf_path, metadata={"Title": f"HIVE metric report - {info.get('validated_case', '')}",
                                      "Creator": "HIVE run_metric"}) as pdf:
        _title_page(pdf, info, metric_results)
        _summary_pages(pdf, metric_results)

        # across cases
        n_waves = sum(1 for d in metric_results.values() if d.get("wave_params"))
        if len(metric_results) >= 2:
            _save_figs(pdf, Metric.plot_stat(metric_results, None, [k for k, _, _ in SUMMARY_METRICS]))
            if n_waves >= 2:
                _save_figs(pdf, Metric.plot_grid(metric_results, None, REPORT_GRID_METRICS))

        # error statistics and phase, all cases
        _save_figs(pdf, Metric.plot_stat_case(metric_results, None))
        _save_figs(pdf, Metric.plot_corr(metric_results, None),
                   "Normalised cross-correlation (dashed: reference autocorrelation)")
        _save_figs(pdf, Metric.plot_phase_rose(metric_results, None),
                   "Instantaneous phase difference (Hilbert), distribution")

        # per case
        for group, data in metric_results.items():
            if group in groups and data["scalars"]:
                try:
                    _case_timeseries_page(pdf, group, groups[group], data, t_w, t_c)
                except Exception as e:
                    log.error("report: time series page failed [%s]: %s", group, e)
                    plt.close("all")
            _case_table_page(pdf, group, data)

        _definitions_page(pdf)
    log.info("Saved: %s", pdf_path.name)
