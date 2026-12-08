import io
import logging
import subprocess
import textwrap
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from source.config import ROOT
from source.classes.Metric import (
    PHASE_EDGE_PERIODS,
    WELCH_SEGMENT_S,
    _mean_period,
)
from source.classes.SimRun import SimRun

"""
# -------------------------------------------------------------------------
# Name:            MetricReport.py
# Description:     PDF report of a run_metric run (metric/report.pdf), A4
#                  portrait pages laid out as a document (sections, text,
#                  numbered figures and tables, page numbers, contents):
#                    cover (case, reference, date, git commit, contents)
#                    1 Setup            models, sea states, method
#                    2 Summary          findings, per-model and per-case tables
#                    3 Across sea states (2+ cases) statistics, Te x Hs maps
#                    4 Error statistics within each case
#                    5 Results per case  x (full, zoom with peaks), spectra,
#                                        cross-correlation, phase, all scalars
#                    Appendix A          metric definitions
#                  Built twice: a layout pass (page numbers for the contents
#                  and the page count), then the written pass.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

# %% PAGE LAYOUT (figure fractions of an A4 portrait page)

PAGE = (8.27, 11.69)  # inches
L, R = 0.09, 0.91  # text column
TOP, BOT = 0.935, 0.065
TEXT_W_IN = (R - L) * PAGE[0]
BODY_PT = 9.5
CAPTION_PT = 8.5
HIGHLIGHT = "#cdeccd"
XD = r"$\dot{x}$"  # x dot (mathtext: the "ẋ" glyph dot is not drawn)
EMBED_DPI = 200

# summary metrics: (key, label, better). better: "low" (smallest is best),
# "abs" (closest to 0), "high" (largest)
SUMMARY_METRICS = [
    ("nrmse_true_x", "NRMSE x", "low"),
    ("nrmse_true_xdot", f"NRMSE {XD}", "low"),
    ("rmse_x", "RMSE x [m]", "low"),
    ("offset_x", "offset x [m]", "abs"),
    ("peak_crest_rel_error_mean_x", "crest x, relative error", "abs"),
    ("peak_trough_rel_error_mean_x", "trough x, relative error", "abs"),
    ("phase_mean_deg_x", "phase x [deg]", "abs"),
    ("corr_peak_x", "correlation peak x", "high"),
    ("rel_error_mean_Pabs", "mean power, relative error", "abs"),
    ("time_ratio", "time ratio", "high"),
]

# Te x Hs maps (2+ cases)
GRID_METRICS = [
    ("nrmse_true_x", "NRMSE x"),
    ("nrmse_true_xdot", f"NRMSE {XD}"),
    ("rel_error_mean_Pabs", "mean power, relative error"),
]

ZOOM_PERIODS = 6  # zoom window of the per-case x figure [reference periods]
CORR_PERIODS = 5  # cross-correlation lag window [reference periods]

# metric catalogue (appendix): (group, count, [(key, definition)])
CATALOGUE_MODEL = [
    ("Fit", "6", [
        ("rmse_{tag}", "√mean((y_sim − y_ref)²), in the signal unit (m, m/s)."),
        ("nrmse_true_{tag}", "RMSE / RMS(y_ref): the error relative to the size of the signal."),
        ("nrmse_range_{tag}", "RMSE / (max − min)(y_ref)."),
    ]),
    ("Offset", "2", [
        ("offset_{tag}", "mean(y_sim − y_ref): bias of the model, in the signal unit."),
    ]),
    ("Peaks, absolute", "16 = 4 statistics × 2 sides × 2 signals", [
        ("peak_{side}_error_{stat}_{tag}",
         "The reference record is cut into cycles at the zero up-crossings of y_ref − mean(y_ref). "
         "In each cycle: crest = max(y − mean y), trough = −min(y − mean y), each run about its own "
         "mean (heights, not offsets). Per-peak error e_i = p_sim,i − p_ref,i; {stat} = mean, std, "
         "min, max of the e_i of the sea state, in the signal unit."),
    ]),
    ("Peaks, relative", "16", [
        ("peak_{side}_rel_error_{stat}_{tag}",
         "The absolute statistic divided by the mean reference peak height of the sea state "
         "(one scale per record, as NRMSE: small ripples do not blow it up). mean = relative "
         "bias of the peak heights."),
    ]),
    ("Phase, Hilbert", "4", [
        ("phase_mean_deg_{tag}",
         "Circular mean of the instantaneous phase difference φ_ref − φ_sim (Hilbert transform), "
         f"in degrees, + = model lags; {PHASE_EDGE_PERIODS} reference periods cut at each end of the record."),
        ("phase_std_deg_{tag}", "Circular std of the same phase difference: how steady the lag is over time."),
    ]),
    ("Phase, cross-correlation", "4", [
        ("phase_lag_s_{tag}",
         "One time shift for the whole record [s]: the lag where the normalised cross-correlation "
         "of model and reference is highest, + = model lags."),
        ("corr_peak_{tag}",
         "The value of that highest point of the correlation curve (−1 to 1; 1 = same shape once "
         "shifted). 'Peak' of the correlation curve, not a wave peak."),
    ]),
    ("Power", "5", [
        ("rel_error_mean_Pabs",
         "(mean P_sim − mean P_ref) / |mean P_ref|, signed: + = over-prediction of the absorbed power."),
        ("Pabs_{stat}", f"mean, std, min, max of the absorbed power signal Pabs = −fpto {XD} itself [W]."),
    ]),
    ("PTO force", "4", [
        ("fpto_{stat}",
         "mean, std, min, max of the PTO force signal itself [N]. No relative error on its mean: "
         "the mean force is close to 0 (about 8 % of its std)."),
    ]),
    ("Cost", "1", [
        ("time_ratio", "Simulated time / wall-clock time (> 1: faster than real time)."),
    ]),
]


def _pt(pt: float) -> float:
    """Points -> figure height fraction."""
    return pt / 72 / PAGE[1]


def _inch(x: float) -> float:
    """Inches -> figure height fraction."""
    return x / PAGE[1]


def _chars(size: float, width_in: float = TEXT_W_IN) -> int:
    """Characters per line at a font size (average glyph ~0.53 em)."""
    return max(20, int(width_in * 72 / (0.53 * size)))


# %% HELPERS


def _git_commit() -> str:
    """Short commit of the code, '+ local changes' when the tree differs."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "diff", "--quiet", "HEAD"], cwd=ROOT, timeout=10,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode
        return (sha or "unknown") + (" + local changes" if dirty else "")
    except Exception:
        return "unknown"


def _short_case(g: str) -> str:
    hs_te = [p for p in g.split("_") if p.startswith(("Hs", "Te"))]
    return "_".join(hs_te) if hs_te else g[:20]


def _wrap_label(label: str) -> str:
    """model | solver on two lines (table headers)."""
    return label.replace(" | ", "\n", 1)


def _fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.3g}"


def _mean_std(vals) -> tuple:
    vals = pd.to_numeric(pd.Series(vals), errors="coerce").dropna()
    if vals.empty:
        return np.nan, np.nan
    return float(vals.mean()), float(vals.std())


def _pm(m, s) -> str:
    return _fmt(m) if not np.isfinite(s) else f"{_fmt(m)} ± {_fmt(s)}"


def _best_index(values, better: str):
    arr = np.array(values, dtype=float)
    if not np.isfinite(arr).any():
        return None
    if better == "high":
        return int(np.nanargmax(arr))
    if better == "abs":
        return int(np.nanargmin(np.abs(arr)))
    return int(np.nanargmin(arr))


def _better_of(key: str) -> str:
    """Direction for any scalar key (per-case table highlight)."""
    if key.startswith(("corr_peak", "time_ratio")):
        return "high"
    if "_std" in key or key.startswith(("rmse", "nrmse")):
        return "low"
    return "abs"


# %% DOCUMENT


class _Doc:
    """
    Flow layout on A4 portrait pages: headings, paragraphs, figures and
    tables placed top to bottom, new page when the next item does not fit.
    pdf None: layout pass only (page numbers, nothing written).
    """

    def __init__(self, pdf, title: str, total_pages=None):
        self.pdf = pdf
        self.title = title
        self.total = total_pages
        self.page = 0
        self.fig = None
        self.y = TOP
        self.headings = []  # (level, label, page)
        self.sec = [0, 0]
        self.n_fig = 0
        self.n_tab = 0

    # pages
    def new_page(self, header=True):
        self.finish()
        self.page += 1
        self.fig = plt.figure(figsize=PAGE)
        self.y = TOP
        if header:
            self.fig.text(L, 0.962, self.title, fontsize=7.5, color="0.4")
            self.fig.add_artist(Line2D([L, R], [0.955, 0.955], lw=0.5, color="0.6"))
        tot = f" / {self.total}" if self.total else ""
        self.fig.text(0.5, 0.032, f"{self.page}{tot}", ha="center", fontsize=8, color="0.4")

    def finish(self):
        if self.fig is not None:
            if self.pdf is not None:
                self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def ensure(self, need: float):
        """New page when less than `need` (figure fraction) is left."""
        if self.fig is None or self.y - need < BOT:
            self.new_page()

    # text
    def heading(self, text: str, level: int = 1, numbered: bool = True, new_page: bool = False):
        if numbered:
            if level == 1:
                self.sec = [self.sec[0] + 1, 0]
                text = f"{self.sec[0]}   {text}"
            else:
                self.sec[1] += 1
                text = f"{self.sec[0]}.{self.sec[1]}   {text}"
        size = 15 if level == 1 else 12
        if new_page:
            self.new_page()
        else:
            self.ensure(_pt(size) * 2.5 + _inch(1.5))  # keep it with some content
            if self.y < TOP:
                self.y -= _pt(size) * 0.8
        self.y -= _pt(size) * 1.2
        self.fig.text(L, self.y, text, fontsize=size, weight="bold", va="baseline")
        self.y -= _pt(size) * 0.9
        self.headings.append((level, text, self.page))

    def paragraph(self, text: str, size: float = BODY_PT, bullet: bool = False,
                  italic: bool = False, indent_in: float = 0.0, bold: bool = False,
                  mono: bool = False):
        width = _chars(size, TEXT_W_IN - indent_in)
        lines = []
        for para in text.split("\n"):
            if bullet:
                lines += textwrap.wrap(para, width, initial_indent="•  ", subsequent_indent="    ")
            else:
                lines += textwrap.wrap(para, width) or [""]
        lh = _pt(size) * 1.45
        x = L + indent_in / PAGE[0]
        for ln in lines:
            self.ensure(lh)
            self.y -= lh
            self.fig.text(x, self.y, ln, fontsize=size, va="baseline",
                          style="italic" if italic else "normal",
                          weight="bold" if bold else "normal",
                          family="monospace" if mono else None)
        self.y -= lh * 0.45

    def _caption(self, text: str, y_top: float) -> float:
        lh = _pt(CAPTION_PT) * 1.4
        y = y_top
        for ln in textwrap.wrap(text, _chars(CAPTION_PT)):
            y -= lh
            self.fig.text(L, y, ln, fontsize=CAPTION_PT, style="italic", va="baseline")
        return y

    # figures
    def figure(self, content, caption: str, height_in: float = None):
        """
        content: a matplotlib Figure (resized to the text width and the
        height, re-laid out, embedded as an image) or a function
        draw(page_fig, rect) drawing its own axes in rect (vector).
        """
        max_h = (TOP - BOT) * PAGE[1] - 0.9
        if isinstance(content, Figure):
            w, h = content.get_size_inches()
            height_in = height_in or min(max_h, TEXT_W_IN * h / w)
        height_in = min(height_in, max_h)
        self.n_fig += 1
        caption = f"Figure {self.n_fig}: {caption}"
        n_cap = len(textwrap.wrap(caption, _chars(CAPTION_PT)))
        self.ensure(_inch(height_in) + n_cap * _pt(CAPTION_PT) * 1.4 + _pt(14))
        top = self.y - _pt(4)
        rect = [L, top - _inch(height_in), R - L, _inch(height_in)]
        if isinstance(content, Figure):
            if self.pdf is not None:
                content.set_size_inches(TEXT_W_IN, height_in)
                try:
                    content.tight_layout(rect=(0, 0, 1, 0.97))
                except Exception:
                    pass
                buf = io.BytesIO()
                content.savefig(buf, format="png", dpi=EMBED_DPI)
                buf.seek(0)
                ax = self.fig.add_axes(rect)
                ax.imshow(plt.imread(buf))
                ax.axis("off")
            plt.close(content)
        else:
            content(self.fig, rect)
        self.y = self._caption(caption, rect[1] - _pt(4)) - _pt(10)

    # tables
    def table(self, header: list, rows: list, caption: str, highlight=(),
              size: float = 7.5, label_frac: float = 0.34):
        """
        rows: lists of cell strings, first cell = row label (left aligned).
        highlight: {(row index, column index)} cells. Split over pages when
        longer than the space left (caption repeated, "continued").
        """
        if not rows:
            return
        self.n_tab += 1
        caption = f"Table {self.n_tab}: {caption}"
        n_head = max(h.count("\n") + 1 for h in header)
        row_h = _pt(size) * 1.9
        head_h = _pt(size) * (1.35 * n_head + 0.8)
        ncol = len(header)
        widths = [label_frac] + [(1 - label_frac) / max(ncol - 1, 1)] * (ncol - 1)
        i, first = 0, True
        while i < len(rows):
            cap = caption if first else f"{caption} (continued)"
            n_cap = len(textwrap.wrap(cap, _chars(CAPTION_PT)))
            cap_h = n_cap * _pt(CAPTION_PT) * 1.4 + _pt(6)
            self.ensure(cap_h + head_h + row_h * min(4, len(rows) - i))
            y = self._caption(cap, self.y) - _pt(6)
            n = max(1, min(len(rows) - i, int((y - BOT - head_h) / row_h)))
            chunk = rows[i:i + n]
            h_tot = head_h + n * row_h
            ax = self.fig.add_axes([L, y - h_tot, R - L, h_tot])
            ax.axis("off")
            tab = ax.table(cellText=chunk, colLabels=header, colWidths=widths,
                           loc="upper center", cellLoc="center")
            tab.auto_set_font_size(False)
            tab.set_fontsize(size)
            for (r, c), cell in tab.get_celld().items():
                cell.set_height((head_h if r == 0 else row_h) / h_tot)
                cell.set_linewidth(0.4)
                if r == 0:
                    cell.set_facecolor("#eeeeee")
                    longest = max(len(t) for t in header[c].split("\n")) or 1
                    col_pt = widths[c] * TEXT_W_IN * 72
                    cell.set_text_props(weight="bold",
                                        fontsize=max(5.0, min(size, col_pt / (0.72 * longest))))
                elif c == 0:
                    cell.set_text_props(ha="left")
                    cell.PAD = 0.03
                if r > 0 and (i + r - 1, c) in highlight:
                    cell.set_facecolor(HIGHLIGHT)
            self.y = y - h_tot - _pt(12)
            i += n
            first = False


# %% DRAWINGS (vector, in a rect of the page)


def _grid(fig, rect, nrows, ncols, left_in=0.55, bottom_in=0.4, top_in=0.2,
          hspace=0.45, wspace=0.3, **kw):
    x0, y0, w, h = rect
    return fig.add_gridspec(
        nrows, ncols,
        left=x0 + left_in / PAGE[0], right=x0 + w,
        bottom=y0 + _inch(bottom_in), top=y0 + h - _inch(top_in),
        hspace=hspace, wspace=wspace, **kw,
    )


def _small(ax, title=None):
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.35)
    if title:
        ax.set_title(title, fontsize=8)


def _draw_x(group_info, data, colors, t_w, t_c):
    """x over the valid window, and a zoom with the paired peaks."""
    def draw(fig, rect):
        ref = group_info["reference"]
        t_full = ref.dataset["t"].to_numpy()
        t_s, t_e = t_full[0] + t_w, t_full[-1] - t_c
        m = (t_full >= t_s) & (t_full <= t_e)
        t_r, x_r = t_full[m], ref.dataset["x"].to_numpy()[m]
        gs = _grid(fig, rect, 2, 1, hspace=0.35)
        axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
        for ax in axes:
            ax.plot(t_r, x_r, color="k", lw=1.1, label="reference")
            for sr in group_info["models"]:
                if sr.label not in data["scalars"]:
                    continue
                t = sr.dataset["t"].to_numpy()
                k = (t >= t_s) & (t <= t_e)
                ax.plot(t[k], sr.dataset["x"].to_numpy()[k], lw=0.8, alpha=0.9,
                        color=colors[sr.label], label=sr.label)
            ax.set_ylabel("x [m]", fontsize=8)
            _small(ax)
        T = _mean_period(x_r, t_r)
        if np.isfinite(T):
            mid = 0.5 * (t_r[0] + t_r[-1])
            axes[1].set_xlim(mid - ZOOM_PERIODS * T / 2, mid + ZOOM_PERIODS * T / 2)
        if data.get("peaks"):
            SimRun._draw_peaks(axes[1], data["peaks"])
            axes[1].get_legend().remove()
            axes[1].grid(False, axis="x")  # the shaded cycles mark the time
        axes[0].legend(fontsize=6.5, ncol=2, loc="upper right")
        axes[0].set_title("valid window", fontsize=8)
        axes[1].set_title(f"zoom on {ZOOM_PERIODS} periods: crests ▲, troughs ▼ "
                          "(reference open black), reference cycles shaded alternately", fontsize=8)
        axes[1].set_xlabel("t [s]", fontsize=8)
    return draw


def _draw_spec_corr(data, colors, T):
    """Welch spectra and cross-correlation of x and xdot."""
    def draw(fig, rect):
        gs = _grid(fig, rect, 2, 2, hspace=0.5, wspace=0.3)
        sr = data["spec_ref"]
        w, s = np.asarray(sr["w"]), np.asarray(sr["x"])
        pos = w > 0
        w_pk = w[pos][np.argmax(s[pos])] if pos.any() else 0.0
        for col, (var, unit) in enumerate((("x", "m² s/rad"), ("xdot", "m²/s/rad"))):
            ax = fig.add_subplot(gs[0, col])
            ax.plot(sr["w"], sr[var], color="k", lw=1.1, label="reference")
            for label, d in data["spec"].items():
                ax.plot(d["w"], d[var], lw=0.8, alpha=0.9, color=colors[label], label=label)
            if w_pk > 0:
                ax.set_xlim(0, 4 * w_pk)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("ω [rad/s]", fontsize=8)
            ax.set_ylabel(f"S [{unit}]", fontsize=8)
            _small(ax, f"spectrum of {XD if var == 'xdot' else 'x'}")
            if col == 0:
                ax.legend(fontsize=6, loc="upper right")

            ax = fig.add_subplot(gs[1, col])
            cr = data["corr_ref"]
            ax.plot(cr["lag_s"], cr[var], color="k", lw=1.0, ls="--", label="reference autocorrelation")
            for label, d in data["corr"].items():
                ax.plot(d["lag_s"], d[var], lw=0.8, alpha=0.9, color=colors[label])
            ax.axvline(0, color="0.5", lw=0.6, ls=":")
            if np.isfinite(T):
                ax.set_xlim(-CORR_PERIODS * T, CORR_PERIODS * T)
            ax.set_xlabel("lag [s]", fontsize=8)
            ax.set_ylabel("correlation", fontsize=8)
            _small(ax, f"cross-correlation of {XD if var == 'xdot' else 'x'}")
            if col == 0:
                ax.legend(fontsize=6, loc="lower left")
    return draw


def _draw_phase(data, colors, models, per_row=4):
    """Hilbert phase difference distribution, x and xdot, one rose per model,
    circular mean as a radial line."""
    labels = list(data["phase"])
    rows_of = [labels[i:i + per_row] for i in range(0, len(labels), per_row)]

    def draw(fig, rect):
        gs = _grid(fig, rect, 2 * len(rows_of), per_row, left_in=0.1, bottom_in=0.1,
                   top_in=0.35, hspace=0.6, wspace=0.35)
        for r, chunk in enumerate(rows_of):
            for c, label in enumerate(chunk):
                for v, (key, var, mkey) in enumerate((("x_deg", "x", "phase_mean_deg_x"),
                                                      ("xdot_deg", XD, "phase_mean_deg_xdot"))):
                    ax = fig.add_subplot(gs[2 * r + v, c], projection="polar")
                    deg = np.asarray(data["phase"][label][key])
                    deg = deg[np.isfinite(deg)]
                    ax.hist(np.radians(deg % 360), bins=np.linspace(0, 2 * np.pi, 37),
                            color=colors[label], alpha=0.75)
                    mean = data["scalars"].get(label, {}).get(mkey, np.nan)
                    if np.isfinite(mean):
                        ax.plot([np.radians(mean)] * 2, [0, ax.get_rmax()], color="k", lw=1.2)
                    ax.set_yticklabels([])
                    ax.tick_params(labelsize=6, pad=-2)
                    ax.set_title(f"{_run_tag(models, label)}, {var}: {_fmt(mean)}°", fontsize=7, pad=8)
    return draw, 2 * len(rows_of) * 1.75 + 0.5


def _draw_across(metric_results, models, colors):
    """Summary metrics over the cases: case values (dots), mean ± std per model."""
    def draw(fig, rect):
        n = len(SUMMARY_METRICS)
        gs = _grid(fig, rect, (n + 1) // 2, 2, left_in=0.55, bottom_in=0.45, hspace=0.6, wspace=0.35)
        for i, (key, lbl, _) in enumerate(SUMMARY_METRICS):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            for j, m in enumerate(models):
                vals = [d["scalars"].get(m, {}).get(key, np.nan) for d in metric_results.values()]
                vals = np.array(vals, dtype=float)
                vals = vals[np.isfinite(vals)]
                if not vals.size:
                    continue
                ax.scatter(np.full(vals.size, j) + 0.18, vals, s=8, color="0.5", zorder=3)
                mean, std = vals.mean(), vals.std(ddof=1) if vals.size > 1 else 0.0
                ax.errorbar(j, mean, yerr=std, fmt="o", color=colors[m], ms=5, capsize=3, zorder=4)
            if key not in ("corr_peak_x", "time_ratio", "nrmse_true_x", "nrmse_true_xdot", "rmse_x"):
                ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([str(j + 1) for j in range(len(models))], fontsize=7)
            if i >= n - 2:
                ax.set_xlabel("model run (Table 1)", fontsize=7)
            ax.set_xlim(-0.5, len(models) - 0.5)
            _small(ax, lbl)
    return draw


# error vectors within a case: (title, key pattern with {} = statistic, unit)
CASE_STATS = [
    ("x crest peak error", "peak_crest_error_{}_x", "m"),
    ("x trough peak error", "peak_trough_error_{}_x", "m"),
    (f"{XD} crest peak error", "peak_crest_error_{}_xdot", "m/s"),
    (f"{XD} trough peak error", "peak_trough_error_{}_xdot", "m/s"),
    ("x crest peak, relative error", "peak_crest_rel_error_{}_x", "-"),
    ("x trough peak, relative error", "peak_trough_rel_error_{}_x", "-"),
    (f"{XD} crest peak, relative error", "peak_crest_rel_error_{}_xdot", "-"),
    (f"{XD} trough peak, relative error", "peak_trough_rel_error_{}_xdot", "-"),
]


def _draw_case_stats(metric_results, models, colors):
    """Statistics of the error vectors within each case: x = cases, one bar
    per model run: mean line, +-std band, min/max whiskers."""
    groups = list(metric_results)

    def key(pattern, stat):
        return pattern.format(stat)

    def draw(fig, rect):
        gs = _grid(fig, rect, 4, 2, left_in=0.55, bottom_in=0.45, top_in=0.5, hspace=0.6, wspace=0.3)
        width = 0.8 / max(len(models), 1)
        for i, (title, pattern, unit) in enumerate(CASE_STATS):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            for k, m in enumerate(models):
                c = colors[m]
                for j, g in enumerate(groups):
                    sc = metric_results[g]["scalars"].get(m, {})
                    mean, std, mn, mx = (sc.get(key(pattern, st), np.nan) for st in ("mean", "std", "min", "max"))
                    if not np.isfinite(mean):
                        continue
                    x = j + (k - (len(models) - 1) / 2) * width
                    ax.bar(x, 2 * std, bottom=mean - std, width=width * 0.8, color=c, alpha=0.35)
                    ax.hlines(mean, x - width * 0.4, x + width * 0.4, color=c, lw=2)
                    ax.vlines(x, mn, mx, color=c, lw=0.9)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([_short_case(g).replace("_", "\n") for g in groups], fontsize=6)
            ax.set_ylabel(f"[{unit}]", fontsize=7)
            _small(ax, title)
        handles = [Line2D([], [], color=colors[m], lw=3) for m in models]
        fig.legend(handles, [_run_tag(models, m) for m in models], fontsize=6.5,
                   ncol=min(len(models), 6), loc="upper center",
                   bbox_to_anchor=(rect[0] + rect[2] / 2, rect[1] + rect[3] + 0.004), frameon=False)
    return draw


def _draw_maps(metric_results, models):
    """Te x Hs maps, rows = metrics, columns = models, one color scale per row."""
    pts = [(d["wave_params"]["Te"], d["wave_params"]["Hs"], g)
           for g, d in metric_results.items() if d.get("wave_params")]
    Te = np.array([p[0] for p in pts])
    Hs = np.array([p[1] for p in pts])

    def draw(fig, rect):
        gs = _grid(fig, rect, len(GRID_METRICS), len(models), left_in=0.5, bottom_in=0.45,
                   hspace=0.55, wspace=0.15)
        for r, (key, lbl) in enumerate(GRID_METRICS):
            vals = np.array([[metric_results[g]["scalars"].get(m, {}).get(key, np.nan)
                              for (_, _, g) in pts] for m in models], dtype=float)
            fin = vals[np.isfinite(vals)]
            vmin, vmax = (fin.min(), fin.max()) if fin.size else (0, 1)
            if vmin == vmax:
                vmin, vmax = vmin - 0.5, vmax + 0.5
            sc = None
            for c, m in enumerate(models):
                ax = fig.add_subplot(gs[r, c])
                sc = ax.scatter(Te, Hs, c=vals[c], cmap="viridis", vmin=vmin, vmax=vmax,
                                s=45, edgecolors="k", linewidths=0.4)
                _small(ax, _run_tag(models, m) if r == 0 else None)
                ax.tick_params(labelsize=6)
                if c == 0:
                    ax.set_ylabel(f"{lbl}\nHs [m]", fontsize=7)
                else:
                    ax.set_yticklabels([])
                if r == len(GRID_METRICS) - 1:
                    ax.set_xlabel("Te [s]", fontsize=7)
                if c == len(models) - 1 and sc is not None:
                    cb = fig.colorbar(sc, ax=ax, fraction=0.08, pad=0.04)
                    cb.ax.tick_params(labelsize=6)
    return draw


# %% CONTENT


def _run_tag(models: list, m: str) -> str:
    """Short name of a model run: its number in Table 1 and the model name."""
    return f"{models.index(m) + 1}: {m.split(' | ')[0]}"


def _run_header(models: list, m: str) -> str:
    """Table header of a model run: run number, model name (solver in Table 1)."""
    return f"run {models.index(m) + 1}\n{m.split(' | ')[0]}"


def _models_of(metric_results):
    return sorted({l for d in metric_results.values() for l in d["scalars"]})


def _cover(doc, info, metric_results, toc):
    doc.new_page(header=False)
    f = doc.fig
    f.text(L, 0.86, "HIVE — model validation report", fontsize=22, weight="bold")
    f.text(L, 0.825, info.get("validated_case", ""), fontsize=15)
    rows = [
        ("Metric config", info.get("config", "")),
        ("Reference", info.get("reference", "")),
        ("Sea states", str(len(metric_results))),
        ("Models", str(len(_models_of(metric_results)))),
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Code (git)", _git_commit()),
    ]
    y = 0.77
    for k, v in rows:
        f.text(L, y, k, fontsize=10, weight="bold")
        f.text(L + 0.2, y, v, fontsize=10)
        y -= 0.024
    f.add_artist(Line2D([L, R], [y + 0.005, y + 0.005], lw=0.5, color="0.6"))
    y -= 0.03
    f.text(L, y, "Contents", fontsize=13, weight="bold")
    y -= 0.03
    for level, text, page in toc:
        if y < BOT + 0.01:
            f.text(L, y, "…", fontsize=9)
            break
        size = 10 if level == 1 else 9
        x = L if level == 1 else L + 0.03
        f.text(x, y, text, fontsize=size, weight="bold" if level == 1 else "normal")
        f.text(R, y, str(page), fontsize=size, ha="right")
        y -= 0.022 if level == 1 else 0.019


def _setup(doc, info, metric_results, models):
    doc.heading("Setup", new_page=True)
    ref = info.get("reference", "cfd")
    ref_txt = "the CFD simulation of each sea state" if ref == "cfd" else f"the simulation of {ref}"
    doc.paragraph(
        f"This report compares {len(models)} model run(s) against {ref_txt}, on "
        f"{len(metric_results)} sea state(s). Every metric is computed on the valid window: "
        f"{info.get('t_warmup', 0):.1f} s of warm-up are cut at the start and "
        f"{info.get('t_causal', 0):.1f} s at the end (causal margin of the models). "
        f"Metrics are computed on the displacement x and velocity {XD} of the body, plus the mean "
        "absorbed power and the solver speed. Their definitions are in Appendix A; every value "
        "of this report is also in the CSV files of the metric folder."
    )
    doc.table(
        ["Model run", "Model", "Solver (method, dt, interpolation)"],
        [[str(i + 1), m.split(" | ")[0], m.split(" | ")[1] if " | " in m else ""]
         for i, m in enumerate(models)],
        "Model runs compared (model and solver). The run numbers label the models in the figures.",
        label_frac=0.12,
    )
    rows = []
    for g, d in metric_results.items():
        wp = d.get("wave_params") or {}
        parts = {p[0]: p[1:] for p in g.split("_") if p[:1] in ("d", "k")}
        rows.append([_short_case(g), _fmt(wp.get("Hs")), _fmt(wp.get("Te")),
                     parts.get("d", "—"), parts.get("k", "—")])
    doc.table(["Sea state", "Hs [m]", "Te [s]", "PTO damping [N s/m]", "PTO stiffness [N/m]"],
              rows, "Sea states: measured significant height and energy period, PTO coefficients.",
              label_frac=0.28)


def _summary(doc, metric_results, models):
    doc.heading("Summary", new_page=True)
    n_cases = len(metric_results)
    per_model = {m: pd.DataFrame([d["scalars"][m] for d in metric_results.values()
                                  if m in d["scalars"]]) for m in models}
    stats = {m: {k: _mean_std(df[k]) if k in df else (np.nan, np.nan)
                 for k, _, _ in SUMMARY_METRICS} for m, df in per_model.items()}
    over = f"over the {n_cases} sea states" if n_cases > 1 else "on the sea state"
    failed = [m for m in models if not np.isfinite(stats[m]["nrmse_true_x"][0])]
    if failed:
        doc.paragraph(
            "No valid fit metric for: " + ", ".join(_run_tag(models, m) for m in failed)
            + ". Its simulation has NaN values in the valid window (diverged or stopped): "
            "check the run_validate log. It is shown as — in the tables.", italic=True)
    doc.paragraph(f"Best model per metric ({over}; mean, and std when there are several sea states):")
    for key, lbl, better in SUMMARY_METRICS:
        means = [stats[m][key][0] for m in models]
        i = _best_index(means, better)
        if i is None:
            continue
        j = _best_index([-abs(v) if better == "abs" else (-v if better == "low" else v)
                         for v in means], "high")  # worst
        txt = f"{lbl}: best {models[i]} ({_pm(*stats[models[i]][key])})"
        if len(models) > 1 and j is not None and j != i:
            txt += f", worst {models[j]} ({_pm(*stats[models[j]][key])})"
        doc.paragraph(txt, bullet=True, size=9)

    header = ["Metric"] + [_run_header(models, m) for m in models]
    rows, hl = [], set()
    for r, (key, lbl, better) in enumerate(SUMMARY_METRICS):
        rows.append([lbl] + [_pm(*stats[m][key]) for m in models])
        i = _best_index([stats[m][key][0] for m in models], better)
        if i is not None and len(models) > 1:
            hl.add((r, i + 1))
    doc.table(header, rows,
              f"Main metrics per model, mean ± std {over}. Green: best model (smallest NRMSE / RMSE, "
              "closest to 0 for signed errors, largest correlation and time ratio). All metrics: "
              "model_stats.csv.", hl, size=7)

    if n_cases > 1:
        cases = list(metric_results)
        for k0 in range(0, len(cases), 5):  # at most 5 sea states per table
            chunk = cases[k0:k0 + 5]
            rows = []
            for key, lbl, _ in SUMMARY_METRICS:
                row = [lbl]
                for g in chunk:
                    df = pd.DataFrame(list(metric_results[g]["scalars"].values()))
                    row.append(_pm(*_mean_std(df[key])) if key in df else "—")
                rows.append(row)
            doc.table(["Metric"] + [_short_case(g).replace("_", "\n") for g in chunk], rows,
                      "Main metrics per sea state, mean ± std over the models: how hard each "
                      "sea state is for all models. All metrics: case_stats.csv.", size=7)


def _across(doc, metric_results, models, colors):
    doc.heading("Across sea states", new_page=True)
    doc.paragraph(
        "How the main metrics vary with the sea state. Grey dots: the value of each sea state; "
        "colored marker and bar: mean ± std over the sea states."
    )
    doc.figure(_draw_across(metric_results, models, colors),
               "Main metrics over the sea states, per model.", height_in=7.6)
    if sum(1 for d in metric_results.values() if d.get("wave_params")) >= 2:
        doc.paragraph("The same metrics placed on the Te × Hs plane of the sea states.")
        doc.figure(_draw_maps(metric_results, models),
                   "Te × Hs maps: one row per metric (one color scale per row), one column per model.",
                   height_in=1.0 + 1.9 * len(GRID_METRICS))


def _error_stats(doc, metric_results, models, colors):
    doc.heading("Peak errors within each sea state", new_page=True)
    doc.paragraph(
        f"Distribution of the per-peak errors of x and {XD} (crests and troughs) within each sea "
        "state, in physical units (absolute) and divided by the mean reference peak of the sea "
        "state (relative). Per model and sea state: line = mean, band = ± std, whiskers = min and max."
    )
    doc.figure(_draw_case_stats(metric_results, models, colors),
               "Per-peak error statistics within each sea state, per model run (Table 1).", height_in=7.0)


def _case(doc, group, info, data, colors, models_all, t_w, t_c, new_page=True):
    doc.heading(f"Sea state {_short_case(group)}", level=2, new_page=new_page)
    sc = data["scalars"]
    models = list(sc)
    wp = data.get("wave_params") or {}
    txt = (f"Case {group}: Hs = {_fmt(wp.get('Hs'))} m, Te = {_fmt(wp.get('Te'))} s. ")
    if models:
        i = _best_index([sc[m].get("nrmse_true_x", np.nan) for m in models], "low")
        if i is not None:
            txt += (f"Best displacement fit: {models[i]} (NRMSE x {_fmt(sc[models[i]]['nrmse_true_x'])}). ")
        pw = [sc[m].get("rel_error_mean_Pabs", np.nan) for m in models]
        if np.isfinite(pw).any():
            txt += (f"Mean power error from {_fmt(np.nanmin(pw) * 100)} % to "
                    f"{_fmt(np.nanmax(pw) * 100)} % over the models. ")
        lag = [sc[m].get("phase_lag_s_x", np.nan) for m in models]
        if np.isfinite(lag).any():
            txt += f"Lag of x from {_fmt(np.nanmin(lag))} s to {_fmt(np.nanmax(lag))} s (+ = model lags)."
    doc.paragraph(txt)
    ref = info["reference"]
    t_full = ref.dataset["t"].to_numpy()
    m = (t_full >= t_full[0] + t_w) & (t_full <= t_full[-1] - t_c)
    T = _mean_period(ref.dataset["x"].to_numpy()[m], t_full[m])
    doc.figure(_draw_x(info, data, colors, t_w, t_c),
               "Displacement x: valid window (top) and zoom with the paired peaks used by the "
               "peak metrics (bottom).", height_in=5.6)
    if data.get("spec_ref") is not None and data.get("corr"):
        doc.figure(_draw_spec_corr(data, colors, T),
                   f"Welch spectra (top, {WELCH_SEGMENT_S:.0f} s segments) and normalised "
                   f"cross-correlation with the reference (bottom, ± {CORR_PERIODS} periods; "
                   "dashed: reference autocorrelation).", height_in=5.2)
    if data.get("phase"):
        draw, h = _draw_phase(data, colors, models_all)
        doc.figure(draw, "Instantaneous (Hilbert) phase difference, distribution over the valid "
                   f"window minus {PHASE_EDGE_PERIODS} periods at each end; black line: circular "
                   "mean (+ = model lags).", height_in=h)
    runs = [m for m in models_all if m in sc]
    df = pd.DataFrame({"reference": data.get("ref_scalars", {}), **sc})  # rows = metrics
    df = df[["reference"] + runs]
    if not df.empty:
        hl = set()
        for r, key in enumerate(df.index):
            if key.startswith(("Pabs_", "fpto_")):
                continue  # signal statistics: compared with the reference, no "best"
            i = _best_index(list(df.loc[key, runs].to_numpy(dtype=float)), _better_of(key))
            if i is not None and len(runs) > 1:
                hl.add((r, i + 2))
        doc.table(["Metric", "reference"] + [_run_header(models_all, c) for c in runs],
                  [[k] + [_fmt(v) for v in df.loc[k]] for k in df.index],
                  f"All scalar metrics of {_short_case(group)}: the reference column holds the "
                  "statistics of its power and PTO force. Green: best model per row (not for the "
                  "signal statistics). Same values as the scalar CSV of the case.",
                  hl, size=6.5, label_frac=0.28)


def _appendix(doc):
    doc.heading("Appendix A   Metrics", numbered=False, new_page=True)
    doc.paragraph(
        "{tag}: x (displacement, m) or xdot (velocity, m/s). {side}: crest or trough. {stat}: "
        "mean, std, min, max. Every metric is computed on the valid window (warm-up and causal "
        "end cut), the errors on the coarser of the model and reference time grids. Std within a "
        "sea state: population std; across sea states or models: sample std.", size=9)

    def _group(title, count, items):
        doc.paragraph(f"{title}  ({count})", size=9.5, bold=True)
        doc.y += _pt(9.5) * 0.5
        for k, v in items:
            doc.paragraph(k, size=8.5, indent_in=0.2, mono=True)
            doc.y += _pt(8.5) * 0.7
            doc.paragraph(v, size=8.5, indent_in=0.5)

    doc.heading("Per model and sea state  (scalar_<sea state>.csv, 58 per model)", level=2, numbered=False)
    for title, count, items in CATALOGUE_MODEL:
        _group(title, count, items)
    doc.paragraph("The row 'reference' of the CSV holds the Pabs_{stat} and fpto_{stat} of the "
                  "reference, for comparison.", size=8.5, italic=True)
    doc.heading("Per model across sea states  (model_stats.csv)", level=2, numbered=False)
    doc.paragraph("For every metric above: {metric}_mean and {metric}_std over the sea states "
                  "(116 columns). Rows: the models, and the reference (its power and force "
                  "statistics).", size=9)
    doc.heading("Per sea state across models  (case_stats.csv)", level=2, numbered=False)
    doc.paragraph("For every metric above: {metric}_mean and {metric}_std over the models of the "
                  "sea state: how hard each sea state is for all models. Rows: the sea states.", size=9)
    doc.heading("Other outputs per sea state", level=2, numbered=False)
    for k, v in [
        ("cross_corr_<sea state>.csv", "normalised cross-correlation vs lag, with the reference autocorrelation"),
        ("inst_phase_<sea state>.csv", "instantaneous phase difference vs time"),
        ("peaks_<sea state>.csv", "every paired peak: cycle start, peak times, heights, error"),
        ("spectrum_<sea state>.csv",
         f"Welch spectra of x and {XD} (Hann window, {WELCH_SEGMENT_S:.0f} s segments, 50 % overlap)"),
    ]:
        doc.paragraph(f"{k}: {v}", size=8.5, bullet=True)


def _build(doc, metric_results, groups, info, toc):
    models = _models_of(metric_results)
    cmap = plt.cm.tab10
    colors = {m: cmap(i % 10) for i, m in enumerate(models)}
    t_w, t_c = info.get("t_warmup", 0.0), info.get("t_causal", 0.0)
    _cover(doc, info, metric_results, toc)
    _setup(doc, info, metric_results, models)
    _summary(doc, metric_results, models)
    if len(metric_results) >= 2:
        _across(doc, metric_results, models, colors)
    _error_stats(doc, metric_results, models, colors)
    doc.heading("Results per sea state", new_page=True)
    doc.paragraph("One section per sea state: displacement, spectra, cross-correlation, phase, "
                  "and the table of all scalar metrics.")
    first = True
    for group, data in metric_results.items():
        if not data["scalars"] or group not in groups:
            continue
        try:  # the first sea state right after the section text
            _case(doc, group, groups[group], data, colors, models, t_w, t_c, new_page=not first)
        except Exception as e:
            log.error("report: page of %s failed: %s", group, e)
        first = False
    _appendix(doc)
    doc.finish()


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
    title = f"HIVE validation report — {info.get('validated_case', '')}"
    # layout pass: page numbers of the headings and page count
    layout = _Doc(None, title)
    _build(layout, metric_results, groups, info, toc=[])
    toc = [h for h in layout.headings]
    with PdfPages(pdf_path, metadata={"Title": title, "Creator": "HIVE run_metric"}) as pdf:
        doc = _Doc(pdf, title, total_pages=layout.page)
        _build(doc, metric_results, groups, info, toc=toc)
    log.info("Saved: %s (%d pages)", pdf_path.name, layout.page)
