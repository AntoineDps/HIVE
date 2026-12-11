import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from source.config import ROOT
from source.classes.Metric import (
    PHASE_EDGE_PERIODS,
    WELCH_SEGMENT_S,
    _mean_period,
)
from source.classes.SimRun import SimRun
from source.function.fs_utils import rmtree_retry
from source.function.sea_state_plot import draw_mehaute, draw_ss_grid, eps_norm

"""
# -------------------------------------------------------------------------
# Name:            MetricReport.py
# Description:     PDF report of a run_metric run, written as a LaTeX
#                  document (metric/report/report.tex, figures as vector PDF
#                  in metric/report/figures/) and compiled with pdflatex into
#                  metric/report.pdf:
#                    title page (case, reference, date, git commit, contents)
#                    1 Setup            models, sea states, method
#                    2 Summary          main metrics per model
#                    3 Time series      per sea state: x, xdot (full, zoom
#                                       with peaks), spectra, eta, Pabs
#                    4 Hydrodynamic force per sea state: total fluid force,
#                                       hydrostatic and hydrodynamic parts
#                    5 Phase and lag    per sea state: phase metrics,
#                                       cross-correlation, Hilbert roses
#                    6 Peak errors      statistics within each sea state
#                    7 Across sea states (2+ cases) statistics, Te x Hs maps
#                    8 Across models    spread of each sea state over models
#                    Appendix A          all scalar metrics per sea state
#                    Appendix B          metric definitions
#                    Appendix C          inputs (configs, model definitions)
#                  Relative errors are shown in % (fractions in the CSVs).
#                  Sections follow on (no page break), except after the cover.
#                  Without pdflatex (MiKTeX / TeX Live) only the .tex and the
#                  figures are written, with a warning.
#                  Fonts: STIX in the figures, STIX Two in the text.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

# %% LAYOUT

TEXT_W_IN = 16 / 2.54  # LaTeX text width: A4, 2.5 cm margins
XD = r"$\dot{x}$"  # x dot, valid in mathtext and LaTeX
FIG_RC = {  # figure fonts matching the STIX Two text of the document
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
}
PDFLATEX_RUNS = 3  # at most (contents and page count need 2)
SHORT_TABLE = 25  # tables up to this many rows float, longer ones split over pages

# summary metrics: (key, label, better). better: "low" (smallest is best),
# "abs" (closest to 0), "high" (largest)
SUMMARY_METRICS = [
    ("nrmse_true_x", "NRMSE_true x", "low"),
    ("nrmse_rge_x", "NRMSE_rge x", "low"),
    ("nrmse_true_xdot", f"NRMSE_true {XD}", "low"),
    ("nrmse_rge_xdot", f"NRMSE_rge {XD}", "low"),
    ("rmse_x", "RMSE x [m]", "low"),
    ("offset_x", "offset x [m]", "abs"),
    ("peak_crest_rel_error_mean_x", "crest x, relative error [%]", "abs"),
    ("peak_trough_rel_error_mean_x", "trough x, relative error [%]", "abs"),
    ("phase_mean_deg_x", "phase x [deg]", "abs"),
    ("corr_peak_x", "correlation peak x", "high"),
    ("rel_error_mean_Pabs", "mean power, relative error [%]", "abs"),
    ("time_ratio", "time ratio", "high"),
]

# Te x Hs maps (2+ cases): (key, label, signed). Signed metrics: diverging
# color scale centred on 0
GRID_METRICS = [
    ("nrmse_true_x", "NRMSE_true x", False),
    ("rel_error_mean_Pabs", "mean power, rel. error [%]", True),
    ("phase_mean_deg_x", "phase x [deg]", True),
    ("peak_crest_rel_error_mean_x", "crest x, rel. error [%]", True),
]

ZOOM_PERIODS = 6  # zoom window of the per-case x figure [reference periods]
CORR_PERIODS = 5  # cross-correlation lag window [reference periods]

# metric catalogue (appendix): (group, count, [(key, LaTeX definition)])
CATALOGUE_MODEL = [
    ("Fit", "6", [
        ("rmse_{tag}", r"$\sqrt{\overline{(y_\mathrm{sim}-y_\mathrm{ref})^2}}$, in the signal unit "
                       r"(m, m/s)."),
        ("nrmse_true_{tag}", r"NRMSE\_true = RMSE / RMS$(y_\mathrm{ref})$: the error relative to the size "
                             r"of the signal."),
        ("nrmse_rge_{tag}", r"NRMSE\_rge = RMSE / $(\max y_\mathrm{ref} - \min y_\mathrm{ref})$, "
                            r"normalised by the range."),
    ]),
    ("Offset", "2", [
        ("offset_{tag}", r"$\overline{y_\mathrm{sim}-y_\mathrm{ref}}$: bias of the model, in the signal unit."),
    ]),
    ("Peaks, absolute", r"16 = 4 statistics $\times$ 2 sides $\times$ 2 signals", [
        ("peak_{side}_error_{stat}_{tag}",
         r"The reference record is cut into cycles at the zero up-crossings of "
         r"$y_\mathrm{ref}-\overline{y_\mathrm{ref}}$. In each cycle: crest $=\max(y-\overline{y})$, "
         r"trough $=-\min(y-\overline{y})$, each run about its own mean (heights, not offsets). "
         r"Per-peak error $e_i = p_{\mathrm{sim},i}-p_{\mathrm{ref},i}$; \{stat\} = mean, std, min, "
         r"max of the $e_i$ of the sea state, in the signal unit."),
    ]),
    ("Peaks, relative", "16", [
        ("peak_{side}_rel_error_{stat}_{tag}",
         r"The absolute statistic divided by the mean reference peak height "
         r"$\overline{p_\mathrm{ref}}$ of the sea state (one scale per record, as NRMSE: small "
         r"ripples do not blow it up). mean = relative bias of the peak heights."),
    ]),
    ("Phase, Hilbert", "4", [
        ("phase_mean_deg_{tag}",
         r"Circular mean of the instantaneous phase difference "
         r"$\varphi_\mathrm{ref}-\varphi_\mathrm{sim}$ (Hilbert transform), in degrees, $+$ = model "
         r"lags; <N> reference periods cut at each end of the record."
         .replace("<N>", str(PHASE_EDGE_PERIODS))),
        ("phase_std_deg_{tag}",
         r"Circular std of the same phase difference: how steady the lag is over time."),
    ]),
    ("Phase, cross-correlation", "4", [
        ("phase_lag_s_{tag}",
         r"One time shift for the whole record [s]: the lag where the normalised cross-correlation "
         r"of model and reference is highest, $+$ = model lags."),
        ("corr_peak_{tag}",
         r"The value of that highest point of the correlation curve ($-1$ to 1; 1 = same shape "
         r"once shifted). `Peak' of the correlation curve, not a wave peak."),
    ]),
    ("Power", "5", [
        ("rel_error_mean_Pabs",
         r"$(\overline{P_\mathrm{sim}}-\overline{P_\mathrm{ref}})\,/\,|\overline{P_\mathrm{ref}}|$, "
         r"signed: $+$ = over-prediction of the absorbed power."),
        ("Pabs_{stat}", r"mean, std, min, max of the absorbed power signal "
                        r"$P_\mathrm{abs} = -f_\mathrm{pto}\,\dot{x}$ itself [W]."),
    ]),
    ("PTO force", "4", [
        ("fpto_{stat}",
         r"mean, std, min, max of the PTO force signal itself [N]. No relative error on its mean: "
         r"the mean force is close to 0 (about 8\,\% of its std)."),
    ]),
    ("Cost", "1", [
        ("time_ratio", r"Simulated time / wall-clock time ($>1$: faster than real time)."),
    ]),
]

PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{stix2}
\usepackage[a4paper,margin=2.5cm,headheight=14pt]{geometry}
\usepackage{graphicx,booktabs,longtable,array}
\usepackage[table]{xcolor}
\usepackage[section]{placeins}
\usepackage{enumitem}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{fancyhdr,lastpage}
\usepackage[hidelinks]{hyperref}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\DeclareUnicodeCharacter{00B1}{\ensuremath{\pm}}
\DeclareUnicodeCharacter{00D7}{\ensuremath{\times}}
\DeclareUnicodeCharacter{00F7}{\ensuremath{\div}}
\DeclareUnicodeCharacter{221A}{\ensuremath{\surd}}
\DeclareUnicodeCharacter{03C6}{\ensuremath{\varphi}}
\DeclareUnicodeCharacter{03C9}{\ensuremath{\omega}}
\DeclareUnicodeCharacter{1E8B}{\ensuremath{\dot{x}}}
\DeclareUnicodeCharacter{25B2}{\ensuremath{\blacktriangle}}
\DeclareUnicodeCharacter{25BC}{\ensuremath{\blacktriangledown}}
\DeclareUnicodeCharacter{2264}{\ensuremath{\leq}}
\DeclareUnicodeCharacter{2265}{\ensuremath{\geq}}
\DeclareUnicodeCharacter{2248}{\ensuremath{\approx}}
\DeclareUnicodeCharacter{2192}{\ensuremath{\rightarrow}}
\definecolor{best}{HTML}{CDECCD}
\renewcommand{\topfraction}{0.9}
\renewcommand{\textfraction}{0.1}
\renewcommand{\floatpagefraction}{0.75}
\makeatletter
\setlength{\@fptop}{0pt}
\setlength{\@fpbot}{0pt plus 1fil}
\makeatother
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\pagestyle{fancy}
\fancyhf{}
\lhead{\small\color{gray}<TITLE>}
\cfoot{\small\thepage\ / \pageref{LastPage}}
\renewcommand{\headrulewidth}{0.4pt}
\hypersetup{pdftitle={<TITLE>},pdfcreator={HIVE run\_metric}}
"""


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


def _best_index(values, better: str):
    arr = np.array(values, dtype=float)
    if not np.isfinite(arr).any():
        return None
    if better == "high":
        return int(np.nanargmax(arr))
    if better == "abs":
        return int(np.nanargmin(np.abs(arr)))
    return int(np.nanargmin(arr))


def _pct(key: str) -> float:
    """Scale of a metric in the report: relative errors in % (fractions in
    the CSVs)."""
    return 100.0 if "rel_error" in key else 1.0


def _better_of(key: str) -> str:
    """Direction for any scalar key (per-case table highlight)."""
    if key.startswith(("corr_peak", "time_ratio")):
        return "high"
    if "_std" in key or key.startswith(("rmse", "nrmse")):
        return "low"
    return "abs"


# %% LATEX TEXT

_ESC = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    "|": r"\textbar{}", "<": r"\textless{}", ">": r"\textgreater{}",
}


def _tex(s) -> str:
    """Plain text -> LaTeX: special characters escaped, $...$ kept as math."""
    parts = str(s).split("$")
    return "$".join(p if i % 2 else "".join(_ESC.get(c, c) for c in p)
                    for i, p in enumerate(parts))


def _tt(s) -> str:
    """Metric key or file name in typewriter."""
    return r"\texttt{" + _tex(s) + "}"


def _hdr(s) -> str:
    """Table header cell, lines split at newlines."""
    lines = [r"\bfseries " + _tex(t) for t in str(s).split("\n")]
    return lines[0] if len(lines) == 1 else r"\shortstack{" + r"\\".join(lines) + "}"


def _num_math(v) -> str:
    s = _fmt(v)
    if s == "—":
        return ""
    if "e" in s:
        mant, exp = s.split("e")
        s = rf"{mant}\times 10^{{{int(exp)}}}"
    return s


def _num(v) -> str:
    """Number (3 significant digits) in math mode, --- when missing."""
    s = _num_math(v)
    return f"${s}$" if s else "---"


def _pm(m, s) -> str:
    """mean ± std in math mode (mean alone without std)."""
    a, b = _num_math(m), _num_math(s)
    if not a:
        return "---"
    return f"${a} \\pm {b}$" if b else f"${a}$"


# %% DOCUMENT


class _Tex:
    """LaTeX body under construction; figures written to fig_dir as PDF."""

    def __init__(self, fig_dir: Path):
        self.fig_dir = fig_dir
        self.lines = []
        self.n_fig = 0

    def add(self, s: str):
        self.lines.append(s)

    def section(self, title: str, level: int = 1, clear: bool = False, label: str = None):
        if clear:
            self.add(r"\clearpage")
        elif level == 2:
            self.add(r"\FloatBarrier")  # figures stay in their subsection
        self.add("\\" + ("section" if level == 1 else "subsection") + "{" + _tex(title) + "}"
                 + (rf"\label{{{label}}}" if label else ""))

    def paragraph(self, text: str, raw: bool = False):
        self.add((text if raw else _tex(text)) + "\n")

    def items(self, items: list):
        """Bullet list of LaTeX items."""
        if items:
            self.add(r"\begin{itemize}[itemsep=1pt,topsep=2pt]")
            self.lines += [r"\item " + it for it in items]
            self.add(r"\end{itemize}")

    def figure(self, draw, caption: str, height_in: float):
        """draw(fig, rect) on a figure of the text width; saved as vector PDF."""
        fig = plt.figure(figsize=(TEXT_W_IN, height_in))
        try:
            draw(fig, [0.0, 0.0, 1.0, 1.0])
            self.n_fig += 1
            name = f"fig_{self.n_fig:02d}.pdf"
            fig.savefig(self.fig_dir / name, format="pdf")
        except Exception as e:
            log.error("report: figure '%s' failed: %s", caption[:40], e)
            return
        finally:
            plt.close(fig)
        self.add(r"\begin{figure}[!htbp]\centering")
        self.add(r"\includegraphics{figures/" + name + "}")
        self.add(r"\caption{" + _tex(caption) + "}")
        self.add(r"\end{figure}")

    def table(self, header: list, rows: list, caption: str, highlight=(),
              align: str = None, label: str = None, stretch: float = 1.0):
        """
        Table: a float up to SHORT_TABLE rows, else a long table split over
        pages. header: plain text (newline = new line in the cell); rows:
        LaTeX cells; highlight: {(row, column)} cells.
        """
        if not rows:
            return
        ncol = len(header)
        size = (r"\small" if ncol <= 4 else r"\footnotesize" if ncol <= 7
                else r"\scriptsize" if ncol <= 10 else r"\tiny")
        align = align or "l" + "r" * (ncol - 1)
        head = " & ".join(_hdr(h) for h in header) + r" \\"
        cap = _tex(caption)
        lab = rf"\label{{{label}}}" if label else ""
        body = [" & ".join((r"\cellcolor{best}" + c) if (r, j) in highlight else c
                           for j, c in enumerate(row)) + r" \\"
                for r, row in enumerate(rows)]
        fmt = (size + r"\setlength{\tabcolsep}{4pt}"
               + r"\renewcommand{\arraystretch}{" + f"{stretch}" + "}")
        if len(rows) <= SHORT_TABLE:
            self.add(r"\begin{table}[htbp]\centering" + fmt)
            self.add(r"\caption{" + cap + "}" + lab)
            self.add(r"\begin{tabular}{" + align + "}")
            self.add(r"\toprule " + head + r" \midrule")
            self.lines += body
            self.add(r"\bottomrule")
            self.add(r"\end{tabular}")
            self.add(r"\end{table}")
            return
        self.add("{" + fmt)
        self.add(r"\begin{longtable}{" + align + "}")
        self.add(r"\caption{" + cap + "}" + lab + r"\\")
        self.add(r"\toprule " + head + r" \midrule\endfirsthead")
        self.add(r"\caption[]{" + cap + r" (continued)}\\")
        self.add(r"\toprule " + head + r" \midrule\endhead")
        self.add(r"\bottomrule\endlastfoot")
        self.lines += body
        self.add(r"\end{longtable}}")

    def document(self, title: str) -> str:
        pre = PREAMBLE.replace("<TITLE>", _tex(title))
        return pre + "\\begin{document}\n" + "\n".join(self.lines) + "\n\\end{document}\n"


# %% DRAWINGS (vector, in a rect of the figure)


def _grid(fig, rect, nrows, ncols, left_in=0.55, bottom_in=0.4, top_in=0.2,
          right_in=0.1, hspace=0.45, wspace=0.3, **kw):
    W, H = fig.get_size_inches()
    x0, y0, w, h = rect
    return fig.add_gridspec(
        nrows, ncols,
        left=x0 + left_in / W, right=x0 + w - right_in / W,
        bottom=y0 + bottom_in / H, top=y0 + h - top_in / H,
        hspace=hspace, wspace=wspace, **kw,
    )


def _small(ax, title=None):
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.35)
    if ax.name == "rectilinear":
        ax.ticklabel_format(axis="y", useOffset=False)  # no "1e-5 + 0.999" offset
    if title:
        ax.set_title(title, fontsize=8)


def _window(group_info, t_w, t_c):
    """Valid window of the reference: (t_s, t_e, t_ref, mask, period)."""
    ref = group_info["reference"]
    t_full = ref.dataset["t"].to_numpy()
    t_s, t_e = t_full[0] + t_w, t_full[-1] - t_c
    m = (t_full >= t_s) & (t_full <= t_e)
    T = _mean_period(ref.dataset["x"].to_numpy()[m], t_full[m])
    return t_s, t_e, t_full, m, T


SERIES = (("x", "x [m]", "x"), ("xdot", f"{XD} [m/s]", XD))


def _legend(ax, models, colors, present, ref="reference", ref_ls="-", **kw):
    """Legend with the run tags (line labels stay the full model labels)."""
    handles = [Line2D([], [], color="k", lw=1.1, ls=ref_ls)] if ref else []
    labels = [ref] if ref else []
    for m in models:
        if m in present:
            handles.append(Line2D([], [], color=colors[m], lw=1.2))
            labels.append(_run_tag(models, m))
    ax.legend(handles, labels, fontsize=kw.pop("fontsize", 6.5), **kw)


def _plot_runs(ax, group_info, data, colors, t_s, t_e, col, scale=1.0, ref=True):
    """Reference (black) and model runs of one column over [t_s, t_e]."""
    objs = ([(group_info["reference"], "k", 1.1, "reference")] if ref else []) + [
        (sr, colors[sr.label], 0.8, sr.label) for sr in group_info["models"]
        if sr.label in data["scalars"]]
    for obj, c, lw, lbl in objs:
        if col not in obj.dataset.columns:
            continue
        t = obj.dataset["t"].to_numpy()
        k = (t >= t_s) & (t <= t_e)
        ax.plot(t[k], obj.dataset[col].to_numpy()[k] * scale, color=c, lw=lw,
                alpha=1.0 if c == "k" else 0.9, label=lbl)


def _zoom(ax, t_s, t_e, T):
    if np.isfinite(T):
        mid = 0.5 * (t_s + t_e)
        ax.set_xlim(mid - ZOOM_PERIODS * T / 2, mid + ZOOM_PERIODS * T / 2)


def _draw_series(group_info, data, colors, models, t_w, t_c):
    """x and xdot: valid window and a zoom with the paired peaks."""
    def draw(fig, rect):
        t_s, t_e, _, _, T = _window(group_info, t_w, t_c)
        gs = _grid(fig, rect, 4, 1, hspace=0.5)
        for v, (var, ylab, name) in enumerate(SERIES):
            axes = [fig.add_subplot(gs[2 * v]), fig.add_subplot(gs[2 * v + 1])]
            for ax in axes:
                _plot_runs(ax, group_info, data, colors, t_s, t_e, var)
                ax.set_ylabel(ylab, fontsize=8)
                _small(ax)
            _zoom(axes[1], t_s, t_e, T)
            if data.get("peaks"):
                SimRun._draw_peaks(axes[1], data["peaks"], var)
                if axes[1].get_legend():
                    axes[1].get_legend().remove()
                axes[1].grid(False, axis="x")  # the shaded cycles mark the time
            axes[0].set_title(f"{name}, valid window", fontsize=8)
            axes[1].set_title(f"{name}, zoom on {ZOOM_PERIODS} periods: crests ▲, troughs ▼ "
                              "(reference open black), reference cycles shaded alternately", fontsize=8)
            if v == 0:
                _legend(axes[0], models, colors, data["scalars"], ncol=4, loc="upper right")
        axes[1].set_xlabel("t [s]", fontsize=8)
    return draw


def _draw_power(group_info, data, colors, models, t_w, t_c):
    """Absorbed power, valid window and zoom."""
    def draw(fig, rect):
        t_s, t_e, _, _, T = _window(group_info, t_w, t_c)
        gs = _grid(fig, rect, 2, 1, hspace=0.5)
        panels = [("Pabs", "Pabs [kW]", 1e-3, "absorbed power, valid window"),
                  ("Pabs", "Pabs [kW]", 1e-3, f"absorbed power, zoom on {ZOOM_PERIODS} periods")]
        for i, (col, ylab, scale, title) in enumerate(panels):
            ax = fig.add_subplot(gs[i])
            _plot_runs(ax, group_info, data, colors, t_s, t_e, col, scale)
            if i == 1:
                _zoom(ax, t_s, t_e, T)
            ax.set_ylabel(ylab, fontsize=8)
            _small(ax, title)
            if i == 0:
                _legend(ax, models, colors, data["scalars"], ncol=4, loc="upper right")
        ax.set_xlabel("t [s]", fontsize=8)
    return draw


FORCE_PARTS = ("F_exc", "F_rad", "F_drag")  # hydrodynamic part of F_hyd


def _force_parts(obj):
    """(total, hydrostatic part, hydrodynamic part) of F_hyd [N] for one run;
    the parts are None when the role columns are missing (CFD reference)."""
    ds = obj.dataset
    if "F_hyd" not in ds.columns:
        return None, None, None
    tot = ds["F_hyd"].to_numpy()
    if not all(c in ds.columns for c in FORCE_PARTS):
        return tot, None, None
    dyn = sum(ds[c].to_numpy() for c in FORCE_PARTS)
    return tot, tot - dyn, dyn


def _has_forces(group_info) -> bool:
    return any("F_hyd" in o.dataset.columns
               for o in [group_info["reference"]] + list(group_info["models"]))


def _draw_forces(group_info, data, colors, models, t_w, t_c):
    """Wave elevation at the buoy (the input of the excitation, the same for
    every run: a check), total fluid force (reference and models), its
    hydrostatic and hydrodynamic parts (models), in kN."""
    def draw(fig, rect):
        t_s, t_e, _, _, T = _window(group_info, t_w, t_c)
        gs = _grid(fig, rect, 5, 1, hspace=0.5)
        ax_eta = fig.add_subplot(gs[0])
        _plot_runs(ax_eta, group_info, data, colors, t_s, t_e, "eta")
        ax_eta.set_ylabel("η [m]", fontsize=8)
        _small(ax_eta, "wave elevation η at the buoy (input of the excitation), valid window")
        _legend(ax_eta, models, colors, data["scalars"], ncol=4, loc="upper right")
        objs = [(group_info["reference"], "k", 1.1)] + [
            (sr, colors[sr.label], 0.8) for sr in group_info["models"] if sr.label in data["scalars"]]
        titles = ["total fluid force F_hyd, valid window",
                  f"total fluid force F_hyd, zoom on {ZOOM_PERIODS} periods",
                  "hydrostatic part F_hyd − (F_exc + F_rad + F_drag), zoom",
                  "hydrodynamic part F_exc + F_rad + F_drag, zoom"]
        axes = [fig.add_subplot(gs[i + 1]) for i in range(4)]
        for obj, c, lw in objs:
            parts = _force_parts(obj)
            t = obj.dataset["t"].to_numpy()
            k = (t >= t_s) & (t <= t_e)
            for i, y in enumerate((parts[0], parts[0], parts[1], parts[2])):
                if y is not None:
                    axes[i].plot(t[k], y[k] * 1e-3, color=c, lw=lw, alpha=1.0 if c == "k" else 0.9)
        for i, ax in enumerate(axes):
            if i:
                _zoom(ax, t_s, t_e, T)
            ax.set_ylabel("force [kN]", fontsize=8)
            _small(ax, titles[i])
        axes[-1].set_xlabel("t [s]", fontsize=8)
    return draw


def _draw_spec(data, colors, models):
    """Welch spectra of x and xdot."""
    def draw(fig, rect):
        gs = _grid(fig, rect, 1, 2, wspace=0.3)
        sr = data["spec_ref"]
        w, s = np.asarray(sr["w"]), np.asarray(sr["x"])
        pos = w > 0
        w_pk = w[pos][np.argmax(s[pos])] if pos.any() else 0.0
        for col, (var, unit) in enumerate((("x", "m² s/rad"), ("xdot", "m²/s/rad"))):
            ax = fig.add_subplot(gs[0, col])
            ax.plot(sr["w"], sr[var], color="k", lw=1.1)
            for label, d in data["spec"].items():
                ax.plot(d["w"], d[var], lw=0.8, alpha=0.9, color=colors[label])
            if w_pk > 0:
                ax.set_xlim(0, 4 * w_pk)
            ax.set_ylim(bottom=0)
            ax.set_xlabel("ω [rad/s]", fontsize=8)
            ax.set_ylabel(f"S [{unit}]", fontsize=8)
            _small(ax, f"spectrum of {XD if var == 'xdot' else 'x'}")
            if col == 0:
                _legend(ax, models, colors, data["spec"], fontsize=6, loc="upper right")
    return draw


def _draw_corr(data, colors, T, models):
    """Normalised cross-correlation of x and xdot with the reference."""
    def draw(fig, rect):
        gs = _grid(fig, rect, 1, 2, wspace=0.3)
        cr = data["corr_ref"]
        for col, var in enumerate(("x", "xdot")):
            ax = fig.add_subplot(gs[0, col])
            ax.plot(cr["lag_s"], cr[var], color="k", lw=1.0, ls="--")
            for label, d in data["corr"].items():
                ax.plot(d["lag_s"], d[var], lw=0.8, alpha=0.9, color=colors[label])
            ax.axvline(0, color="0.5", lw=0.6, ls=":")
            if np.isfinite(T):
                ax.set_xlim(-CORR_PERIODS * T, CORR_PERIODS * T)
            ax.set_xlabel("lag [s]", fontsize=8)
            ax.set_ylabel("correlation", fontsize=8)
            _small(ax, f"cross-correlation of {XD if var == 'xdot' else 'x'}")
            if col == 0:
                _legend(ax, models, colors, data["corr"], ref="reference autocorrelation",
                        ref_ls="--", fontsize=6, loc="lower left")
    return draw


def _draw_phase(data, colors, models, per_row=4):
    """Hilbert phase difference distribution, x and xdot, one rose per model,
    circular mean as a radial line."""
    labels = [m for m in models if m in data["phase"]]  # run order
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
        gs = _grid(fig, rect, (n + 1) // 2, 2, left_in=0.55, bottom_in=0.45, top_in=0.45,
                   hspace=0.6, wspace=0.35)
        handles = ([Line2D([], [], color="0.5", marker="o", ls="", ms=3)]
                   + [Line2D([], [], color=colors[m], marker="o", ls="", ms=4) for m in models])
        fig.legend(handles, ["sea states"] + [_run_tag(models, m) for m in models],
                   fontsize=6.5, ncol=min(len(models) + 1, 5), loc="upper center",
                   bbox_to_anchor=(rect[0] + rect[2] / 2, rect[1] + rect[3]), frameon=False)
        for i, (key, lbl, _) in enumerate(SUMMARY_METRICS):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            for j, m in enumerate(models):
                vals = [d["scalars"].get(m, {}).get(key, np.nan) for d in metric_results.values()]
                vals = np.array(vals, dtype=float) * _pct(key)
                vals = vals[np.isfinite(vals)]
                if not vals.size:
                    continue
                ax.scatter(np.full(vals.size, j) + 0.18, vals, s=8, color="0.5", zorder=3)
                mean, std = vals.mean(), vals.std(ddof=1) if vals.size > 1 else 0.0
                ax.errorbar(j, mean, yerr=std, fmt="o", color=colors[m], ms=5, capsize=3, zorder=4)
            if not key.startswith(("corr_peak", "time_ratio", "nrmse", "rmse")):
                ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels([str(j + 1) for j in range(len(models))], fontsize=7)
            if i >= n - 2:
                ax.set_xlabel("model run (Table 1)", fontsize=7)
            ax.set_xlim(-0.5, len(models) - 0.5)
            _small(ax, lbl)
    return draw


def _draw_across_models(metric_results, models, colors):
    """Summary metrics per sea state: model values (colored dots), mean ± std
    over the models (black)."""
    groups = list(metric_results)

    def draw(fig, rect):
        n = len(SUMMARY_METRICS)
        gs = _grid(fig, rect, (n + 1) // 2, 2, left_in=0.55, bottom_in=0.5, top_in=0.45,
                   hspace=0.75, wspace=0.35)
        width = 0.5 / max(len(models), 1)
        for i, (key, lbl, _) in enumerate(SUMMARY_METRICS):
            ax = fig.add_subplot(gs[i // 2, i % 2])
            for j, g in enumerate(groups):
                sc = metric_results[g]["scalars"]
                vals = []
                for k, m in enumerate(models):
                    v = sc.get(m, {}).get(key, np.nan) * _pct(key)
                    if np.isfinite(v):
                        ax.scatter(j + 0.1 + k * width, v, s=10, color=colors[m], zorder=3)
                        vals.append(v)
                if vals:
                    std = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
                    ax.errorbar(j - 0.15, np.mean(vals), yerr=std, fmt="o", color="k",
                                ms=4, capsize=3, zorder=4)
            if not key.startswith(("corr_peak", "time_ratio", "nrmse", "rmse")):
                ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([_short_case(g).replace("_", "\n") for g in groups], fontsize=6)
            ax.set_xlim(-0.6, len(groups) - 0.4)
            _small(ax, lbl)
        handles = ([Line2D([], [], color="k", marker="o", ls="", ms=4)]
                   + [Line2D([], [], color=colors[m], marker="o", ls="", ms=4) for m in models])
        fig.legend(handles, ["mean ± std over the models"] + [_run_tag(models, m) for m in models],
                   fontsize=6.5, ncol=min(len(models) + 1, 5), loc="upper center",
                   bbox_to_anchor=(rect[0] + rect[2] / 2, rect[1] + rect[3]), frameon=False)
    return draw


# error vectors within a case: (title, key pattern with {} = statistic, unit)
CASE_STATS = [
    ("x crest peak error", "peak_crest_error_{}_x", "m"),
    ("x trough peak error", "peak_trough_error_{}_x", "m"),
    (f"{XD} crest peak error", "peak_crest_error_{}_xdot", "m/s"),
    (f"{XD} trough peak error", "peak_trough_error_{}_xdot", "m/s"),
    ("x crest peak, relative error", "peak_crest_rel_error_{}_x", "%"),
    ("x trough peak, relative error", "peak_trough_rel_error_{}_x", "%"),
    (f"{XD} crest peak, relative error", "peak_crest_rel_error_{}_xdot", "%"),
    (f"{XD} trough peak, relative error", "peak_trough_rel_error_{}_xdot", "%"),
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
                    mean, std, mn, mx = (sc.get(key(pattern, st), np.nan) * _pct(pattern)
                                         for st in ("mean", "std", "min", "max"))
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
                   bbox_to_anchor=(rect[0] + rect[2] / 2, rect[1] + rect[3]), frameon=False)
    return draw


def _draw_maps(metric_results, models):
    """Te x Hs maps, rows = metrics, columns = models, one color scale per row."""
    pts = [(d["wave_params"]["Te"], d["wave_params"]["Hs"], g)
           for g, d in metric_results.items() if d.get("wave_params")]
    Te = np.array([p[0] for p in pts])
    Hs = np.array([p[1] for p in pts])

    def draw(fig, rect):
        nm = len(models)
        gs = _grid(fig, rect, len(GRID_METRICS), nm + 1, left_in=0.5, bottom_in=0.45,
                   right_in=0.55, hspace=0.55, wspace=0.15,
                   width_ratios=[1] * nm + [0.06 * max(nm, 2)])
        for r, (key, lbl, signed) in enumerate(GRID_METRICS):
            vals = np.array([[metric_results[g]["scalars"].get(m, {}).get(key, np.nan)
                              for (_, _, g) in pts] for m in models], dtype=float) * _pct(key)
            fin = vals[np.isfinite(vals)]
            if signed:  # centred on 0
                vmax = np.abs(fin).max() if fin.size and np.abs(fin).max() > 0 else 1.0
                vmin, cmap = -vmax, "RdBu_r"
            else:
                vmin, vmax = (fin.min(), fin.max()) if fin.size else (0, 1)
                cmap = "viridis"
            if vmin == vmax:
                vmin, vmax = vmin - 0.5, vmax + 0.5
            sc = None
            for c, m in enumerate(models):
                ax = fig.add_subplot(gs[r, c])
                sc = ax.scatter(Te, Hs, c=vals[c], cmap=cmap, vmin=vmin, vmax=vmax,
                                s=45, edgecolors="k", linewidths=0.4)
                _small(ax, _run_tag(models, m) if r == 0 else None)
                ax.tick_params(labelsize=6)
                if c == 0:
                    ax.set_ylabel(f"{lbl}\nHs [m]", fontsize=7)
                else:
                    ax.set_yticklabels([])
                if r == len(GRID_METRICS) - 1:
                    ax.set_xlabel("Te [s]", fontsize=7)
            if sc is not None:
                cb = fig.colorbar(sc, cax=fig.add_subplot(gs[r, nm]))
                cb.ax.tick_params(labelsize=6)
    return draw


def _draw_sea_states(metric_results):
    """Te x Hs grid colored by steepness, and the sea states in the Le Mehaute diagram."""
    wps = [d["wave_params"] for d in metric_results.values() if d.get("wave_params")]
    group = {"label": "sea states",
             "Te": np.array([w["Te"] for w in wps], dtype=float),
             "Hs": np.array([w["Hs"] for w in wps], dtype=float),
             "depth": [w.get("water_depth") for w in wps]}

    def draw(fig, rect):
        gs = _grid(fig, rect, 1, 3, left_in=0.5, bottom_in=0.45, right_in=0.5,
                   wspace=0.35, width_ratios=[1, 1, 0.05])
        norm = eps_norm([group])
        sc = draw_ss_grid(fig.add_subplot(gs[0, 0]), [group], norm, fontsize=6)
        draw_mehaute(fig.add_subplot(gs[0, 1]), [group], norm, fontsize=6)
        cb = fig.colorbar(sc, cax=fig.add_subplot(gs[0, 2]))
        cb.set_label("steepness Hs / (g Te²)", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        for ax in fig.axes[:2]:
            ax.tick_params(labelsize=6)
    return draw


# %% CONTENT


def _run_tag(models: list, m: str) -> str:
    """Short name of a model run: its number in Table 1 and the model name."""
    return f"{models.index(m) + 1}: {m.split(' | ')[0]}"


def _run_header(models: list, m: str) -> str:
    """Table header of a model run: run number, model name (solver in Table 1)."""
    return f"run {models.index(m) + 1}\n" + _split_name(m.split(" | ")[0])


def _split_name(name: str, width: int = 12) -> str:
    """Long model name over several header lines, cut after underscores."""
    lines, cur = [], ""
    for part in name.split("_"):
        piece = part if not cur else "_" + part
        if cur and len(cur) + len(piece) > width:
            lines.append(cur + "_")
            cur = part
        else:
            cur += piece
    return "\n".join(lines + [cur])


def _models_of(metric_results):
    return sorted({l for d in metric_results.values() for l in d["scalars"]})


def _cover(doc, info, metric_results):
    doc.add(r"\thispagestyle{empty}")
    doc.add(r"\begin{center}")
    doc.add(r"{\LARGE\bfseries HIVE --- model validation report}\\[8pt]")
    doc.add(r"{\Large " + _tex(info.get("validated_case", "")) + r"}")
    doc.add(r"\end{center}")
    doc.add(r"\vspace{1em}")
    rows = [
        ("Metric config", info.get("config", "")),
        ("Reference", info.get("reference", "")),
        ("Sea states", str(len(metric_results))),
        ("Models", str(len(_models_of(metric_results)))),
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Code (git)", _git_commit()),
    ]
    doc.add(r"\begin{tabular}{@{}ll@{}}")
    doc.lines += [r"\textbf{" + _tex(k) + "} & " + _tex(v) + r" \\" for k, v in rows]
    doc.add(r"\end{tabular}")
    doc.add(r"\vspace{1em}\hrule\vspace{1em}")
    doc.add(r"\setcounter{tocdepth}{1}\tableofcontents")  # sections only: it grows with the cases
    doc.add(r"\clearpage")


def _setup(doc, info, metric_results, models, colors):
    doc.section("Setup")
    ref = info.get("reference", "cfd")
    ref_txt = "the CFD simulation of each sea state" if ref == "cfd" else f"the simulation of {ref}"
    doc.paragraph(
        f"This report compares {len(models)} model run(s) against {ref_txt}, on "
        f"{len(metric_results)} sea state(s). Every metric is computed on the valid window: "
        f"{info.get('t_warmup', 0):.1f} s of warm-up are cut at the start and "
        f"{info.get('t_causal', 0):.1f} s at the end (causal margin of the models). "
        f"Metrics are computed on the displacement x and velocity {XD} of the body, plus the mean "
        "absorbed power and the solver speed. Their definitions are in Appendix B, the inputs of "
        "the runs in Appendix C; every value of this report is also in the CSV files of the "
        "metric folder (relative errors as fractions there, in % in this report)."
    )
    for i, m in enumerate(models):
        r, g, b = colors[m][:3]
        doc.add(rf"\definecolor{{run{i + 1}}}{{rgb}}{{{r:.3f},{g:.3f},{b:.3f}}}")
    doc.table(
        ["Run", "Color", "Model", "Solver (method, dt, interpolation)"],
        [[str(i + 1), rf"\textcolor{{run{i + 1}}}{{\rule{{1.6em}}{{0.9ex}}}}",
          _tex(m.split(" | ")[0]), _tex(m.split(" | ", 1)[1] if " | " in m else "")]
         for i, m in enumerate(models)],
        "Model runs compared (model and solver). The run numbers and colors label the models "
        "in the figures and tables.",
        align=r"r c l p{0.55\textwidth}", label="tab:runs",
    )
    rows = []
    for g, d in metric_results.items():
        wp = d.get("wave_params") or {}
        parts = {p[0]: p[1:] for p in g.split("_") if p[:1] in ("d", "k")}
        rows.append([_tex(_short_case(g)), _num(wp.get("Hs")), _num(wp.get("Te")),
                     _tex(parts.get("d", "—")), _tex(parts.get("k", "—"))])
    doc.table(["Sea state", "Hs [m]", "Te [s]", "PTO damping [N s/m]", "PTO stiffness [N/m]"],
              rows, "Sea states: measured significant height and energy period, PTO coefficients.")
    if any(d.get("wave_params") for d in metric_results.values()):
        doc.figure(_draw_sea_states(metric_results),
                   "Sea states. Left: Te × Hs plane colored by the steepness Hs/(g Te²) "
                   "(grey: above the breaking limit). Right: the sea states in the wave theory "
                   "diagram after Le Méhauté (1976), with Hs and Te standing in for H and T of "
                   "a regular wave (indicative only); deep water is placed at the right edge.",
                   height_in=3.0)


def _summary(doc, metric_results, models):
    doc.section("Summary")
    n_cases = len(metric_results)
    per_model = {m: pd.DataFrame([d["scalars"][m] for d in metric_results.values()
                                  if m in d["scalars"]]) for m in models}
    stats = {m: {k: _mean_std(df[k] * _pct(k)) if k in df else (np.nan, np.nan)
                 for k, _, _ in SUMMARY_METRICS} for m, df in per_model.items()}
    over = f"over the {n_cases} sea states" if n_cases > 1 else "on the sea state"
    # diverged runs (run_validate stopped them): no metric, left out of the means
    diverged = [(m, g, d["scalars"][m]["t_diverged"]) for g, d in metric_results.items()
                for m in models if d["scalars"].get(m, {}).get("diverged")]
    if diverged:
        doc.paragraph(
            r"\emph{" + _tex(
                "Diverged simulations (stopped by run_validate, no metric; the means are over "
                "the other sea states): " + "; ".join(
                    f"run {_run_tag(models, m)} on {_short_case(g)} at t = {t:.1f} s"
                    for m, g, t in diverged) + ".").replace(r"\_", r"\_\allowbreak{}") + "}", raw=True)
    failed = [m for m in models if not np.isfinite(stats[m]["nrmse_true_x"][0])]
    if failed:
        doc.paragraph(
            r"\emph{" + _tex(
                "No valid fit metric for: " + ", ".join(_run_tag(models, m) for m in failed)
                + ". Its simulation has NaN values in the valid window (diverged or stopped): "
                "check the run_validate log. It is shown as --- in the tables.") + "}", raw=True)
    rows, hl = [], set()
    for r, (key, lbl, better) in enumerate(SUMMARY_METRICS):
        rows.append([_tex(lbl)] + [_pm(*stats[m][key]) for m in models])
        i = _best_index([stats[m][key][0] for m in models], better)
        if i is not None and len(models) > 1:
            hl.add((r, i + 1))
    doc.table(["Metric"] + [_run_header(models, m) for m in models], rows,
              f"Main metrics per model, mean ± std {over}. Green: best model (smallest NRMSE_true / "
              "NRMSE_rge / RMSE, closest to 0 for signed errors, largest correlation and time ratio). "
              "All metrics: model_stats.csv, and Appendix A per sea state.", hl)


def _case_text(group, data) -> str:
    """One paragraph on a sea state (LaTeX)."""
    sc = data["scalars"]
    models = list(sc)
    wp = data.get("wave_params") or {}
    txt = (_tex(f"Case {group}: Hs = ") + _num(wp.get("Hs")) + " m, Te = "
           + _num(wp.get("Te")) + " s. ")
    i = _best_index([sc[m].get("nrmse_true_x", np.nan) for m in models], "low")
    if i is not None:
        txt += (_tex(f"Best displacement fit: {models[i]} (NRMSE_true x ")
                + _num(sc[models[i]]["nrmse_true_x"]) + "). ")
    pw = [sc[m].get("rel_error_mean_Pabs", np.nan) for m in models]
    if np.isfinite(pw).any():
        txt += (r"Mean power error from " + _num(np.nanmin(pw) * 100) + r"\,\% to "
                + _num(np.nanmax(pw) * 100) + r"\,\% over the models.")
    return txt


def _cases(metric_results, groups):
    """Sea states with results and time series, in order."""
    return [g for g, d in metric_results.items() if d["scalars"] and g in groups]


def _time_series(doc, metric_results, groups, models, colors, t_w, t_c):
    doc.section("Time series", label="sec:ts")
    doc.paragraph(
        r"One subsection per sea state: displacement x and velocity $\dot{x}$ over the valid "
        r"window, with a zoom on the paired peaks used by the peak metrics "
        r"(Section~\ref{sec:peaks}); the Welch spectra; the absorbed power.", raw=True)
    for group in _cases(metric_results, groups):
        data = metric_results[group]
        n = len(doc.lines)
        try:
            doc.section(f"Sea state {_short_case(group)}", level=2)
            doc.paragraph(_case_text(group, data), raw=True)
            doc.figure(_draw_series(groups[group], data, colors, models, t_w, t_c),
                       f"{_short_case(group)}: displacement x and velocity {XD}, valid window and "
                       "zoom with the paired peaks.", height_in=7.6)
            if data.get("spec_ref") is not None and data.get("spec"):
                doc.figure(_draw_spec(data, colors, models),
                           f"{_short_case(group)}: Welch spectra of x and {XD} "
                           f"({WELCH_SEGMENT_S:.0f} s segments).", height_in=2.5)
            doc.figure(_draw_power(groups[group], data, colors, models, t_w, t_c),
                       f"{_short_case(group)}: absorbed power, valid window and zoom.", height_in=3.6)
        except Exception as e:
            log.error("report: time series of %s failed: %s", group, e)
            del doc.lines[n:]  # no half-written subsection


FORCE_ROWS = [  # (label, part, statistic): values in kN
    ("F_hyd, mean", "tot", np.mean),
    ("F_hyd, std", "tot", np.std),
    ("hydrostatic part, std", "hs", np.std),
    ("hydrodynamic part, std", "hd", np.std),
    ("F_exc, std", "F_exc", np.std),
    ("F_rad, std", "F_rad", np.std),
    ("F_drag, std", "F_drag", np.std),
]


def _force_table_rows(group_info, data, models, t_w, t_c):
    """Rows of the force table (columns: reference, then the runs), kN."""
    t_s, t_e = _window(group_info, t_w, t_c)[:2]
    objs = [group_info["reference"]] + [sr for m in models for sr in group_info["models"]
                                        if sr.label == m and m in data["scalars"]]
    cols = []
    for obj in objs:
        t = obj.dataset["t"].to_numpy()
        k = (t >= t_s) & (t <= t_e)
        tot, hs, hd = _force_parts(obj)
        p = {"tot": tot, "hs": hs, "hd": hd}
        for c in FORCE_PARTS:
            p[c] = obj.dataset[c].to_numpy() if c in obj.dataset.columns else None
        cols.append([fn(p[part][k]) * 1e-3 if p[part] is not None else np.nan
                     for _, part, fn in FORCE_ROWS])
    rows = [[_tex(lbl)] + [_num(c[r]) for c in cols] for r, (lbl, _, _) in enumerate(FORCE_ROWS)]
    return rows, objs


def _forces(doc, metric_results, groups, models, colors, t_w, t_c):
    cases = [g for g in _cases(metric_results, groups) if _has_forces(groups[g])]
    if not cases:
        return
    doc.section("Hydrodynamic force")
    doc.paragraph(
        r"Total fluid force on the buoy $F_\mathrm{hyd}$ (pressure and viscous, including the "
        r"buoyancy at rest $mg$), the quantity the CFD gives. In the models it is the sum of a "
        r"hydrostatic part ($F_\mathrm{static} + mg$, restoring and buoyancy) and a hydrodynamic "
        r"part (excitation $F_\mathrm{exc}$, radiation $F_\mathrm{rad}$ and drag "
        r"$F_\mathrm{drag}$). The CFD total is not split: only the totals compare directly.",
        raw=True)
    for group in cases:
        data = metric_results[group]
        n = len(doc.lines)
        try:
            doc.section(f"Sea state {_short_case(group)}", level=2)
            rows, objs = _force_table_rows(groups[group], data, models, t_w, t_c)
            header = ["Force [kN]", "reference"] + [
                _run_header(models, o.label) for o in objs[1:]]
            doc.table(header, rows, f"{_short_case(group)}: mean and standard deviation of the "
                      "fluid force and of its parts over the valid window, in kN (--- : not "
                      "available, the CFD gives the total only).")
            doc.figure(_draw_forces(groups[group], data, colors, models, t_w, t_c),
                       f"{_short_case(group)}: total fluid force (reference and models), and its "
                       "hydrostatic and hydrodynamic parts in the models; on top, the wave elevation at the "
                       "buoy (the same input for every run: a check).", height_in=8.4)
        except Exception as e:
            log.error("report: forces of %s failed: %s", group, e)
            del doc.lines[n:]


PHASE_ROWS = [  # (key pattern with {} = x or xdot, label)
    ("phase_lag_s_{}", "cross-correlation lag [s]"),
    ("corr_peak_{}", "correlation peak"),
    ("phase_mean_deg_{}", "Hilbert phase, circular mean [deg]"),
    ("phase_std_deg_{}", "Hilbert phase, circular std [deg]"),
]


def _phase(doc, metric_results, groups, models, colors, t_w, t_c):
    doc.section("Phase and lag")
    doc.paragraph(
        "Two views of the timing error, + = model lags. The cross-correlation gives one time "
        "shift for the whole record (lag of the highest correlation) and how alike the shapes are "
        "once shifted (correlation peak). The Hilbert transform gives the phase difference at "
        "every instant: its circular mean is the average lag in degrees, its circular std how "
        "steady the lag is.")
    for group in _cases(metric_results, groups):
        data = metric_results[group]
        sc = data["scalars"]
        runs = [m for m in models if m in sc]
        n = len(doc.lines)
        try:
            doc.section(f"Sea state {_short_case(group)}", level=2)
            rows, hl = [], set()
            for var, name in (("x", "x"), ("xdot", XD)):
                for pattern, lbl in PHASE_ROWS:
                    key = pattern.format(var)
                    vals = [sc[m].get(key, np.nan) for m in runs]
                    i = _best_index(vals, _better_of(key))
                    if i is not None and len(runs) > 1:
                        hl.add((len(rows), i + 1))
                    rows.append([_tex(f"{name}: {lbl}")] + [_num(v) for v in vals])
            doc.table(["Metric"] + [_run_header(models, m) for m in runs], rows,
                      f"Phase and lag metrics of {_short_case(group)}. Green: best model per row.", hl)
            if data.get("corr"):
                T = _window(groups[group], t_w, t_c)[4]
                doc.figure(_draw_corr(data, colors, T, models),
                           f"{_short_case(group)}: normalised cross-correlation with the reference "
                           f"(± {CORR_PERIODS} periods; dashed: reference autocorrelation).",
                           height_in=2.5)
            if data.get("phase"):
                draw, h = _draw_phase(data, colors, models)
                doc.figure(draw, f"{_short_case(group)}: instantaneous (Hilbert) phase difference, "
                           f"distribution over the valid window minus {PHASE_EDGE_PERIODS} periods "
                           "at each end; black line: circular mean.", height_in=h)
        except Exception as e:
            log.error("report: phase of %s failed: %s", group, e)
            del doc.lines[n:]


def _peaks(doc, metric_results, models, colors):
    doc.section("Peak errors", label="sec:peaks")
    doc.paragraph(
        r"Distribution of the per-peak errors of x and $\dot{x}$ (crests and troughs) within each "
        r"sea state, in physical units (absolute) and in \% of the mean reference peak of the sea "
        r"state (relative). Per model and sea state: line = mean, band = $\pm$ std, whiskers = min "
        r"and max. The paired peaks are shown in the zooms of Section~\ref{sec:ts}.", raw=True)
    doc.figure(_draw_case_stats(metric_results, models, colors),
               "Per-peak error statistics within each sea state, per model run (Table 1): thick "
               "line = mean, box = ± std, thin vertical line = min to max.", height_in=7.6)


def _across_sea_states(doc, metric_results, models, colors):
    doc.section("Across sea states")
    if len(metric_results) < 2:
        doc.paragraph("One sea state only: no comparison across sea states.")
        return
    doc.paragraph(
        "How each model performs over the sea states. Grey dots: the value of each sea state; "
        "colored marker and bar: mean ± std over the sea states (the values of Table 3).")
    doc.figure(_draw_across(metric_results, models, colors),
               "Main metrics over the sea states, per model run (Table 1).", height_in=8.6)
    if sum(1 for d in metric_results.values() if d.get("wave_params")) >= 2:
        doc.paragraph("The same metrics placed on the Te × Hs plane of the sea states.")
        doc.figure(_draw_maps(metric_results, models),
                   "Te × Hs maps: one row per metric (one color scale per row, centred on 0 for "
                   "signed errors), one column per model run.",
                   height_in=1.0 + 1.9 * len(GRID_METRICS))


def _across_models(doc, metric_results, models, colors):
    doc.section("Across models")
    doc.paragraph(
        "How hard each sea state is for all the models: per sea state, the value of each model "
        "(colored dots) and the mean ± std over the models (black).")
    doc.figure(_draw_across_models(metric_results, models, colors),
               "Main metrics per sea state, over the model runs (Table 1).", height_in=8.6)
    cases = list(metric_results)
    for k0 in range(0, len(cases), 5):  # at most 5 sea states per table
        chunk = cases[k0:k0 + 5]
        rows = []
        for key, lbl, _ in SUMMARY_METRICS:
            row = [_tex(lbl)]
            for g in chunk:
                df = pd.DataFrame(list(metric_results[g]["scalars"].values()))
                row.append(_pm(*_mean_std(df[key] * _pct(key))) if key in df else "---")
            rows.append(row)
        doc.table(["Metric"] + [_short_case(g).replace("_", "\n") for g in chunk], rows,
                  "Main metrics per sea state, mean ± std over the models. All metrics: "
                  "case_stats.csv.")


def _appendix_tables(doc, metric_results, groups, models):
    doc.section("All metrics per sea state")
    doc.paragraph(
        "Every scalar metric of each sea state (definitions in Appendix B), as in its "
        "scalar_<sea state>.csv (relative errors in % here, fractions in the CSV). The reference "
        "column holds the statistics of its power and PTO force. Green: best model per row (not "
        "for the signal statistics).")
    for group in metric_results:
        data = metric_results[group]
        sc = data["scalars"]
        if not sc:
            continue
        runs = [m for m in models if m in sc]
        doc.section(f"Sea state {_short_case(group)}", level=2)
        div = [m for m in runs if sc[m].get("diverged")]
        if div:
            doc.paragraph(r"\emph{" + _tex("Diverged, no metric (---): " + "; ".join(
                f"run {_run_tag(models, m)} at t = {sc[m]['t_diverged']:.1f} s" for m in div)
                + ".") + "}", raw=True)
        df = pd.DataFrame({"reference": data.get("ref_scalars", {}), **sc})  # rows = metrics
        df = df.drop(index=["diverged", "t_diverged"], errors="ignore")[["reference"] + runs]
        hl = set()
        for r, key in enumerate(df.index):
            if key.startswith(("Pabs_", "fpto_")):
                continue  # signal statistics: compared with the reference, no "best"
            i = _best_index(list(df.loc[key, runs].to_numpy(dtype=float)), _better_of(key))
            if i is not None and len(runs) > 1:
                hl.add((r, i + 2))
        doc.table(["Metric", "reference"] + [_run_header(models, c) for c in runs],
                  [[_tt(k) + (r" [\%]" if _pct(k) != 1 else "")]
                   + [_num(v * _pct(k)) for v in df.loc[k]] for k in df.index],
                  f"All scalar metrics of {group}.", hl, stretch=0.9)


def _appendix(doc):
    doc.section("Metrics")
    doc.paragraph(
        r"\{tag\}: \texttt{x} (displacement, m) or \texttt{xdot} (velocity, m/s). \{side\}: "
        r"\texttt{crest} or \texttt{trough}. \{stat\}: \texttt{mean}, \texttt{std}, \texttt{min}, "
        r"\texttt{max}. Every metric is computed on the valid window (warm-up and causal end cut), "
        r"the errors on the coarser of the model and reference time grids. Std within a sea state: "
        r"population std; across sea states or models: sample std.", raw=True)

    doc.section("Per model and sea state (scalar_<sea state>.csv, 58 per model)", level=2)
    for title, count, items in CATALOGUE_MODEL:
        doc.add(r"\paragraph{" + _tex(title) + " (" + count + ")}")
        doc.add(r"\begin{description}[style=nextline,leftmargin=1.5em,itemsep=2pt,"
                r"font=\normalfont\ttfamily\small]")
        doc.lines += [r"\item[" + _tex(k) + "] " + v for k, v in items]
        doc.add(r"\end{description}")
    doc.paragraph(r"\emph{The row `reference' of the CSV holds the \texttt{Pabs\_\{stat\}} and "
                  r"\texttt{fpto\_\{stat\}} of the reference, for comparison.}", raw=True)
    doc.section("Per model across sea states (model_stats.csv)", level=2)
    doc.paragraph(r"For every metric above: \texttt{\{metric\}\_mean} and \texttt{\{metric\}\_std} "
                  r"over the sea states (116 columns). Rows: the models, and the reference (its "
                  r"power and force statistics).", raw=True)
    doc.section("Per sea state across models (case_stats.csv)", level=2)
    doc.paragraph(r"For every metric above: \texttt{\{metric\}\_mean} and \texttt{\{metric\}\_std} "
                  r"over the models of the sea state: how hard each sea state is for all models. "
                  r"Rows: the sea states.", raw=True)
    doc.section("Other outputs per sea state", level=2)
    doc.items([_tt(k) + ": " + _tex(v) for k, v in [
        ("cross_corr_<sea state>.csv", "normalised cross-correlation vs lag, with the reference autocorrelation"),
        ("inst_phase_<sea state>.csv", "instantaneous phase difference vs time"),
        ("peaks_<sea state>.csv", "every paired peak: cycle start, peak times, heights, error"),
        ("spectrum_<sea state>.csv",
         f"Welch spectra of x and {XD} (Hann window, {WELCH_SEGMENT_S:.0f} s segments, 50 % overlap)"),
    ]])


def _inputs(doc, info):
    """Appendix C: the input files of the runs, verbatim."""
    run_dir = info.get("run_dir")
    if run_dir is None:
        return
    run_dir = Path(run_dir)
    files = [(f"Metric config ({info.get('config', '')})", run_dir / str(info.get("config", ""))),
             ("Validation config", run_dir / f"{info.get('validated_case', '')}.json")]
    files += [(f"Model {f.parent.name}", f) for f in sorted((run_dir / "models").glob("*/model.json"))]
    files = [(t, f) for t, f in files if f.is_file()]
    if not files:
        return
    doc.section("Inputs")
    doc.paragraph("The input files of the runs, as copied in the validated case folder.")
    for title, f in files:
        txt = f.read_text(encoding="utf-8", errors="replace").replace("\t", "  ")
        txt = txt.encode("ascii", errors="replace").decode()  # verbatim: ASCII only
        doc.add(r"\paragraph{" + _tex(title) + "}")
        doc.add(r"{\footnotesize")
        doc.add(r"\begin{verbatim}")
        doc.add("\n".join(_wrap(line) for line in txt.rstrip().splitlines()))
        doc.add(r"\end{verbatim}}")


def _wrap(line: str, width: int = 95) -> str:
    """Verbatim line cut at width characters (continuation indented)."""
    parts = [line[:width]] + ["    " + line[i:i + width - 4] for i in range(width, len(line), width - 4)]
    return "\n".join(parts)


def _build(doc, metric_results, groups, info):
    models = _models_of(metric_results)
    cmap = plt.cm.tab10
    colors = {m: cmap(i % 10) for i, m in enumerate(models)}
    t_w, t_c = info.get("t_warmup", 0.0), info.get("t_causal", 0.0)
    _cover(doc, info, metric_results)
    _setup(doc, info, metric_results, models, colors)
    _summary(doc, metric_results, models)
    _across_sea_states(doc, metric_results, models, colors)  # overview before the per-case detail
    _across_models(doc, metric_results, models, colors)
    _time_series(doc, metric_results, groups, models, colors, t_w, t_c)
    _forces(doc, metric_results, groups, models, colors, t_w, t_c)
    _phase(doc, metric_results, groups, models, colors, t_w, t_c)
    _peaks(doc, metric_results, models, colors)
    doc.add(r"\appendix")
    _appendix_tables(doc, metric_results, groups, models)
    _appendix(doc)
    _inputs(doc, info)


# %% COMPILE


def _compile(tex_path: Path) -> bool:
    """pdflatex until the contents and page references are settled."""
    exe = shutil.which("pdflatex")
    if exe is None:
        log.warning("pdflatex not found (install MiKTeX or TeX Live): only %s written", tex_path)
        return False
    for run in range(PDFLATEX_RUNS):
        try:
            res = subprocess.run(
                [exe, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
                cwd=tex_path.parent, capture_output=True, text=True, errors="replace", timeout=600,
            )
        except subprocess.TimeoutExpired:
            log.warning("pdflatex timed out: see %s", tex_path.with_suffix(".log"))
            return False
        if res.returncode != 0:
            errors = [l for l in res.stdout.splitlines() if l.startswith("!")]
            log.warning("pdflatex failed (%s): see %s", "; ".join(errors[:3]) or "no message",
                        tex_path.with_suffix(".log"))
            return False
        log_txt = tex_path.with_suffix(".log").read_text(encoding="latin-1", errors="replace")
        if run >= 1 and "Rerun to get" not in log_txt and "may have changed" not in log_txt:
            break
    return True


# %% MAIN


def build_report(metric_results: dict, groups: dict, pdf_path: Path, info: dict):
    """
    Write the LaTeX report (pdf_path.parent / "report": report.tex, figures/)
    and compile it to pdf_path. groups: the metric groups ({group:
    {"reference", "models"}}, as given to Metric.compute_all) for the time
    series. info: validated_case, config, reference, t_warmup, t_causal,
    run_dir (validated case folder, for the inputs appendix).
    """
    if not metric_results:
        log.warning("No metric results: no report")
        return
    tex_dir = pdf_path.parent / "report"
    if tex_dir.exists():
        rmtree_retry(tex_dir)
    fig_dir = tex_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    title = f"HIVE validation report — {info.get('validated_case', '')}"
    doc = _Tex(fig_dir)
    with plt.rc_context(FIG_RC):
        _build(doc, metric_results, groups, info)
    tex_path = tex_dir / "report.tex"
    tex_path.write_text(doc.document(title), encoding="utf-8")
    log.info("Saved: %s (%d figures)", tex_path.relative_to(pdf_path.parent), doc.n_fig)
    if _compile(tex_path):
        shutil.copyfile(tex_path.with_suffix(".pdf"), pdf_path)
        log.info("Saved: %s", pdf_path.name)
