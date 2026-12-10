import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from source.classes.DDFeed import SPLITS
from source.classes.MetricReport import (
    FIG_RC,
    SUMMARY_METRICS,
    _Tex,
    _better_of,
    _best_index,
    _compile,
    _git_commit,
    _mean_std,
    _num,
    _pct,
    _pm,
    _short_case,
    _tex,
    _tt,
)
from source.function.fs_utils import rmtree_retry

"""
# -------------------------------------------------------------------------
# Name:            IdentifyReport.py
# Description:     PDF report of a run_identify run of the surrogate scheme,
#                  written as a LaTeX document (identification/report/
#                  report.tex, figures as vector PDF in report/figures/) and
#                  compiled with pdflatex into identification/report.pdf.
#                  Same document machinery as MetricReport (_Tex, _compile):
#                    title page (case, model, structure, date, git commit)
#                    1 Setup            structure, data splits, search space
#                    2 Summary          best trial, costs, HIVE metrics
#                    3 Hyperparameter search  costs per trial and per
#                                       hyperparameter, best trials, failures
#                    4 One-step fit     target vs prediction per split
#                    5 Simulated response  x vs CFD per case, HIVE metrics
#                    6 Learned model    largest terms of the learner
#                    Appendix A          all trials
#                    Appendix B          inputs (identify config, model.json)
#                  Without pdflatex only the .tex and figures are written.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

SPLIT_COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}
GROUP_NAMES = {"test": "test", "train_validation": "train + validation"}
FIT_WINDOW_S = 60.0  # time window of the one-step and response figures [s]
CASES_PER_FIGURE = 4  # response figure: panels per figure
TOP_TRIALS = 10  # best trials table
TOP_TERMS = 15  # learned model: largest terms
CASE_METRICS = [  # per-case table of the simulated response: (key, label)
    ("nrmse_true_x", "NRMSE_true x"),
    ("nrmse_true_xdot", "NRMSE_true ẋ"),
    ("offset_x", "offset x [m]"),
    ("phase_mean_deg_x", "phase x [deg]"),
    ("corr_peak_x", "corr. peak x"),
    ("rel_error_mean_Pabs", "mean power error [%]"),
]


# %% HELPERS


def _cost_name(result) -> str:
    return "simulated x NRMSE" if result["cost"] == "response" else "one-step NRMSE"


def _short_param(name: str) -> str:
    """Hyperparameter name without the 'specific.' prefix."""
    return name.replace("specific.", "")


def _val(v) -> str:
    """Hyperparameter value: number or text."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return _num(v)
    return _tex(v)


def _finite(v) -> bool:
    try:
        return bool(np.isfinite(float(v)))
    except (TypeError, ValueError):
        return False


def _wrap(line: str, width: int = 95) -> str:
    """Verbatim line cut at width characters (continuation indented)."""
    parts = [line[:width]] + ["    " + line[i:i + width - 4] for i in range(width, len(line), width - 4)]
    return "\n".join(parts)


def _cell(v) -> str:
    """Cost cell: number, inf (diverged) or --- (not computed)."""
    return "inf" if v is not None and not _finite(v) else _num(v)


# %% DRAWINGS (draw(fig, rect), as MetricReport)


def _draw_search(result, trials):
    ok = [r for r in trials if r["status"] == "ok"]
    b = result["best"]

    def draw(fig, rect):
        axs = fig.subplots(1, 2)
        n = [r["number"] for r in ok]
        for split, c in SPLIT_COLORS.items():
            axs[0].plot(n, [r[f"cost_{split}"] for r in ok], "o", ms=3.5, color=c, label=split)
        failed = [r["number"] for r in trials if r["status"] != "ok"]
        if failed:
            y0 = min(r[f"cost_{s}"] for r in ok for s in SPLITS)
            axs[0].plot(failed, [y0] * len(failed), "x", ms=4, color="0.55", label="failed")
        axs[0].axvline(b["number"], color="0.4", ls="--", lw=0.8, label=f"best ({b['number']})")
        axs[0].set_yscale("log")
        axs[0].set_xlabel("trial")
        axs[0].set_ylabel(_cost_name(result))
        axs[0].legend(fontsize=7)
        v = [r["cost_validation"] for r in ok]
        t = [r["cost_test"] for r in ok]
        axs[1].plot(v, t, "o", ms=3.5, color=SPLIT_COLORS["test"])
        axs[1].plot(b["cost_validation"], b["cost_test"], "o", ms=8, mfc="none", color="0.2", label="best")
        lim = [min(v + t), max(v + t)]
        axs[1].plot(lim, lim, color="0.5", ls="--", lw=0.8)
        axs[1].set_xscale("log")
        axs[1].set_yscale("log")
        axs[1].set_xlabel(f"validation {_cost_name(result)}")
        axs[1].set_ylabel(f"test {_cost_name(result)}")
        axs[1].legend(fontsize=7)
        for ax in axs:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()

    return draw


def _draw_hyperparameters(result, trials, names):
    ok = [r for r in trials if r["status"] == "ok"]

    def draw(fig, rect):
        axs = np.atleast_1d(fig.subplots(1, len(names)))
        for ax, name in zip(axs, names):
            # grid values are discrete: one position per value (numbers sorted)
            vals = [r["params"][name] for r in ok]
            numeric = all(isinstance(v, (int, float)) for v in vals)
            cats = sorted(set(vals)) if numeric else sorted({str(v) for v in vals})
            xs = [cats.index(v if numeric else str(v)) for v in vals]
            for split in ("validation", "test"):
                ax.plot(xs, [r[f"cost_{split}"] for r in ok], "o", ms=3.5, alpha=0.75,
                        color=SPLIT_COLORS[split], label=split)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([f"{c:g}" if numeric else c for c in cats])
            ax.set_xlim(-0.5, len(cats) - 0.5)
            ax.set_yscale("log")
            ax.set_xlabel(_short_param(name), fontsize=8)
            ax.grid(True, alpha=0.3)
        axs[0].set_ylabel(_cost_name(result))
        axs[0].legend(fontsize=7)
        fig.tight_layout()

    return draw


def _draw_parallel(result, trials, names):
    """Parallel coordinates: one axis per searched hyperparameter and the
    validation cost, one line per trial colored by its cost (dark = low),
    best trial in black, failed trials dashed grey at the top of the cost."""
    import matplotlib
    from matplotlib import cm, colors as mcolors

    ok = [r for r in trials if r["status"] == "ok"]
    failed = [r for r in trials if r["status"] != "ok"]
    costs = np.array([r["cost_validation"] for r in ok], dtype=float)
    if costs.min() > 0 and costs.max() > costs.min():
        norm = mcolors.LogNorm(costs.min(), costs.max())
    else:  # one trial, or a zero cost
        norm = mcolors.Normalize(costs.min(), costs.max() + 1e-12)
    cmap = matplotlib.colormaps["Blues_r"]

    axes = []  # per axis: (label, position function, tick (pos, text) list)
    for n in names:
        vals = [r["params"][n] for r in trials]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals)
        if numeric and len(set(vals)) > 1:
            lo, hi = min(vals), max(vals)
            ticks = [(0.0, f"{lo:g}"), (1.0, f"{hi:g}")]
            axes.append((_short_param(n), lambda v, lo=lo, hi=hi: (v - lo) / (hi - lo), ticks))
        else:
            cats = sorted(set(vals), key=lambda v: (str(type(v)), v)) if numeric else sorted({str(v) for v in vals})
            pos = {c: (i / (len(cats) - 1) if len(cats) > 1 else 0.5) for i, c in enumerate(cats)}
            key = (lambda v: v) if numeric else str
            axes.append((_short_param(n), lambda v, pos=pos, key=key: pos[key(v)],
                         [(pos[c], f"{c:g}" if numeric else str(c)) for c in cats]))
    lc, hc = np.log10(norm.vmin), np.log10(norm.vmax)
    span = (hc - lc) or 1.0
    cost_pos = lambda c: (np.log10(c) - lc) / span * 0.9  # top 10 %: failed
    axes.append((f"validation\n{_cost_name(result)}", cost_pos,
                 [(0.0, f"{norm.vmin:.3g}"), (0.9, f"{norm.vmax:.3g}"), (1.0, "failed")]))
    xs = np.arange(len(axes))

    def ys(r):
        y = [f(r["params"][n]) for (_, f, _), n in zip(axes[:-1], names)]
        return y + [cost_pos(r["cost_validation"]) if r["status"] == "ok" else 1.0]

    def draw(fig, rect):
        ax = fig.add_axes([0.06, 0.16, 0.8, 0.74])
        cax = fig.add_axes([0.9, 0.16, 0.015, 0.74])
        for r in failed:
            ax.plot(xs, ys(r), color="0.6", lw=0.7, ls="--", zorder=1)
        for r in sorted(ok, key=lambda r: -r["cost_validation"]):  # best on top
            ax.plot(xs, ys(r), color=cmap(norm(r["cost_validation"]) * 0.85), lw=1.0, zorder=2)
        best = next(r for r in ok if r["number"] == result["best"]["number"])
        ax.plot(xs, ys(best), color="black", lw=2.0, zorder=3, label=f"best (trial {best['number']})")
        for x, (lbl, _, ticks) in zip(xs, axes):
            ax.axvline(x, color="0.3", lw=0.8, zorder=0)
            for y, t in ticks:
                ax.text(x + 0.03, y, t, fontsize=6.5, va="center", ha="left", color="0.2")
        ax.set_xticks(xs)
        ax.set_xticklabels([a[0] for a in axes], fontsize=7)
        ax.set_yticks([])
        ax.set_xlim(-0.2, len(axes) - 0.6)
        ax.set_ylim(-0.05, 1.05)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.12), frameon=False)
        sm = cm.ScalarMappable(norm=norm, cmap=mcolors.ListedColormap(cmap(np.linspace(0, 0.85, 256))))
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"validation {_cost_name(result)}", fontsize=7)
        cb.minorticks_off()
        cb.set_ticks([norm.vmin, norm.vmax])
        cb.set_ticklabels([f"{norm.vmin:.3g}", f"{norm.vmax:.3g}"])
        cax.tick_params(labelsize=6.5)

    return draw


def _draw_fit(result, preds):
    splits = [s for s in SPLITS if preds.get(s)]
    unit, f = ("m", 1.0) if result["structure"] == "black" else ("kN", 1e-3)  # force in kN

    def draw(fig, rect):
        axs = fig.subplots(len(splits), 2, squeeze=False, gridspec_kw={"width_ratios": [3, 1]})
        for row, split in zip(axs, splits):
            pr = preds[split][0]
            w = pr["t"] <= pr["t"][0] + FIT_WINDOW_S
            row[0].plot(pr["t"][w], pr["y"][w] * f, color="0.15", lw=1.2, label="target")
            row[0].plot(pr["t"][w], pr["y_hat"][w] * f, color=SPLIT_COLORS[split], lw=0.9,
                        label="one-step prediction")
            row[0].set_title(f"{split}: {_short_case(pr['label'])}", fontsize=8, loc="left")
            row[0].set_ylabel(f"[{unit}]")
            row[0].legend(fontsize=7, loc="upper right")
            y = np.concatenate([q["y"] for q in preds[split]]) * f
            yh = np.concatenate([q["y_hat"] for q in preds[split]]) * f
            row[1].plot(y, yh, ".", ms=1, color=SPLIT_COLORS[split])
            lim = [y.min(), y.max()]
            row[1].plot(lim, lim, color="0.3", ls="--", lw=0.8)
            row[1].set_title(f"{split}, all cases", fontsize=8)
            for ax in row:
                ax.grid(True, alpha=0.3)
        axs[-1][0].set_xlabel("t [s]")
        axs[-1][1].set_xlabel(f"target [{unit}]")
        axs[-1][1].set_ylabel(f"prediction [{unit}]")
        fig.tight_layout()

    return draw


def _draw_response(result, labels, sims, refs, groups, t_warmup):
    def draw(fig, rect):
        axs = np.atleast_1d(fig.subplots(len(labels), 1)).ravel()
        for ax, label in zip(axs, labels):
            sim, ds = sims[label].dataset, refs[label].dataset
            t0 = float(ds["t"].iloc[0]) + t_warmup
            w = (ds["t"] >= t0) & (ds["t"] <= t0 + FIT_WINDOW_S)
            ws = (sim["t"] >= t0) & (sim["t"] <= t0 + FIT_WINDOW_S)
            g = "test" if label in groups["test"] else "train_validation"
            ax.plot(ds["t"][w], ds["x"][w], color="0.15", lw=1.2, label="CFD")
            ax.plot(sim["t"][ws], sim["x"][ws], color=SPLIT_COLORS["test" if g == "test" else "train"],
                    lw=0.9, label=f"{result['model']} {result['structure']}")
            if sims[label].stopped_early:
                tag = f"diverged at t = {float(sim['t'].iloc[-1]):.1f} s"
            else:
                sc = result["metrics"].get(g, {}).get("per_case", {}).get(label, {})
                tag = f"NRMSE_true x = {sc.get('nrmse_true_x', np.nan):.3g}"
            ax.set_title(f"{GROUP_NAMES[g]}: {_short_case(label)} ({tag})", fontsize=8, loc="left")
            ax.set_ylabel("x [m]")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")
        axs[-1].set_xlabel("t [s]")
        fig.tight_layout()

    return draw


# %% SECTIONS


def _cover(doc, case, result):
    doc.add(r"\thispagestyle{empty}")
    doc.add(r"\begin{center}")
    doc.add(r"{\LARGE\bfseries HIVE --- surrogate identification report}\\[8pt]")
    doc.add(r"{\Large " + _tex(case) + r"}")
    doc.add(r"\end{center}")
    doc.add(r"\vspace{1em}")
    rows = [
        ("Model", result["model"]),
        ("Structure", result["structure"]),
        ("Target", result["target"]),
        ("Inputs", ", ".join(result["inputs"])),
        ("Search", f"{result['search']}, {result['n_trials']} trials ({result['n_failed']} failed)"),
        ("Selection cost", f"{result['cost']} ({_cost_name(result)} on validation)"),
        ("Date", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Code (git)", _git_commit()),
    ]
    doc.add(r"\begin{tabular}{@{}ll@{}}")
    doc.lines += [r"\textbf{" + _tex(k) + "} & " + _tex(v) + r" \\" for k, v in rows]
    doc.add(r"\end{tabular}")
    doc.add(r"\vspace{1em}\hrule\vspace{1em}")
    doc.add(r"\setcounter{tocdepth}{1}\tableofcontents")
    doc.add(r"\clearpage")


def _setup(doc, p, result, grids):
    st = p["structure"]
    doc.section("Setup")
    if result["structure"] == "grey":
        doc.paragraph(
            r"Grey structure: $m\,\ddot{x} = \sum F_\mathrm{physics}(x, \dot{x}, \eta) "
            r"+ G(\varphi(k)) + F_\mathrm{pto}$ ($m + m_{a,\infty}$ with the physics term "
            r"\texttt{added\_mass}), solved by the RK solver. The learner $G$ is evaluated "
            r"once per time step on the regressor $\varphi(k)$ and held over the solver stages. "
            r"Training target: the column \texttt{" + _tex(result["target"]) + r"} of the handled "
            r"data, as is; the physics terms only define the solver.", raw=True)
    else:
        doc.paragraph(
            r"Black structure: discrete map $x(k+1) = G(\varphi(k))$, $\dot{x}$ by backward "
            r"difference, $F_\mathrm{pto} = -K x - B \dot{x}$ fed back at each step (gains of the case).",
            raw=True)
    doc.paragraph(
        r"$\varphi(k)$ holds the past values of each input (window \texttt{t\_past}) and, for the "
        r"wave only, its future values (window \texttt{t\_future}), at the data time step. The learner "
        r"is fitted on train by one-step least squares; the validation cost selects the "
        r"hyperparameters; test is never used for selection.", raw=True)

    ft = st.get("force_terms") or {}
    physics = ", ".join(f"{k}: {v}" for k, v in ft.items() if v) or "none"
    solver = st.get("solver") or {}
    rows = [
        ("body (BEM, mass)", st.get("body")),
        ("physics force terms", physics),
        ("solver", f"{solver.get('method')}, dt = {solver.get('dt')} s" if solver else "discrete"),
        ("training", p["training"]["mode"]),
        ("time margins (warm-up, end)", f"{result['t_warmup']:.2f} s, {result['t_causal']:.2f} s"),
    ]
    doc.table(["Item", "Value"], [[_tex(k), _tex(v)] for k, v in rows],
              "Structure of the surrogate.", align="ll")

    rows = []
    preds = grids["predictions"]
    for split in SPLITS:
        for pr in preds.get(split, []):
            dur = float(pr["t"][-1] - pr["t"][0]) if len(pr["t"]) else np.nan
            rows.append([_tex(split), _tt(pr["label"]), _num(dur), str(len(pr["t"]))])
    doc.table(["Split", "Case", "Duration [s]", "Samples"], rows,
              "Data: cases per split (a validation fraction cuts one case into a train and a "
              "validation part). Samples: rows of the regression matrix (inside the time margins).")

    rows = []
    for name, spec in grids["space"].items():
        varied = name in grids["varying"]
        rows.append([_tt(_short_param(name)), _tex(json.dumps(spec)), "yes" if varied else ""])
    doc.table(["Hyperparameter", "Values", "Searched"], rows,
              "Search space (windows in seconds). Lists are the grid / categorical choices.", align="llc")


def _summary(doc, result):
    b = result["best"]
    doc.section("Summary")
    params = ", ".join(f"{_short_param(k)} = {v}" for k, v in b["params"].items())
    doc.paragraph(f"Best trial: {b['number']} ({params}).")
    rows, labels = [], [("one-step NRMSE of the target", "onestep"), ("simulated x NRMSE", "response")]
    for lbl, key in labels:
        vals = [b.get(f"{key}_{s}", result["best_response"].get(s) if key == "response" else np.nan)
                for s in SPLITS]
        rows.append([_tex(lbl)] + [_num(v) for v in vals])
    doc.table(["Cost", *SPLITS], rows,
              f"Costs of the best trial. Selection: {_cost_name(result)} on validation. Simulated x "
              "NRMSE: RMSE of the simulated x over the valid window / RMS of the CFD x (inf: diverged).")
    if "n_params" in b:  # nn
        keys = [("n_features", "regressor size"), ("n_params", "parameters (one network)"),
                ("n_samples", "training samples"), ("n_run", "trainings of the set (n_run)"),
                ("cost_validation_std", "validation cost, std over the runs"),
                ("cost_validation_min", "validation cost, best run"), ("best_run", "delivered run"),
                ("epochs", "epochs (until every run stopped)"), ("best_epoch_mean", "best epoch, mean of the runs"),
                ("fit_time", "training time [s]")]
        rows = [[_tex(lbl), _num(b.get(k))] for k, lbl in keys if k in b]
        rows.append([_tex("device"), _tex(b.get("device", ""))])
        cap = ("Training of the best trial. Its cost is the mean over the runs; the delivered model is "
               "the run with the lowest validation cost.")
    else:
        rows = [[_tex(k), _num(b.get(k))] for k in ("n_features", "n_terms", "n_samples", "rank", "cond")]
        rows.append([_tex("training time [s]"), _num(b.get("fit_time"))])
        cap = ("Least-squares problem of the best trial: regressor size, polynomial terms, training "
               "samples, rank and condition number of the term matrix, time of the fit.")
    doc.table(["Fit", "Value"], rows, cap)
    tm = result.get("timing")
    if tm:
        rows = [[_tex("training of the best model"), _num(tm["fit_time_best"])],
                [_tex("training of all trials"), _num(tm["fit_time_total"])],
                [_tex("trial, mean (training + costs)"), _num(tm["trial_time_mean"])],
                [_tex("search (all trials)"), _num(tm["search_time"])]]
        doc.table(["Time", "[s]"], rows,
                  "Computation time. Training: the fit of the learner only"
                  + (" (the n_run trainings of a set, together)" if "n_params" in b else "")
                  + "; a trial also computes its costs (simulations with the response cost).")

    m = result["metrics"]
    groups = [g for g in ("test", "train_validation") if g in m]
    rows, hl = [], set()
    for key, lbl, better in SUMMARY_METRICS:
        cells = []
        for g in groups:
            vals = [sc.get(key, np.nan) * _pct(key) for sc in m[g]["per_case"].values()]
            cells.append(_pm(*_mean_std(vals)) if vals else "---")
        rows.append([_tex(lbl)] + cells)
    doc.table(["Metric"] + [f"{GROUP_NAMES[g]}\n({len(m[g]['per_case'])} case(s))" for g in groups], rows,
              "HIVE metrics of the simulated response of the best model (as run_metric), mean ± std over "
              "the cases of each group. Diverged cases are left out.", hl)
    div = [(GROUP_NAMES[g], m[g]["n_diverged"]) for g in groups if m[g].get("n_diverged")]
    if div:
        doc.paragraph(r"\emph{" + _tex("Diverged simulations of the best model: " + "; ".join(
            f"{n} in {g}" for g, n in div) + " (see Section 5).") + "}", raw=True)


def _search(doc, result, grids):
    trials = grids["trials"]
    ok = [r for r in trials if r["status"] == "ok"]
    doc.section("Hyperparameter search")
    doc.paragraph(
        f"{result['n_trials']} trials ({result['search']}), {result['n_failed']} failed. Each trial is "
        f"fitted on train and scored on every split; the validation cost ({_cost_name(result)}) "
        "selects. A large gap between validation and test points to overfitting of the selection "
        "or to test cases outside the training range.")
    if not ok:
        return
    doc.figure(_draw_search(result, trials),
               f"Left: cost of every trial per split (crosses: failed trials). Right: validation vs "
               f"test cost (dashed: equal).", height_in=2.9)
    names = grids["varying"]
    if names:
        doc.figure(_draw_hyperparameters(result, trials, names),
                   "Validation and test cost against each searched hyperparameter.", height_in=2.6)
        doc.figure(_draw_parallel(result, trials, names),
                   "Parallel coordinates of the search: one line per trial through its hyperparameter "
                   "values and its validation cost (color, dark = low; log scale), best trial in black, "
                   "failed trials dashed at the top.", height_in=3.0)
    best = sorted(ok, key=lambda r: r["cost_validation"])[:TOP_TRIALS]
    rows, hl = [], set()
    for i, r in enumerate(best):
        if r["number"] == result["best"]["number"]:
            hl.add((i, 0))
        rows.append([str(r["number"])] + [_val(r["params"][n]) for n in names]
                    + [_num(r[f"cost_{s}"]) for s in SPLITS]
                    + [_num(r.get("n_params", r.get("n_terms")))])
    size = "parameters" if any("n_params" in r for r in ok) else "terms"
    doc.table(["Trial"] + [_short_param(n) for n in names] + [f"cost\n{s}" for s in SPLITS] + [size],
              rows, f"The {len(best)} best trials by validation cost. Green: selected trial.", hl)
    failed = [r for r in trials if r["status"] != "ok"]
    if failed:
        reasons = {}
        for r in failed:
            reasons.setdefault(str(r.get("error") or "unknown")[:80], []).append(r["number"])
        doc.paragraph(r"Failed trials (non-finite cost = a diverged simulation with cost "
                      r"\texttt{response}):", raw=True)
        doc.items([_tex(f"{why}: trials {', '.join(map(str, n))}") for why, n in reasons.items()])


def _fit(doc, result, grids):
    preds = grids["predictions"]
    doc.section("One-step fit")
    tgt = "x(k+1)" if result["structure"] == "black" else f"the learned force G (from {result['target']})"
    doc.paragraph(f"One-step prediction of {tgt} by the best model, from the true regressor (CFD values), "
                  "per split: the quantity the least squares minimise.")
    doc.figure(_draw_fit(result, preds),
               f"Target and one-step prediction over {FIT_WINDOW_S:.0f} s of the first case of each split "
               "(left), and over all the cases of the split (right, dashed: equal).",
               height_in=2.1 * sum(1 for s in SPLITS if preds.get(s)) + 0.3)
    rows = []
    for split in SPLITS:
        for pr in preds.get(split, []):
            y, yh = pr["y"], pr["y_hat"]
            rms = np.sqrt(np.mean(y ** 2)) if len(y) else np.nan
            rows.append([_tex(split), _tt(pr["label"]), _num(np.sqrt(np.mean((y - yh) ** 2)) / rms)])
    doc.table(["Split", "Case", "NRMSE"], rows, "One-step NRMSE (RMSE / RMS of the target) per case.")


def _response(doc, result, grids, sims):
    groups, refs = grids["groups"], grids["references"]
    tw = grids["margins"][0]
    doc.section("Simulated response")
    doc.paragraph(
        "The best model simulated from the CFD initial state with the PTO gains of each case, as "
        "run_validate does, against the CFD displacement. The HIVE metrics are computed over the "
        "valid window (time margins of the model). A simulation is stopped when it diverges "
        "(non-finite state or |x| > 4 r).")
    labels = [l for g in ("train_validation", "test") for l in groups.get(g, [])]
    for i in range(0, len(labels), CASES_PER_FIGURE):
        chunk = labels[i:i + CASES_PER_FIGURE]
        doc.figure(_draw_response(result, chunk, sims, refs, groups, tw),
                   f"Simulated x of the best model and CFD x, {FIT_WINDOW_S:.0f} s after the warm-up.",
                   height_in=1.75 * len(chunk) + 0.3)
    rows, hl = [], set()
    for g in ("train_validation", "test"):
        per_case = result["metrics"].get(g, {}).get("per_case", {})
        for label in groups.get(g, []):
            sc = per_case.get(label)
            if sims[label].stopped_early or sc is None:
                t_div = float(sims[label].dataset["t"].iloc[-1])
                rows.append([_tex(GROUP_NAMES[g]), _tt(_short_case(label)),
                             r"\emph{" + _tex(f"diverged, t = {t_div:.1f} s") + "}"]
                            + ["---"] * (len(CASE_METRICS) - 1))
                continue
            rows.append([_tex(GROUP_NAMES[g]), _tt(_short_case(label))]
                        + [_num(sc.get(k, np.nan) * _pct(k)) for k, _ in CASE_METRICS])
    doc.table(["Group", "Case"] + [lbl for _, lbl in CASE_METRICS], rows,
              "HIVE metrics of the simulated response per case (full set: identification/data/metrics.csv).")


def _draw_curves(history):
    def draw(fig, rect):
        ax = fig.add_subplot(111)
        for key, c, lbl in (("train", SPLIT_COLORS["train"], "train"),
                            ("val", SPLIT_COLORS["validation"], "validation")):
            v = np.asarray(history.get(key, [[]])[0], dtype=float)
            ax.plot(np.arange(1, len(v) + 1), v, color=c, lw=1.2, label=lbl)
        va = np.asarray(history.get("val", [[]])[0], dtype=float)
        if len(va):
            i = int(np.argmin(va))
            ax.plot(i + 1, va[i], "o", ms=6, mfc="none", color="0.2", label=f"best epoch ({i + 1})")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (normalised)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()

    return draw


def _learned_nn(doc, model):
    s = model.spec
    doc.section("Learned model")
    net = {"mlp": f"MLP, {s['n_layers']} hidden layers of {s['n_units']} units",
           "resnet": f"residual network, {s['n_layers']} blocks of width {s['n_units']}",
           "tcn": f"temporal convolution network, {s['n_layers']} residual blocks, {s['n_units']} channels, "
                  f"kernel {s['kernel_size']}, dilation base {s['dilation_base']}"}[s["network"]]
    doc.paragraph(
        f"{net}, activation {s['activation']}, {model.info.get('n_params', '?')} parameters, normalisation "
        f"{model.normalization} (one normaliser per signal, output included). Delivered run "
        f"{model.info.get('kept_run', 0)} of {model.info.get('n_run', 1)} (lowest validation cost); weights "
        f"of its best epoch on the validation loss (early stopping).")
    keys = ["optimizer", "learning_rate", "weight_decay", "batch_size", "max_epochs", "patience", "grad_clip",
            "scheduler", "scheduler_gamma", "scheduler_step", "min_lr", "loss", "dropout", "seed"]
    doc.table(["Setting", "Value"], [[_tt(k), _val(s[k]) if s[k] is not None else "---"] for k in keys],
              "Training settings of the delivered network.", align="ll")
    if model.history.get("val"):
        doc.figure(_draw_curves(model.history),
                   "Learning curves of the delivered run: training and validation loss per epoch "
                   "(normalised units, log scale).", height_in=2.6)


def _learned(doc, model):
    if hasattr(model, "spec") and hasattr(model, "history"):
        return _learned_nn(doc, model)
    theta = getattr(model, "theta", None)
    names = getattr(model, "term_names", None)
    if theta is None or names is None:
        return
    theta = np.asarray(theta, dtype=float)
    doc.section("Learned model")
    norm = getattr(model, "normalization", "none")
    doc.paragraph(
        f"{len(theta)} terms (polynomial of degree {getattr(model, 'degree', '?')} of the regressor, "
        f"normalisation {norm}). Coefficients act on the normalised regressor and output (one normaliser per signal), so their sizes compare. "
        f"Largest {min(TOP_TERMS, len(theta))} by magnitude:")
    order = np.argsort(-np.abs(theta))[:TOP_TERMS]
    total = np.sum(np.abs(theta))
    rows = [[_tt(names[i]), _num(theta[i]), _num(abs(theta[i]) / total * 100)] for i in order]
    doc.table(["Term", "Coefficient", "Share of sum |coef| [%]"], rows,
              "Largest terms of the learned model (1: constant).")


def _appendix_trials(doc, result, grids):
    trials = grids["trials"]
    names = grids["varying"]
    doc.section("All trials")
    nn = any("n_params" in r for r in trials)
    last, last_lbl = ("cost_validation_std", "cost std\nover runs") if nn else ("cond", "cond")
    rows = []
    for r in trials:
        rows.append([str(r["number"]), _tex(r["status"])] + [_val(r["params"][n]) for n in names]
                    + [_num(r.get(f"onestep_{s}")) for s in SPLITS]
                    + [_cell(r.get(f"response_{s}")) for s in SPLITS]
                    + [_num(r.get(last)), _num(r.get("fit_time"))])
    doc.table(["Trial", "Status"] + [_short_param(n).replace(".", "\n", 1) for n in names]
              + [f"one-step\n{s}" for s in SPLITS] + [f"response\n{s}" for s in SPLITS]
              + [last_lbl, "training\ntime [s]"],
              rows, "Every trial (identification/data/trials.csv). One-step: NRMSE of the target; "
              "response: NRMSE of the simulated x (inf: diverged, --- : not computed)"
              + ("; nn: means over the runs of the set." if nn else "."), stretch=0.9)


def _inputs(doc, out_dir, case):
    files = [("Identify config", out_dir / f"{case}.json"), ("Model definition (model.json)", out_dir / "model.json")]
    files = [(t, f) for t, f in files if f.is_file()]
    if not files:
        return
    doc.section("Inputs")
    for title, f in files:
        txt = f.read_text(encoding="utf-8", errors="replace").replace("\t", "  ")
        txt = txt.encode("ascii", errors="replace").decode()
        txt = "\n".join(_wrap(line) for line in txt.splitlines())
        doc.add(r"\paragraph{" + _tex(title) + "}")
        doc.add(r"{\footnotesize")
        doc.add(r"\begin{verbatim}")
        doc.add(txt.rstrip())
        doc.add(r"\end{verbatim}}")


# %% MAIN


def build_report(out_dir: Path, result: dict, grids: dict, sims: dict, params: dict, model):
    """
    Write identification/report/report.tex (+ figures) and compile it to
    identification/report.pdf. result: Surrogate.run result; grids: its
    grids (trials, predictions, references, groups, margins, varying,
    space); sims: best-model simulations per case; params: scheme
    parameters; model: the fitted learner.
    """
    id_dir = out_dir / "identification"
    tex_dir = id_dir / "report"
    if tex_dir.exists():
        rmtree_retry(tex_dir)
    fig_dir = tex_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    case = out_dir.name
    doc = _Tex(fig_dir)
    with plt.rc_context(FIG_RC):
        _cover(doc, case, result)
        _setup(doc, params, result, grids)
        _summary(doc, result)
        _search(doc, result, grids)
        _fit(doc, result, grids)
        _response(doc, result, grids, sims)
        _learned(doc, model)
        doc.add(r"\appendix")
        _appendix_trials(doc, result, grids)
        _inputs(doc, out_dir, case)
    tex_path = tex_dir / "report.tex"
    tex_path.write_text(doc.document(f"HIVE identification report — {case}"), encoding="utf-8")
    log.info("Saved: %s (%d figures)", tex_path.relative_to(out_dir), doc.n_fig)
    if _compile(tex_path):
        shutil.copyfile(tex_path.with_suffix(".pdf"), id_dir / "report.pdf")
        log.info("Saved: %s", (id_dir / "report.pdf").relative_to(out_dir))
