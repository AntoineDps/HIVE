import copy
import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from source.classes.DDFeed import SPLITS
from source.classes.Optimizer import Optimizer
from source.classes.Plotter import Plotter
from source.classes.Regressor import Regressor
from source.classes.Model import LEARNERS

"""
# -------------------------------------------------------------------------
# Name:            Surrogate.py
# Description:     Scheme: surrogate (data-driven models, grey or black
#                   structure). Orchestration only:
#                     DDFeed      data, targets, regression arrays
#                     Regressor   phi(k) layout from the windows
#                     MODELS      the learner (maths): narx
#                     Optimizer   hyperparameter search
#                   Each trial: fit on train, one-step cost on train /
#                   validation / test; the validation cost selects.
#                   Outputs: model.json + learned/ (best trial), result.json,
#                   data/ (trials.csv, one-step predictions), plots/.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

SELF_LOADING = True  # DDFeed.prep_surrogate loads the train / validation / test cases

# learner registry: input "model" -> class (fit, predict, predict_one, save,
# load, HYPERPARAMETERS)
MODELS = LEARNERS

COSTS = ("target", "response")
TRAINING_MODES = ("one_step", "rollout")


# %% DDFEED — DATA PREPARATION


def prep(feed):
    p = feed.params
    feed.prep_surrogate(p["structure"], p["data"], p["target"], p["inputs"])


# %% HELPERS


def _check(p: dict):
    """Checks of the surrogate input not covered by the key check."""
    if p["model"] not in MODELS:
        raise ValueError(f"model {p['model']!r}: available {list(MODELS)}")
    hp = p["hyperparameter"]
    if hp["cost"] not in COSTS:
        raise ValueError(f"hyperparameter.cost must be one of {COSTS}, got {hp['cost']!r}")
    if hp["cost"] == "response":
        raise NotImplementedError("hyperparameter.cost 'response': not implemented yet (step 7)")
    tr = p["training"]
    if tr["mode"] not in TRAINING_MODES:
        raise ValueError(f"training.mode must be one of {TRAINING_MODES}, got {tr['mode']!r}")
    if tr["mode"] == "rollout":
        # TODO rollout training: multi-step cost over training.horizon s
        # (iterative optimiser: LM refinement for narx, BPTT for nn)
        raise NotImplementedError("training.mode 'rollout': not implemented yet")
    if p["tracking"]["mlflow"]:
        raise NotImplementedError("tracking.mlflow: not implemented yet (step 9)")
    cls = MODELS[p["model"]]
    unknown = set(hp["specific"]) - set(cls.HYPERPARAMETERS)
    missing = set(cls.HYPERPARAMETERS) - set(hp["specific"])
    if unknown or missing:
        raise ValueError(
            f"hyperparameter.specific of {p['model']}: unknown {sorted(unknown) or 'none'}, "
            f"missing {sorted(missing) or 'none'}. Expected: {sorted(cls.HYPERPARAMETERS)}"
        )
    signals = set(p["inputs"]) | ({p["target"]} if p["structure"]["type"] == "grey" else set())
    if not set(p["inputs"]) <= set(hp["t_past"]):
        raise ValueError(f"hyperparameter.t_past: give a window for every input {p['inputs']}")
    extra = set(hp["t_past"]) - signals
    if extra:
        raise ValueError(f"hyperparameter.t_past: {sorted(extra)} not an input nor the target")


def make_regressor(feed, windows: dict) -> Regressor:
    """Regressor of one trial. windows: {"t_past", "t_future"} (one value each).
    Grey: the fed-back target and xddot enter without their current sample."""
    no_current = {"xddot"}
    if feed.structure["type"] == "grey":
        no_current.add(feed.target)
    # a signal without current sample and t_past 0 does not enter (e.g. the
    # target with t_past 0 = no output feedback)
    t_past = {s: v for s, v in windows["t_past"].items() if v or s not in no_current}
    return Regressor(t_past, windows["t_future"] or {}, feed.dt, no_current & set(t_past))


def nrmse(y, y_hat) -> float:
    s = np.std(y)
    return float(np.sqrt(np.mean((y_hat - y) ** 2)) / s) if s > 0 else float("nan")


def _fit(feed, cls, params):
    """Fit one trial's model on the training split. Returns (reg, model)."""
    reg = make_regressor(feed, params)
    d = feed.regression_data(reg, "train")
    model = cls(
        normalization=params["normalization"],
        feature_names=reg.feature_names,
        **params["specific"],
    )
    model.check_size(len(d["y"]), reg.n_features, **params["specific"])
    model.fit(d["Phi"], d["y"])
    return reg, model


# %% OPTIMIZER — RUN


def run(opt, feed, config):
    p = config.scheme_params
    _check(p)
    cls = MODELS[p["model"]]
    hp = p["hyperparameter"]
    space = Optimizer.flatten_space(
        {
            "t_past": hp["t_past"],
            "t_future": hp["t_future"] or {},
            "normalization": hp["normalization"],
            "specific": hp["specific"],
        }
    )

    def objective(params):
        reg, model = _fit(feed, cls, params)
        out = {"n_features": reg.n_features, **model.info}
        for split in SPLITS:
            d = feed.regression_data(reg, split)
            out[f"cost_{split}"] = nrmse(d["y"], model.predict(d["Phi"]))
        out["cost"] = out["cost_validation"]
        return out

    records, best = Optimizer.search(space, hp["search"], objective, n_trials=hp["n_trials"])

    # best model: refit (deterministic) and one-step predictions per segment
    params = Optimizer.unflatten(best["params"])
    reg, model = _fit(feed, cls, params)
    predictions = {}
    for split in SPLITS:
        d = feed.regression_data(reg, split)
        y_hat = model.predict(d["Phi"])
        predictions[split] = []
        for i, seg in enumerate(feed.segments[split]):
            sel = d["seg"] == i
            predictions[split].append(
                {"label": seg["label"], "t": seg["t"][d["k"][sel]], "y": d["y"][sel], "y_hat": y_hat[sel]}
            )

    result = {
        "scheme": "surrogate",
        "model": p["model"],
        "structure": p["structure"]["type"],
        "target": p["target"],
        "inputs": p["inputs"],
        "search": hp["search"],
        "cost": hp["cost"],
        "n_trials": len(records),
        "n_failed": sum(r["status"] == "failed" for r in records),
        "best": {k: v for k, v in best.items() if k != "error"},
        "regressor": reg.to_dict(),
        "feature_names": reg.feature_names,
        "segments": {s: [seg["label"] for seg in feed.segments[s]] for s in SPLITS},
        # time margins of a simulation of the model: physics (grey) + the
        # regressor history (held constant before the start)
        "t_warmup": float(getattr(feed, "t_warmup", 0.0)) + reg.max_past * feed.dt,
        "t_causal": float(getattr(feed, "t_causal", 0.0)) + reg.max_future * feed.dt,
    }
    # fitted objects for save() (result.json holds JSON values only)
    opt.surrogate = {"model": model, "reg": reg, "params": p}
    grids = {"trials": records, "predictions": predictions,
             "varying": [n for n, s in space.items() if isinstance(s, (list, dict))]}
    return result, grids, {}


# %% OPTIMIZER — SAVE


def save(opt, result, out_dir):
    """
    model.json + learned/ of the best trial. Copy both to source/models/<name>/
    to use the model in run_validate.
      grey : body model with the structure's force terms, PTO "cfd" and the
             learned force term {"type": <model>, "target", "path": "learned"}
    """
    model, reg, p = opt.surrogate["model"], opt.surrogate["reg"], opt.surrogate["params"]
    learned = out_dir / "learned"
    model.save(learned)
    with open(learned / "regressor.json", "w") as f:
        json.dump(reg.to_dict(), f, indent=1)
    md = copy.deepcopy(opt.model_def)
    md["name"] = out_dir.name
    md["description"] = f"surrogate {p['structure']['type']} {p['model']} (run_identify)"
    learned_spec = {
        "type": p["model"],
        "structure": p["structure"]["type"],
        "target": p["target"],
        "inputs": p["inputs"],
        "path": "learned",
        # time margins of the regressor history (Model.compute_time_margins)
        "t_past_max": reg.max_past * reg.dt,
        "t_future_max": reg.max_future * reg.dt,
    }
    if p["structure"]["type"] == "grey":
        md["force_terms"] = {
            **p["structure"]["force_terms"],
            "pto": {"stiffness": "cfd", "damping": "cfd"},
            "learned": learned_spec,
        }
    else:
        md["type"] = "discrete"
        md["force_terms"] = None
        md["learned"] = learned_spec
    md["identified"] = {
        "best_trial": result["best"]["number"],
        "cost_validation": result["best"]["cost_validation"],
        "identified_from": str(out_dir),
    }
    with open(out_dir / "model.json", "w") as f:
        json.dump(md, f, indent=2)
    log.info("Model saved: %s + learned/", out_dir / "model.json")


def log_result(result):
    b = result["best"]
    log.info(
        "[surrogate %s %s] best trial %d: cost train %.4g, validation %.4g, test %.4g  "
        "(%d trials, %d failed)",
        result["structure"], result["model"], b["number"], b["cost_train"],
        b["cost_validation"], b["cost_test"], result["n_trials"], result["n_failed"],
    )
    log.info("  best params: %s", b["params"])


# %% OPTIMIZER — SAVE DATA


def save_data(result, simruns_by_method, grids_by_method, feed, data_dir):
    rows = []
    for r in grids_by_method["trials"]:
        row = {"number": r["number"], "status": r["status"], **{f"hp.{k}": v for k, v in r["params"].items()}}
        row.update({k: r.get(k) for k in ("cost", "cost_train", "cost_validation", "cost_test",
                                           "n_features", "n_terms", "n_samples", "rank", "cond", "time", "error")})
        rows.append(row)
    pd.DataFrame(rows).to_csv(data_dir / "trials.csv", index=False)
    for split, preds in grids_by_method["predictions"].items():
        for pr in preds:
            pd.DataFrame({"t": pr["t"], "y": pr["y"], "y_hat": pr["y_hat"]}).to_csv(
                data_dir / f"onestep_{split}_{pr['label']}.csv", index=False
            )


# %% PLOTS

_SPLIT_COLORS = {"train": "#257de0", "validation": "#f47230", "test": "#00b894"}


def plot_search(data, simruns_by_method, result, grids_by_method, save_path):
    """Cost of every trial per split, and validation vs test."""
    recs = [r for r in grids_by_method["trials"] if r["status"] == "ok"]
    if not recs:
        return
    n = [r["number"] for r in recs]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for split, c in _SPLIT_COLORS.items():
        axs[0].plot(n, [r[f"cost_{split}"] for r in recs], "o", ms=4, color=c, label=split)
    b = result["best"]
    axs[0].axvline(b["number"], color="0.4", ls="--", lw=0.8, label=f"best (trial {b['number']})")
    axs[0].set_yscale("log"); axs[0].set_xlabel("trial"); axs[0].set_ylabel("one-step NRMSE")
    axs[0].legend(fontsize=8); axs[0].grid(True, alpha=0.3)
    v = [r["cost_validation"] for r in recs]; t = [r["cost_test"] for r in recs]
    axs[1].plot(v, t, "o", ms=4, color=_SPLIT_COLORS["test"])
    axs[1].plot(b["cost_validation"], b["cost_test"], "o", ms=8, mfc="none", color="0.2", label="best")
    lim = [min(v + t), max(v + t)]; axs[1].plot(lim, lim, color="0.5", ls="--", lw=0.8)
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("validation NRMSE"); axs[1].set_ylabel("test NRMSE"); axs[1].legend(fontsize=8)
    axs[1].grid(True, alpha=0.3)
    fig.suptitle(f"Hyperparameter search ({result['search']}, {result['n_trials']} trials, {result['n_failed']} failed)")
    fig.tight_layout()
    Plotter._save(fig, save_path, "identify", "search")


def plot_hyperparameters(data, simruns_by_method, result, grids_by_method, save_path):
    """Validation cost against each varying hyperparameter."""
    names = grids_by_method["varying"]
    recs = [r for r in grids_by_method["trials"] if r["status"] == "ok"]
    if not names or not recs:
        return
    fig, axs = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4), squeeze=False)
    for ax, name in zip(axs[0], names):
        vals = [r["params"][name] for r in recs]
        cats = sorted({str(v) for v in vals}, key=lambda s: (len(s), s))
        numeric = all(isinstance(v, (int, float)) for v in vals)
        xs = vals if numeric else [cats.index(str(v)) for v in vals]
        for split in ("validation", "test"):
            ax.plot(xs, [r[f"cost_{split}"] for r in recs], "o", ms=4, alpha=0.7,
                    color=_SPLIT_COLORS[split], label=split)
        if not numeric:
            ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats)
        ax.set_yscale("log"); ax.set_xlabel(name); ax.grid(True, alpha=0.3)
    axs[0][0].set_ylabel("one-step NRMSE"); axs[0][0].legend(fontsize=8)
    fig.tight_layout()
    Plotter._save(fig, save_path, "identify", "hyperparameters")


def plot_fit(data, simruns_by_method, result, grids_by_method, save_path):
    """Best model: one-step prediction vs target (time window, scatter) per split."""
    preds = grids_by_method["predictions"]
    fig, axs = plt.subplots(len(SPLITS), 2, figsize=(12, 3.2 * len(SPLITS)),
                            gridspec_kw={"width_ratios": [3, 1]})
    unit = "m" if result["structure"] == "black" else "N"
    for row, split in zip(axs, SPLITS):
        if not preds[split]:
            continue
        pr = preds[split][0]
        w = pr["t"] <= pr["t"][0] + 60
        row[0].plot(pr["t"][w], pr["y"][w], color="0.15", lw=1.4, label="target")
        row[0].plot(pr["t"][w], pr["y_hat"][w], color=_SPLIT_COLORS[split], lw=1.0, label="one-step prediction")
        row[0].set_title(f"{split}: {pr['label']}", fontsize=9, loc="left")
        row[0].set_ylabel(f"[{unit}]"); row[0].legend(fontsize=8); row[0].grid(True, alpha=0.3)
        y = np.concatenate([q["y"] for q in preds[split]]); yh = np.concatenate([q["y_hat"] for q in preds[split]])
        row[1].plot(y, yh, ".", ms=1.5, color=_SPLIT_COLORS[split])
        lim = [y.min(), y.max()]; row[1].plot(lim, lim, color="0.3", ls="--", lw=0.8)
        row[1].set_title(f"NRMSE {nrmse(y, yh):.3g}", fontsize=9); row[1].grid(True, alpha=0.3)
    axs[-1][0].set_xlabel("t [s]"); axs[-1][1].set_xlabel("target"); axs[-1][1].set_ylabel("prediction")
    tgt = "x(k+1)" if result["structure"] == "black" else f"learned force G ({result['target']})"
    fig.suptitle(f"Best model ({result['model']}, {result['structure']}): {tgt}")
    fig.tight_layout()
    Plotter._save(fig, save_path, "identify", "fit")


PLOT_DISPATCH = {
    "search": plot_search,
    "hyperparameters": plot_hyperparameters,
    "fit": plot_fit,
}
