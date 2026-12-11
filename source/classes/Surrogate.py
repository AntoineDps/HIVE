import copy
import json
import logging
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from source.classes.DDFeed import SPLITS
from source.classes.IdentifyReport import build_report
from source.classes.Metric import Metric
from source.classes.Optimizer import Optimizer
from source.classes.Plotter import Plotter
from source.classes.Regressor import Regressor
from source.config import MLFLOW_DIR
from source.classes.Model import LEARNERS, Model

"""
# -------------------------------------------------------------------------
# Name:            Surrogate.py
# Description:     Scheme: surrogate (data-driven models, grey or black
#                   structure). Orchestration only:
#                     DDFeed      data, targets, regression arrays
#                     Regressor   phi(k) layout from the windows
#                     MODELS      the learner (maths): narx
#                     Optimizer   hyperparameter search
#                   Each trial: fit on train (one-step least squares), cost
#                   on train / validation / test: "target" = one-step NRMSE
#                   of the learned output, "response" = NRMSE of the
#                   simulated x against the CFD (diverged = failed); the
#                   validation cost selects. Best trial: simulated on every
#                   case, HIVE metrics (Metric.compute_all) on the test
#                   waves and on train + validation.
#                   Outputs: model.json + learned/ (best trial), result.json,
#                   data/ (trials.csv, one-step predictions, simulations),
#                   plots/, report.pdf (IdentifyReport). tracking.mlflow: the same in MLflow (Tracking),
#                   out/ stays the reference.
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
    tr = p["training"]
    if tr["mode"] not in TRAINING_MODES:
        raise ValueError(f"training.mode must be one of {TRAINING_MODES}, got {tr['mode']!r}")
    if tr["mode"] == "rollout":
        # TODO rollout training: multi-step cost over training.horizon s
        # (iterative optimiser: LM refinement for narx, BPTT for nn)
        raise NotImplementedError("training.mode 'rollout': not implemented yet")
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


def _window_ranges(windows: dict, dt: float, where: str) -> dict:
    """Window ranges (bayesian) are always float seconds on the data grid:
    step = dt by default, a multiple of dt otherwise; no log scale (a window
    must be a whole number of samples). Lists and scalars are unchanged."""
    out = {}
    for s, v in windows.items():
        if isinstance(v, dict):
            if v.get("log"):
                raise ValueError(f"hyperparameter.{where}.{s}: no log scale for a window (multiples of dt = {dt} s)")
            step = float(v.get("step") or dt)
            if abs(step / dt - round(step / dt)) > 1e-6:
                raise ValueError(f"hyperparameter.{where}.{s}: step {step} s is not a multiple of dt = {dt} s")
            v = {**v, "low": float(v["low"]), "high": float(v["high"]), "step": step}
        out[s] = v
    return out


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


def model_definition(opt, p: dict, reg, name: str) -> dict:
    """model.json of a fitted surrogate (learner + regressor in <folder>/learned).
      grey : body model with the structure's force terms, PTO "cfd" and the
             learned force term
      black: type "discrete", no force terms, the learned map"""
    md = copy.deepcopy(opt.model_def)  # body only (structure.body), force terms null
    md["name"] = name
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
        md["pto"] = {"stiffness": "cfd", "damping": "cfd"}
        md["learned"] = learned_spec
    return md


def write_learned(model, reg, folder: Path):
    """learned/: the learner file(s) and regressor.json."""
    model.save(folder)
    with open(Path(folder) / "regressor.json", "w") as f:
        json.dump(reg.to_dict(), f, indent=1)


def simulate_cases(opt, feed, p, model, reg, label="model") -> tuple:
    """Simulate a fitted model on every case of the three splits (each case
    once: train / validation by fraction share it). Returns ({case label:
    SimRun, full length}, model definition)."""
    with tempfile.TemporaryDirectory() as tmp:
        write_learned(model, reg, Path(tmp) / "learned")
        md = model_definition(opt, p, reg, label)
        sims = {}
        for split in SPLITS:
            for seg in feed.segments[split]:
                obj = seg["obj"]
                if obj.label not in sims:
                    sims[obj.label] = opt.simulate(md, obj, model_dir=tmp, label=label)
    return sims, md


def response_cost(feed, sims, split, t_warmup, t_causal) -> float:
    """Mean over the split's segments of the NRMSE of the simulated x against
    the CFD x, on the segment's time range inside the time margins. A
    diverged simulation gives inf."""
    costs = []
    for seg in feed.segments[split]:
        r = sims[seg["obj"].label]
        if r.stopped_early or not np.all(np.isfinite(r.dataset["x"])):
            return float("inf")
        t = r.dataset["t"].to_numpy()
        lo = max(seg["t"][0], t[0] + t_warmup)
        hi = min(seg["t"][-1], t[-1] - t_causal)
        sel = (t >= lo) & (t <= hi)
        if not sel.any():
            continue
        ds = seg["obj"].dataset
        x_ref = np.interp(t[sel], ds["t"].to_numpy(), ds["x"].to_numpy())
        costs.append(nrmse(x_ref, r.dataset["x"].to_numpy()[sel]))
    return float(np.mean(costs)) if costs else float("nan")


def _fit(feed, cls, params):
    """Fit one trial's model on the training split. Returns (reg, model)."""
    reg = make_regressor(feed, params)
    d = feed.regression_data(reg, "train")
    model = cls(
        normalization=params["normalization"],
        feature_names=reg.feature_names,
        output=feed.target,
        **params["specific"],
    )
    model.check_size(len(d["y"]), reg.n_features, **params["specific"])
    dv = feed.regression_data(reg, "validation")  # NN: early stopping
    model.fit(d["Phi"], d["y"], val=(dv["Phi"], dv["y"]))
    return reg, model


# %% TRACKING (MLflow)


class Tracking:
    """
    MLflow view of a surrogate identification (tracking.mlflow): one parent
    run per run_identify (params of the search, best costs, HIVE metric
    means, plots, tag out_dir), one nested run per trial (its
    hyperparameters, costs, fit info, status). Store: config.MLFLOW_DIR
    (SQLite mlflow.db + artifacts/), experiment = tracking.experiment
    (default "surrogate"). Disabled: every method does nothing.
    """

    def __init__(self, p: dict):
        self.on = bool(p["tracking"]["mlflow"])
        if not self.on:
            return
        import mlflow

        self.mlflow = mlflow
        MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(MLFLOW_DIR / 'mlflow.db').as_posix()}")
        name = p["tracking"]["experiment"] or "surrogate"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=(MLFLOW_DIR / "artifacts" / name).as_uri())
        mlflow.set_experiment(name)
        hp = p["hyperparameter"]
        mlflow.start_run(tags={"scheme": "surrogate", "model": p["model"],
                               "structure": p["structure"]["type"], "target": p["target"]})
        mlflow.log_params({
            "body": p["structure"]["body"], "inputs": ",".join(p["inputs"]),
            "search": hp["search"], "cost": hp["cost"], "n_trials": hp["n_trials"],
            "train": ",".join(p["data"]["train"]), "test": ",".join(p["data"]["test"]),
            "validation": json.dumps(p["data"]["validation"]),
            "force_terms": json.dumps(p["structure"]["force_terms"]),
        })
        log.info("MLflow: experiment '%s', store %s", name, MLFLOW_DIR)

    @staticmethod
    def _finite(d: dict) -> dict:
        return {k: float(v) for k, v in d.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)}

    def trial(self, rec: dict):
        if not self.on:
            return
        mlflow = self.mlflow
        with mlflow.start_run(run_name=f"trial_{rec['number']}", nested=True):
            mlflow.log_params(rec["params"])
            keys = [k for k in rec if k.startswith(("cost", "onestep_", "response_"))]
            keys += ["n_features", "n_terms", "rank", "cond", "fit_time", "time"]
            mlflow.log_metrics(self._finite({k: rec.get(k) for k in keys}))
            mlflow.set_tags({"status": rec["status"], "error": rec.get("error") or ""})

    def best(self, result: dict):
        if not self.on:
            return
        b = result["best"]
        self.mlflow.log_params({f"best.{k}": v for k, v in b["params"].items()})
        m = {f"best_{k}": b[k] for k in ("cost_train", "cost_validation", "cost_test")}
        m.update({f"best_response_{s}": v for s, v in result["best_response"].items()})
        for g, met in result["metrics"].items():
            m.update({f"{g}.{k}": v for k, v in met["mean"].items()})
        m["n_failed"] = result["n_failed"]
        m.update({f"timing.{k}": v for k, v in result["timing"].items()})
        self.mlflow.log_metrics(self._finite(m))

    def finish(self, out_dir):
        if not self.on:
            return
        mlflow = self.mlflow
        mlflow.set_tags({"mlflow.runName": out_dir.name, "out_dir": str(out_dir)})
        plots = out_dir / "identification" / "plots"
        if plots.is_dir():
            mlflow.log_artifacts(str(plots), "plots")
        for f in (out_dir / "identification" / "result.json", out_dir / "model.json",
                  out_dir / "identification" / "report.pdf"):
            if f.is_file():
                mlflow.log_artifact(str(f))
        mlflow.end_run()
        log.info("MLflow: run '%s' logged", out_dir.name)


# %% OPTIMIZER — RUN


def run(opt, feed, config):
    p = config.scheme_params
    _check(p)
    cls = MODELS[p["model"]]
    hp = p["hyperparameter"]
    space = Optimizer.flatten_space(
        {
            "t_past": _window_ranges(hp["t_past"], feed.dt, "t_past"),
            "t_future": _window_ranges(hp["t_future"] or {}, feed.dt, "t_future"),
            "normalization": hp["normalization"],
            "specific": hp["specific"],
        }
    )

    Optimizer.check_space(space, hp["search"])

    kind = "response" if hp["cost"] == "response" else "onestep"
    kept = {"cost": np.inf}  # fitted model of the best trial so far (no refit)

    def objective(params):
        reg, model = _fit(feed, cls, params)
        n_run = getattr(model, "n_runs", 1)  # NN: n_run trainings of one set
        data = {s: feed.regression_data(reg, s) for s in SPLITS}
        runs = []
        for r in range(n_run):
            if n_run > 1:
                model.select(r)
            c = {f"onestep_{s}": nrmse(data[s]["y"], model.predict(data[s]["Phi"])) for s in SPLITS}
            if hp["cost"] == "response":
                sims, md = simulate_cases(opt, feed, p, model, reg, label="trial")
                tw, tc = Model.compute_time_margins(md, opt.hydro_sphere)
                c.update({f"response_{s}": response_cost(feed, sims, s, tw, tc) for s in SPLITS})
            runs.append(c)
        out = {"n_features": reg.n_features, **model.info}
        # cost of the set = mean over the runs (one diverged run: inf, failed)
        for key in runs[0]:
            out[key] = float(np.mean([c[key] for c in runs]))
        for split in SPLITS:
            out[f"cost_{split}"] = out[f"{kind}_{split}"]
        out["cost"] = out["cost_validation"]
        if n_run > 1:
            v = [c[f"{kind}_validation"] for c in runs]
            out.update(cost_validation_std=float(np.std(v)), cost_validation_min=float(np.min(v)),
                       best_run=int(np.argmin(v)))
        if np.isfinite(out["cost"]) and out["cost"] < kept["cost"]:
            kept.update(cost=out["cost"], reg=reg, model=model, best_run=out.get("best_run", 0))
        return out

    tracking = Tracking(p)
    t_search = time.perf_counter()
    try:
        records, best = Optimizer.search(
            space, hp["search"], objective, n_trials=hp["n_trials"], on_trial=tracking.trial
        )
    except Exception:
        if tracking.on:
            tracking.mlflow.end_run(status="FAILED")
        raise
    t_search = time.perf_counter() - t_search

    # best model: the fitted model of the best trial (NN: its best run, by
    # validation cost) and its one-step predictions per segment
    reg, model = kept["reg"], kept["model"]
    if getattr(model, "n_runs", 1) > 1:
        model.keep(kept["best_run"])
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

    # best model: simulated on every case; response cost and HIVE metrics
    sims, md = simulate_cases(opt, feed, p, model, reg, label=f"{p['model']}_{p['structure']['type']}")
    tw, tc = Model.compute_time_margins(md, opt.hydro_sphere)
    response = {s: response_cost(feed, sims, s, tw, tc) for s in SPLITS}
    log.info("best model, simulated x NRMSE: %s", {s: round(v, 4) for s, v in response.items()})
    refs = {seg["obj"].label: seg["obj"] for s in SPLITS for seg in feed.segments[s]}
    groups = {
        "test": [seg["obj"].label for seg in feed.segments["test"]],
        "train_validation": sorted({seg["obj"].label for s in ("train", "validation") for seg in feed.segments[s]}),
    }
    metrics = {}
    for g, labels in groups.items():
        ok = [l for l in labels if not sims[l].stopped_early]
        if len(ok) < len(labels):
            log.warning("HIVE metrics %s: %d diverged simulation(s) left out", g, len(labels) - len(ok))
        res = Metric.compute_all(
            {l: {"reference": refs[l], "models": [sims[l]]} for l in ok}, t_warmup=tw, t_causal=tc
        )
        per_case = {l: {k: float(v) for k, v in r["scalars"][sims[l].label].items()} for l, r in res.items()
                    if sims[l].label in r["scalars"]}
        keys = sorted({k for sc in per_case.values() for k in sc})
        metrics[g] = {
            "per_case": per_case,
            "mean": {k: float(np.nanmean([sc.get(k, np.nan) for sc in per_case.values()])) for k in keys} if per_case else {},
            "n_diverged": len(labels) - len(ok),
        }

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
        "best_response": response,
        "metrics": metrics,
        # training time: fit only (learner); trial time: fit + costs
        # (simulations with cost response); search: every trial
        "timing": {
            "fit_time_best": float(best.get("fit_time", np.nan)),
            "fit_time_total": float(sum(r.get("fit_time", 0.0) for r in records)),
            "trial_time_mean": float(np.mean([r["time"] for r in records])),
            "search_time": t_search,
        },
        "regressor": reg.to_dict(),
        "feature_names": reg.feature_names,
        "segments": {s: [seg["label"] for seg in feed.segments[s]] for s in SPLITS},
        # time margins of a simulation of the model: physics (grey) + the
        # regressor history (held constant before the start)
        "t_warmup": float(getattr(feed, "t_warmup", 0.0)) + reg.max_past * feed.dt,
        "t_causal": float(getattr(feed, "t_causal", 0.0)) + reg.max_future * feed.dt,
    }
    tracking.best(result)
    # fitted objects for save() and finish() (result.json holds JSON values only)
    grids = {"trials": records, "predictions": predictions, "references": refs, "groups": groups,
             "margins": (tw, tc), "space": space,
             "varying": [n for n, s in space.items() if isinstance(s, (list, dict))]}
    opt.surrogate = {"model": model, "reg": reg, "params": p, "tracking": tracking,
                     "result": result, "grids": grids, "sims": sims}
    return result, grids, {"best": sims}


# %% OPTIMIZER — SAVE


def save(opt, result, out_dir):
    """
    model.json + learned/ of the best trial (model_definition). Copy both to
    source/models/<name>/ to use the model in run_validate.
    """
    model, reg, p = opt.surrogate["model"], opt.surrogate["reg"], opt.surrogate["params"]
    write_learned(model, reg, out_dir / "learned")
    md = model_definition(opt, p, reg, out_dir.name)
    md["identified"] = {
        "best_trial": result["best"]["number"],
        "cost": result["cost"],
        "cost_validation": result["best"]["cost_validation"],
        "identified_from": str(out_dir),
    }
    with open(out_dir / "model.json", "w") as f:
        json.dump(md, f, indent=2)
    log.info("Model saved: %s + learned/", out_dir / "model.json")


def finish(opt, out_dir):
    """After the plots (run_identify): the PDF report (IdentifyReport), then
    close the MLflow run with the plots and the report."""
    s = opt.surrogate
    try:
        build_report(out_dir, s["result"], s["grids"], s["sims"], s["params"], s["model"])
    except Exception as e:  # the report never fails the identification
        log.error("Identify report failed: %s", e, exc_info=True)
    s["tracking"].finish(out_dir)


def log_result(result):
    b = result["best"]
    log.info(
        "[surrogate %s %s] best trial %d: cost train %.4g, validation %.4g, test %.4g  "
        "(%d trials, %d failed)",
        result["structure"], result["model"], b["number"], b["cost_train"],
        b["cost_validation"], b["cost_test"], result["n_trials"], result["n_failed"],
    )
    log.info("  best params: %s", b["params"])
    log.info("  best model simulated x NRMSE: %s", result["best_response"])
    tm = result["timing"]
    log.info("  time: training of the best model %.3g s, training of all trials %.3g s, search %.3g s",
             tm["fit_time_best"], tm["fit_time_total"], tm["search_time"])
    for g, m in result["metrics"].items():
        if m["mean"]:
            log.info("  HIVE metrics %s (mean of %d case(s)): nrmse_true_x %.4g, rel_error_mean_Pabs %.4g",
                     g, len(m["per_case"]), m["mean"].get("nrmse_true_x", np.nan),
                     m["mean"].get("rel_error_mean_Pabs", np.nan))


# %% OPTIMIZER — SAVE DATA


def save_data(result, simruns_by_method, grids_by_method, feed, data_dir):
    rows = []
    for r in grids_by_method["trials"]:
        row = {"number": r["number"], "status": r["status"], **{f"hp.{k}": v for k, v in r["params"].items()}}
        row.update({k: r.get(k) for k in (
            "cost", "cost_train", "cost_validation", "cost_test",
            "onestep_train", "onestep_validation", "onestep_test",
            "response_train", "response_validation", "response_test",
            "cost_validation_std", "cost_validation_min", "best_run",
            "n_features", "n_terms", "n_params", "n_samples", "rank", "cond",
            "epochs", "best_epoch_mean", "device", "fit_time", "time", "error")})
        rows.append(row)
    pd.DataFrame(rows).to_csv(data_dir / "trials.csv", index=False)
    for split, preds in grids_by_method["predictions"].items():
        for pr in preds:
            pd.DataFrame({"t": pr["t"], "y": pr["y"], "y_hat": pr["y_hat"]}).to_csv(
                data_dir / f"onestep_{split}_{pr['label']}.csv", index=False
            )
    # simulated responses of the best model, one per case
    for label, sim in simruns_by_method["best"].items():
        sim.save(data_dir, name=label, suffix="simulation")
    rows = [{"group": g, "case": c, **sc} for g, m in result["metrics"].items() for c, sc in m["per_case"].items()]
    if rows:
        pd.DataFrame(rows).to_csv(data_dir / "metrics.csv", index=False)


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


def plot_response(data, simruns_by_method, result, grids_by_method, save_path):
    """Best model simulated x against the CFD, one panel per case (60 s
    after the time margin)."""
    sims, refs = simruns_by_method["best"], grids_by_method["references"]
    tw, _ = grids_by_method["margins"]
    labels = [l for g in ("train_validation", "test") for l in grids_by_method["groups"][g]]
    fig, axs = plt.subplots(len(labels), 1, figsize=(12, 2.8 * len(labels)), squeeze=False)
    for ax, label in zip(axs[:, 0], labels):
        sim, ds = sims[label].dataset, refs[label].dataset
        t0 = ds["t"].iloc[0] + tw
        w = (ds["t"] >= t0) & (ds["t"] <= t0 + 60)
        ws = (sim["t"] >= t0) & (sim["t"] <= t0 + 60)
        ax.plot(ds["t"][w], ds["x"][w], color="0.15", lw=1.4, label="CFD")
        group = "test" if label in grids_by_method["groups"]["test"] else "train + validation"
        ax.plot(sim["t"][ws], sim["x"][ws], color=_SPLIT_COLORS["test" if group == "test" else "train"],
                lw=1.0, label=f"{result['model']} {result['structure']}")
        sc = result["metrics"].get("test" if group == "test" else "train_validation", {}).get("per_case", {}).get(label, {})
        tag = "diverged" if sims[label].stopped_early else f"nrmse_true_x {sc.get('nrmse_true_x', np.nan):.3g}"
        ax.set_title(f"{group}: {label}  ({tag})", fontsize=9, loc="left")
        ax.set_ylabel("x [m]"); ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="upper right")
    axs[-1, 0].set_xlabel("t [s]")
    fig.tight_layout()
    Plotter._save(fig, save_path, "identify", "response")


PLOT_DISPATCH = {
    "search": plot_search,
    "hyperparameters": plot_hyperparameters,
    "fit": plot_fit,
    "response": plot_response,
}
