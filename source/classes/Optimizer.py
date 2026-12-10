import json
import logging
import copy

import matplotlib.pyplot as plt

from source.config import MODEL_DIR
from source.classes.Model import Model
from source.classes.SimRun import SimRun, get_solver

"""
# -------------------------------------------------------------------------
# Name:            Optimizer.py
# Description:     Generic identification framework. Receives the scheme
#                   module from run_identify and delegates all scheme-specific
#                   logic to it. Does not own the scheme registry.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    06/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)


class Optimizer:
    """
    Generic identification framework.

    Parameters
    ----------
    scheme_module : the scheme module (e.g. Viscous_drag, Pi_gain)
                    passed in from run_identify which owns the registry
    base_model    : model folder name under models/
    solver_cfg    : solver block from config
    """

    def __init__(self, scheme_module, base_model: str, solver_cfg: dict):
        self._mod = scheme_module
        self.scheme = scheme_module.__name__.split(".")[-1]
        self.solver_cfg = solver_cfg
        # a base model with BEM data is required (checked in run_identify.load_config)
        self.model_def, self.hydro_sphere = self.load_base_model(base_model)

        # time margins — computed once, applied to all simulations
        from source.classes.Model import Model as _Model

        self.t_warmup, self.t_causal = _Model.compute_time_margins(
            self.model_def, self.hydro_sphere
        )

    # %% BASE MODEL LOADING

    @staticmethod
    def load_base_model(name):
        """Load model definition and HydroSphere from models/<name>/. name
        may also be a model definition (dict, e.g. the body-only model of
        the surrogate scheme): rho and g default to the HydroSphere's."""
        import pickle

        if isinstance(name, dict):
            model_def = copy.deepcopy(name)
        else:
            path = MODEL_DIR / name / "model.json"
            if not path.exists():
                raise FileNotFoundError(f"Base model not found: {path}")
            with open(path) as f:
                model_def = json.load(f)
        hydro_sphere = None
        pkl_name = model_def.get("body", {}).get("hydro_sphere_pkl")
        if pkl_name:
            pkl_path = MODEL_DIR / "bem" / pkl_name / f"{pkl_name}.pkl"
            with open(pkl_path, "rb") as f:
                hydro_sphere = pickle.load(f)
            model_def["body"].setdefault("rho", float(hydro_sphere.rho))
            model_def["body"].setdefault("g", float(hydro_sphere.g))
        return model_def, hydro_sphere

    # %% SIMULATION HELPERS (scheme-agnostic, used by scheme modules)

    def _run_sim(self, c_v, obj, interpolation):
        """Build augmented model with given c_v and simulate."""
        md = copy.deepcopy(self.model_def)
        md["force_terms"]["drag"] = "viscous"
        md.setdefault("identified", {})["c_v"] = float(c_v)

        eta_t = obj.dataset["t"].to_numpy()
        eta_values = obj.dataset["eta"].to_numpy()
        # wave components saved with the handled CFD case (DataHandle)
        wc = obj.wave_components() if Model.needs_wave_components(md) else None

        model = Model.from_config(
            md,
            self.hydro_sphere,
            eta_t,
            eta_values,
            wave_components=wc,
            pto={"damping": obj.damping, "stiffness": obj.stiffness},
            interpolation=interpolation,
            reference=obj,
        )
        result = SimRun.simulate(
            model,
            get_solver(self.solver_cfg["method"]),
            t0=float(eta_t[0]),
            t_end=float(eta_t[-1]),
            dt=self.solver_cfg["dt"],
            eta_t=eta_t,
            eta_values=eta_values,
            label=f"{obj.label} | c_v={c_v:.1f}",
        )
        if self.t_warmup > 0 or self.t_causal > 0:
            result = result.clip(self.t_warmup, self.t_causal)
        return result

    def _run_base_sim(self, obj, interpolation):
        """Run the base model without viscous drag (drag term removed even if
        the base model has one)."""
        eta_t = obj.dataset["t"].to_numpy()
        eta_values = obj.dataset["eta"].to_numpy()
        md = self.model_def
        if md["force_terms"].get("drag") is not None:
            if not getattr(self, "_warned_base_drag", False):
                log.warning(
                    "Base model has drag %s: removed for the base (no drag) run",
                    md["force_terms"]["drag"],
                )
                self._warned_base_drag = True
            md = copy.deepcopy(md)
            md["force_terms"]["drag"] = None
        # wave components saved with the handled CFD case (DataHandle)
        wc = (
            obj.wave_components()
            if Model.needs_wave_components(md)
            else None
        )
        model = Model.from_config(
            md,
            self.hydro_sphere,
            eta_t,
            eta_values,
            wave_components=wc,
            pto={"damping": obj.damping, "stiffness": obj.stiffness},
            interpolation=interpolation,
            reference=obj,
        )
        result = SimRun.simulate(
            model,
            get_solver(self.solver_cfg["method"]),
            t0=float(eta_t[0]),
            t_end=float(eta_t[-1]),
            dt=self.solver_cfg["dt"],
            eta_t=eta_t,
            eta_values=eta_values,
            label=f"{obj.label} | base",
        )
        if self.t_warmup > 0 or self.t_causal > 0:
            result = result.clip(self.t_warmup, self.t_causal)
        return result

    def simulate(self, model_def, obj, model_dir=None, label="model", clip=False):
        """
        Simulate a model definition on one CFD case (generic, any scheme):
        PTO gains of the case, initial state = CFD state at t0 (as
        run_validate), solver = self.solver_cfg (None: discrete model, its
        training dt). Stops early when the motion
        diverges (SimRun.divergence_stop): SimRun.stopped_early.
        model_dir: model folder (learned term files). clip: trim to the
        model's time margins (Model.compute_time_margins).
        """
        ds = obj.dataset
        eta_t, eta_values = ds["t"].to_numpy(), ds["eta"].to_numpy()
        wc = obj.wave_components() if Model.needs_wave_components(model_def) else None
        model = Model.from_config(
            model_def,
            self.hydro_sphere,
            eta_t,
            eta_values,
            wave_components=wc,
            pto={"damping": obj.damping, "stiffness": obj.stiffness},
            interpolation=self.solver_cfg["interpolation"] if self.solver_cfg else None,
            reference=obj,
            model_dir=model_dir,
        )
        if self.solver_cfg:
            method, dt = self.solver_cfg["method"], self.solver_cfg["dt"]
        else:
            method, dt = "discrete", model.dt
        result = SimRun.simulate(
            model,
            get_solver(method),
            t0=float(eta_t[0]),
            t_end=float(eta_t[-1]),
            dt=dt,
            eta_t=eta_t,
            eta_values=eta_values,
            x0=float(ds["x"].iloc[0]),
            xdot0=float(ds["xdot"].iloc[0]),
            label=label,
            early_stop_fn=SimRun.divergence_stop(self.hydro_sphere.r),
        )
        # timing columns, as run_validate (read by Metric)
        result.dataset["sim_time"] = result.sim_time
        result.dataset["time_ratio"] = (float(eta_t[-1]) - float(eta_t[0])) / result.sim_time
        if clip:
            stopped = result.stopped_early
            result = result.clip(*Model.compute_time_margins(model_def, self.hydro_sphere))
            result.stopped_early = stopped
        return result

    # %% HYPERPARAMETER SEARCH (scheme-agnostic, used by Surrogate)

    RANGE_KEYS = {"low", "high", "step", "log"}

    @staticmethod
    def check_space(flat: dict, method: str):
        """Clear errors before the search: ranges ({"low", "high", "step",
        "log"}) only with bayesian, low < high, log and step not together
        (Optuna), log needs low > 0, a list needs at least one value."""
        for n, s in flat.items():
            if isinstance(s, list) and not s:
                raise ValueError(f"hyperparameter {n}: empty list")
            if not isinstance(s, dict):
                continue
            if method != "bayesian":
                raise ValueError(f"hyperparameter {n}: a range {s} needs search 'bayesian' (grid: give a list)")
            bad = set(s) - Optimizer.RANGE_KEYS
            if bad or not {"low", "high"} <= set(s):
                raise ValueError(f"hyperparameter {n}: a range has keys low, high, step (optional), log (optional); got {s}")
            if not s["low"] < s["high"]:
                raise ValueError(f"hyperparameter {n}: low < high needed, got {s}")
            if s.get("log") and s.get("step"):
                raise ValueError(f"hyperparameter {n}: log and step cannot be combined (Optuna), got {s}")
            if s.get("log") and s["low"] <= 0:
                raise ValueError(f"hyperparameter {n}: log scale needs low > 0, got {s}")

    @staticmethod
    def flatten_space(space: dict, prefix: str = "") -> dict:
        """
        Nested hyperparameter dict -> {"a.b": spec}. A spec is a scalar (fixed
        value), a list (choices) or {"low", "high", "log", "step"} (range,
        bayesian only; log and step optional). Nested plain dicts are walked.
        """
        flat = {}
        for k, v in space.items():
            name = f"{prefix}{k}"
            if isinstance(v, dict) and not ({"low", "high"} <= set(v)):
                flat.update(Optimizer.flatten_space(v, name + "."))
            else:
                flat[name] = v
        return flat

    @staticmethod
    def unflatten(params: dict) -> dict:
        out = {}
        for name, v in params.items():
            d = out
            *path, last = name.split(".")
            for p in path:
                d = d.setdefault(p, {})
            d[last] = v
        return out

    @staticmethod
    def search(space: dict, method: str, objective, n_trials=None, on_trial=None, seed=0):
        """
        Minimise objective(params) over a hyperparameter space.

        space     : flat {name: spec} (flatten_space)
        method    : "none" (scalars only, one trial) | "grid" (every
                    combination of the lists) | "bayesian" (Optuna TPE,
                    n_trials; list = categorical, range dict = float/int)
        objective : params (nested dict) -> {"cost": float, ...extra values}.
                    An exception fails the trial (logged, cost inf): a too
                    large model, a diverging simulation.
        on_trial  : optional callback(record) after each trial (tracking).
        Returns (records, best): one record per trial {"number", "params"
        (flat), "status" ok | failed, "cost", "error", "time", ...extras},
        best = the ok record of lowest cost.
        """
        import itertools
        import math
        import time as _time

        ranges = [n for n, s in space.items() if isinstance(s, dict)]
        lists = [n for n, s in space.items() if isinstance(s, list)]
        if method == "none" and (ranges or lists):
            raise ValueError(f"search 'none': every hyperparameter must be one value, got lists/ranges for {ranges + lists}")
        if method == "grid" and ranges:
            raise ValueError(f"search 'grid': ranges {ranges} need 'bayesian' (give lists)")
        if method == "bayesian" and not (isinstance(n_trials, int) and n_trials > 0):
            raise ValueError("search 'bayesian': n_trials must be a positive integer")
        if method not in ("none", "grid", "bayesian"):
            raise ValueError(f"search must be 'none', 'grid' or 'bayesian', got {method!r}")

        records = []

        def _evaluate(flat):
            rec = {"number": len(records), "params": dict(flat)}
            t0 = _time.perf_counter()
            try:
                res = objective(Optimizer.unflatten(flat))
                rec.update(res)
                rec["status"] = "ok" if math.isfinite(res["cost"]) else "failed"
                rec["error"] = None if rec["status"] == "ok" else "non-finite cost"
            except Exception as e:  # noqa: BLE001 -- a failed trial must not stop the search
                rec.update(status="failed", cost=float("inf"), error=f"{type(e).__name__}: {e}")
            rec["time"] = _time.perf_counter() - t0
            records.append(rec)
            log.info(
                "  trial %d %s cost=%.4g %s%s",
                rec["number"], rec["status"], rec["cost"],
                {k: v for k, v in flat.items() if k in ranges + lists},
                f"  ({rec['error']})" if rec["error"] else "",
            )
            if on_trial is not None:
                on_trial(rec)
            return rec["cost"]

        if method in ("none", "grid"):
            names = list(space)
            choices = [space[n] if isinstance(space[n], list) else [space[n]] for n in names]
            n_total = math.prod(len(c) for c in choices)
            log.info("search %s: %d trial(s)", method, n_total)
            for combo in itertools.product(*choices):
                _evaluate(dict(zip(names, combo)))
        else:
            import optuna

            optuna.logging.set_verbosity(optuna.logging.WARNING)

            def _optuna_obj(trial):
                flat = {}
                for n, s in space.items():
                    if isinstance(s, list):
                        flat[n] = trial.suggest_categorical(n, s)
                    elif isinstance(s, dict):
                        lo, hi = s["low"], s["high"]
                        if all(isinstance(v, int) for v in (lo, hi)) and isinstance(s.get("step", 1), int):
                            flat[n] = trial.suggest_int(n, lo, hi, step=s.get("step", 1), log=bool(s.get("log", False)))
                        else:
                            v = trial.suggest_float(n, lo, hi, step=s.get("step"), log=bool(s.get("log", False)))
                            flat[n] = round(v, 12) if s.get("step") else v  # 0.15, not 0.15000000000000002
                    else:
                        flat[n] = s
                return _evaluate(flat)

            log.info("search bayesian: %d trial(s)", n_trials)
            study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
            study.optimize(_optuna_obj, n_trials=n_trials)

        ok = [r for r in records if r["status"] == "ok"]
        if not ok:
            raise RuntimeError("search: every trial failed (see the log)")
        best = min(ok, key=lambda r: r["cost"])
        log.info("search best: trial %d cost=%.4g", best["number"], best["cost"])
        return records, best

    # %% DISPATCH

    def run(self, feed, config):
        return self._mod.run(self, feed, config)

    def save(self, result, out_dir):
        self._mod.save(self, result, out_dir)

    def save_result(self, result, id_dir):
        id_dir.mkdir(parents=True, exist_ok=True)
        with open(id_dir / "result.json", "w") as f:
            json.dump(result, f, indent=2)
        log.info("Result saved.")
        self._mod.log_result(result)

    def save_data(self, result, simruns_by_method, grids_by_method, feed, id_dir):
        data_dir = id_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        self._mod.save_data(result, simruns_by_method, grids_by_method, feed, data_dir)

    def run_plots(
        self, config, feed, simruns_by_method, result, grids_by_method, plots_dir
    ):
        plots_dir.mkdir(parents=True, exist_ok=True)
        dispatch = dict(self._mod.PLOT_DISPATCH)  # copy so we can patch
        # inject HydroSphere for BEM overlay in Linear_si bode plot
        if self.hydro_sphere is not None and hasattr(self._mod, "plot_bode_with_hs"):
            dispatch["bode"] = self._mod.plot_bode_with_hs(self.hydro_sphere)
        # every plot of the scheme, saved by its function, then closed (nothing
        # shown)
        for plot_name, fn in dispatch.items():
            log.info("  plot: %s", plot_name)
            try:
                fn(feed.data, simruns_by_method, result, grids_by_method, plots_dir)
            except Exception as e:
                log.error("  plot failed [%s]: %s", plot_name, e)
            finally:
                plt.close("all")
