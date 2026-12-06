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
    def load_base_model(name: str):
        """Load model definition and HydroSphere from models/<name>/."""
        import pickle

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
        # shown; the rerun option "load saved figures" reopens them)
        for plot_name, fn in dispatch.items():
            log.info("  plot: %s", plot_name)
            try:
                fn(feed.data, simruns_by_method, result, grids_by_method, plots_dir)
            except Exception as e:
                log.error("  plot failed [%s]: %s", plot_name, e)
            finally:
                plt.close("all")
