import time
from pathlib import Path

import numpy as np
import pandas as pd

from source.function.name_utils import safe_name
from source.function.save_pathing import save_pathing

"""
# -------------------------------------------------------------------------
# Name:            SimRun.py
# Description:     One simulated run: trajectory container (.dataset / .label)
#                   plus the fixed-step solvers and comparison plot methods.
#                   Solvers live here rather than in Model because they
#                   describe HOW you run, not WHAT the model is.
#                   SimRun satisfies the same .dataset / .label interface as
#                   DataHandle, so CFD references and model runs can be passed
#                   to the same Plotter calls without special-casing.
#
# Author:          Antoine
# Collaborator:    Bona
# Date created:    06/2026
# Project:         surrogate_hydro
# -------------------------------------------------------------------------
"""


# %% SOLVERS


class Euler:
    order = 1

    @staticmethod
    def step(model, t, X, dt):
        model.begin_step(t, X)
        k1 = model.derivative(t, X)
        return X + dt * k1, t + dt


class RK2:
    """Heun's method (explicit trapezoidal)."""

    order = 2

    @staticmethod
    def step(model, t, X, dt):
        model.begin_step(t, X)
        k1 = model.derivative(t, X)
        k2 = model.derivative(t + dt, X + dt * k1)
        return X + dt / 2 * (k1 + k2), t + dt


class RK4:
    order = 4

    @staticmethod
    def step(model, t, X, dt):
        model.begin_step(t, X)
        k1 = model.derivative(t, X)
        k2 = model.derivative(t + dt / 2, X + dt / 2 * k1)
        k3 = model.derivative(t + dt / 2, X + dt / 2 * k2)
        k4 = model.derivative(t + dt, X + dt * k3)
        return X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + dt


class Discrete:
    """Discrete map (black surrogate, Model.DiscreteModel): X(k+1) =
    model.next_state(t_k, X_k). Used for every discrete model, whatever the
    solver method asked; dt must be the model's training dt."""

    order = None

    @staticmethod
    def step(model, t, X, dt):
        model.begin_step(t, X)
        return model.next_state(t, X), t + dt


SOLVERS = {"euler": Euler, "rk2": RK2, "rk4": RK4, "discrete": Discrete}


def get_solver(method: str):
    key = method.lower()
    if key not in SOLVERS:
        raise ValueError(f"Unknown solver '{method}'. Choose from {list(SOLVERS)}")
    return SOLVERS[key]


# %% SIMRUN


_safe_name = safe_name


def _add_pto_power(dataset: pd.DataFrame):
    """
    PTO power, same definitions as DataHandle.processData:
        Pabs = -fpto * xdot     (fpto: total PTO force, written by the model)
        Pd   = -fd_pto * xdot   (damper, = B xdot^2 >= 0)   } when the PTO is
        Ps   = -fs_pto * xdot   (spring, = K x xdot)          } split (gains)
    Pabs = Pd + Ps when both exist.
    """
    if "fpto" not in dataset.columns:
        return  # no PTO in the model
    dataset["Pabs"] = -dataset["fpto"] * dataset["xdot"]
    if "fd_pto" in dataset.columns and "fs_pto" in dataset.columns:
        dataset["Pd"] = -dataset["fd_pto"] * dataset["xdot"]
        dataset["Ps"] = -dataset["fs_pto"] * dataset["xdot"]


class SimRun:
    """
    Container for one model's simulated trajectory.
    Exposes .dataset (pd.DataFrame) and .label (str) -- the same interface
    DataHandle uses -- so mixed lists of CFD references and SimRun objects
    feed directly into Plotter without any special-casing.
    """

    def __init__(self, dataset: pd.DataFrame, label: str, sim_time: float = None):
        self.dataset = dataset
        self.label = label
        self.sim_time = sim_time  # wall-clock integration time in seconds
        self.stopped_early = False  # set by simulate when early_stop_fn fired

    @classmethod
    def simulate(
        cls,
        model,
        solver,
        t0,
        t_end,
        dt,
        eta_t,
        eta_values,
        x0=0.0,
        xdot0=0.0,
        label="model",
        early_stop_fn=None,
    ):
        """
        Integrate model from t0 to t_end at fixed step dt (the last whole
        step before t_end: never past the input records).

        early_stop_fn : optional callable (t, X, eta_val) -> bool
            Called after each step. Return True to stop the simulation early.
            Used for stability checks (e.g. buoy fully submerged or out of water).
            Negligible overhead when provided; None disables the check entirely.
            The returned SimRun has stopped_early = True when it fired before
            the last step.
        """
        if getattr(model, "is_discrete", False):
            if abs(dt - model.dt) > 1e-9:
                raise ValueError(
                    f"discrete model: solver dt {dt} differs from its training dt {model.dt}"
                )
            solver = Discrete
        X = model.initial_state(x0, xdot0)
        # whole steps that fit in [t0, t_end] (rounded down): every solver
        # stage stays inside the input records (eta, CFD forces), no
        # extrapolation. The run ends up to one dt before t_end when the
        # duration is not a multiple of dt.
        n_steps = int(np.floor((t_end - t0) / dt + 1e-9))

        t_hist = np.round(t0 + np.arange(n_steps + 1) * dt, decimals=10)
        X_hist = np.empty((n_steps + 1, len(X)))
        X_hist[0] = X

        wall_start = time.perf_counter()
        stopped_early = False

        for i in range(1, n_steps + 1):
            X, _ = solver.step(model, t_hist[i - 1], X, dt)
            X_hist[i] = X
            if early_stop_fn is not None:
                eta_val = float(np.interp(t_hist[i], eta_t, eta_values))
                if early_stop_fn(t_hist[i], X, eta_val):
                    X_hist = X_hist[: i + 1]
                    t_hist = t_hist[: i + 1]
                    stopped_early = i < n_steps
                    break

        sim_time = time.perf_counter() - wall_start

        forces = model.force_postprocess(t_hist, X_hist)

        dataset = pd.DataFrame(
            {
                "t": t_hist,
                "x": X_hist[:, 0],
                "xdot": X_hist[:, 1],
                "eta": np.interp(t_hist, eta_t, eta_values),
            }
        )
        for col, values in forces.items():
            dataset[col] = values

        _add_pto_power(dataset)
        run = cls(dataset, label, sim_time=sim_time)
        run.stopped_early = stopped_early
        return run

    # divergence: |x| beyond DIVERGENCE_FACTOR body radii, or a non-finite state
    DIVERGENCE_FACTOR = 4.0

    @staticmethod
    def divergence_stop(r: float):
        """early_stop_fn of simulate that stops a diverging run: non-finite x
        or xdot, or |x| > DIVERGENCE_FACTOR * r (r: body radius). The run then
        has stopped_early = True and ends at the divergence."""
        x_max = SimRun.DIVERGENCE_FACTOR * r

        def _stop(t, X, eta_val):
            return not (np.isfinite(X[0]) and np.isfinite(X[1]) and abs(X[0]) <= x_max)

        return _stop

    def clip(self, t_warmup: float = 0.0, t_causal: float = 0.0) -> "SimRun":
        """
        Return a new SimRun with the dataset trimmed to the physically valid window:
          - discard first t_warmup seconds (radiation + excitation causal warmup)
          - discard last t_causal seconds (excitation non-causal IRF margin)
        """
        t = self.dataset["t"].to_numpy()
        t_start = t[0] + t_warmup
        t_end = t[-1] - t_causal
        mask = (t >= t_start) & (t <= t_end)
        return SimRun(
            self.dataset[mask].reset_index(drop=True), self.label, self.sim_time
        )

    @classmethod
    def load(cls, path, label=None):
        """Reconstruct a SimRun from a saved CSV (used by run_metric).
        sim_time is restored from the 'sim_time' column written by run_validate."""
        path = Path(path)
        dataset = pd.read_csv(path)
        _add_pto_power(dataset)  # recompute: also corrects CSVs saved before Pd+Ps
        sim_time = (
            float(dataset["sim_time"].iloc[0])
            if "sim_time" in dataset.columns
            else None
        )
        return cls(dataset, label or path.stem, sim_time=sim_time)

    def save(self, path, name, suffix="simrun"):
        full_path = save_pathing(path, name, suffix, ".csv")
        self.dataset.to_csv(full_path, index=False, encoding="utf-8")
        return full_path

    # %% PLOT METHODS
    # Delegate to DataHandle.plot_line so that mixed lists of
    # [DataHandle reference, SimRun, SimRun, ...] plot identically.

    @staticmethod
    def plot_states(objs, save_path=None, name=None, peaks=None):
        """x, xdot, eta, fpto, Pabs — one figure per variable.
        Pabs = Pd + Ps (damper + spring power, as in DataHandle) can be negative.
        peaks: the paired peaks of run_metric for this case ({model label:
        {"x": {side: {...}}}}, see Metric._paired_peaks). When given, the x
        figure also shows the identified peaks (crest ▲, trough ▼) of the
        reference (black) and of each model (its line colour), and the
        reference cycle boundaries (dotted vertical lines).
        """
        from source.classes.DataHandle import DataHandle
        from source.classes.Plotter import Plotter
        import matplotlib.pyplot as plt

        safe = _safe_name(name) if name else None
        for var, ylabel in [
            ("x", "x [m]"),
            ("xdot", "xdot [m/s]"),
            ("eta", "eta [m]"),
            ("fpto", "fpto [N]"),
            ("Pabs", "Pabs [W]"),
        ]:
            objs_with = [o for o in objs if var in o.dataset.columns]
            if not objs_with:
                continue
            with_peaks = var == "x" and bool(peaks)
            DataHandle.plot_line(
                objs_with,
                y=var,
                ylabel=ylabel,
                title=f"{var}  —  {name}" if name else var,
                save_path=None if with_peaks else save_path,
                name=safe,
                suffix=var,
            )
            if with_peaks:
                fig = plt.gcf()
                SimRun._draw_peaks(fig.axes[0], peaks)
                if save_path:
                    Plotter._save(fig, save_path, safe, var)

    @staticmethod
    def _draw_peaks(ax, peaks, var="x"):
        """Identified peaks of `var` (x or xdot) on its time-series axis (see plot_states)."""
        colors = {ln.get_label(): ln.get_color() for ln in ax.get_lines()}
        peaks = {lbl: d for lbl, d in peaks.items() if var in d}  # skip failed models
        if not peaks:
            return
        first = next(iter(peaks.values()))[var]
        # reference cycles: every other cycle shaded (distinct from the grid)
        t0 = first["crest"]["t0"]
        for i in range(0, len(t0) - 1, 2):
            ax.axvspan(t0[i], t0[i + 1], color="#dfe6f2", alpha=0.6, lw=0, zorder=0,
                       label="reference cycles" if i == 0 else "_")
        for side, mk in (("crest", "^"), ("trough", "v")):
            pk = first[side]
            ax.scatter(
                pk["t_ref"],
                pk["y_ref"],
                marker=mk,
                s=30,
                facecolors="none",
                edgecolors="k",
                zorder=6,
                label=f"ref {side}s",
            )
            for label, d in peaks.items():
                pm = d[var][side]
                ax.scatter(
                    pm["t_sim"],
                    pm["y_sim"],
                    marker=mk,
                    s=18,
                    color=colors.get(label, "C3"),
                    zorder=7,
                    # full label (model | solver): several solvers of one
                    # model keep distinct legend entries
                    label=f"{label} {side}s",
                )
        ax.legend(fontsize=7)

    @staticmethod
    def plot_forces(objs, save_path=None, name=None):
        """
        One figure per force term present in SimRun objects: the generic
        role columns (F_static, F_exc, F_rad, F_drag, F_hyd) first, then the
        specific ones. CFD reference included when it has the column (e.g.
        F_hyd = fhyd_cfd, written by DataHandle).
        Excludes t, x, xdot, eta, fpto, Pabs (handled by plot_states)
        and the run_validate timing columns sim_time, time_ratio.
        """
        from source.classes.DataHandle import DataHandle

        _skip = {
            "t",
            "x",
            "xdot",
            "eta",
            "fpto",
            "Pabs",
            "Pd",
            "Ps",
            "sim_time",
            "time_ratio",
        }
        safe = _safe_name(name) if name else None

        force_cols = []
        for obj in objs:
            if isinstance(obj, SimRun):
                for col in obj.dataset.columns:
                    if col not in _skip and col not in force_cols:
                        force_cols.append(col)

        # role columns first (one figure per role, all models), then the
        # specific columns
        force_cols = sorted(force_cols, key=lambda c: not c.startswith("F_"))

        for col in force_cols:
            objs_with = [o for o in objs if col in o.dataset.columns]
            DataHandle.plot_line(
                objs_with,
                y=col,
                ylabel=f"{col} [N]",
                title=f"{col}  —  {name}" if name else col,
                save_path=save_path,
                name=safe,
                suffix=col,
            )
