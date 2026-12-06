from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from source.function.error_utils import metricError

"""
# -------------------------------------------------------------------------
# Name:            Objective.py
# Description:     Flexible objective class for identification schemes.
#                   An objective is any callable (simrun, ref_obj) -> float,
#                   registered by name in OBJECTIVES. The config references
#                   the name; adding a new objective is one line in the
#                   registry with no class changes.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    07/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""


# %% HELPERS


def _interp(simrun, ref_obj, variable: str) -> tuple:
    """
    Interpolate simrun variable onto ref_obj time grid, restricted to the
    simrun time range. Returns (y_sim, y_ref) both clipped to the valid window.
    This avoids extrapolation into the transient period that was clipped out.
    """
    t_ref = ref_obj.dataset["t"].to_numpy()
    t_sim = simrun.dataset["t"].to_numpy()
    y_sim_data = simrun.dataset[variable].to_numpy()
    # mask reference to simrun valid window
    mask = (t_ref >= t_sim[0]) & (t_ref <= t_sim[-1])
    if not mask.any():
        raise ValueError(
            f"objective: simulation window [{t_sim[0]:.2f}, {t_sim[-1]:.2f}] s does "
            f"not overlap the reference [{t_ref[0]:.2f}, {t_ref[-1]:.2f}] s"
        )
    t_ref_v = t_ref[mask]
    y_sim = np.interp(t_ref_v, t_sim, y_sim_data)
    y_ref = ref_obj.dataset[variable].to_numpy()[mask]
    return y_sim, y_ref


def _is_valid(y: np.ndarray, limit: float = 1e6) -> bool:
    return bool(np.all(np.isfinite(y)) and np.max(np.abs(y)) < limit)


# %% OBJECTIVE REGISTRY


def _rmse(variable: str):
    def fn(simrun, ref_obj):
        y_sim, y_ref = _interp(simrun, ref_obj, variable)
        if not _is_valid(y_sim):
            return np.inf
        return metricError(y_sim, y_ref, "rmse")

    return fn


def _nrmse(variable: str, norm: str = "range"):
    metric = f"nrmse_{norm}"

    def fn(simrun, ref_obj):
        y_sim, y_ref = _interp(simrun, ref_obj, variable)
        if not _is_valid(y_sim):
            return np.inf
        return metricError(y_sim, y_ref, metric)

    return fn


# Absorbed power Pabs = -fpto * xdot (= Pd + Ps): the "Pabs" column written by
# SimRun (simulation, its own PTO) and DataHandle (CFD). Valid for any PTO
# model (nonlinear, lossy), unlike B * xdot^2 which holds for a linear damper only.


def _mean_Pabs(simrun, ref_obj):
    xdot_sim, _ = _interp(simrun, ref_obj, "xdot")
    if not _is_valid(xdot_sim):
        return np.inf
    P_sim, _ = _interp(simrun, ref_obj, "Pabs")
    return float(np.mean(P_sim))


def _mean_Pd(simrun, ref_obj):
    """Mean damper power Pd = -fd_pto * xdot (= B xdot^2)."""
    xdot_sim, _ = _interp(simrun, ref_obj, "xdot")
    if not _is_valid(xdot_sim):
        return np.inf
    P_sim, _ = _interp(simrun, ref_obj, "Pd")
    return float(np.mean(P_sim))


def _rmse_Pabs(simrun, ref_obj):
    xdot_sim, _ = _interp(simrun, ref_obj, "xdot")
    if not _is_valid(xdot_sim):
        return np.inf
    P_sim, P_ref = _interp(simrun, ref_obj, "Pabs")
    return metricError(P_sim, P_ref, "rmse")


OBJECTIVES: dict[str, Callable] = {
    "rmse_x": _rmse("x"),
    "rmse_xdot": _rmse("xdot"),
    "nrmse_x": _nrmse("x", "range"),
    "nrmse_xdot": _nrmse("xdot", "range"),
    "mean_Pabs": _mean_Pabs,
    "mean_Pd": _mean_Pd,
    "rmse_Pabs": _rmse_Pabs,
}


# %% OBJECTIVE CLASS


@dataclass
class Objective:
    """
    Wraps an (simrun, ref_obj) -> float callable with a direction and name.

    Parameters
    ----------
    name      : key in OBJECTIVES, used for logging and result keys
    direction : "minimize" | "maximize"
    fn        : the callable — set automatically from name via from_dict()
    """

    name: str
    direction: str = "minimize"
    fn: Callable = field(default=None, repr=False)

    def __post_init__(self):
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(
                f"objective direction must be 'minimize' or 'maximize', got "
                f"{self.direction!r}"
            )
        if self.fn is None:
            if self.name not in OBJECTIVES:
                hint = (
                    f" ('{self.name}' was renamed '{self.name.replace('P_abs', 'Pabs')}')"
                    if "P_abs" in self.name
                    else ""
                )
                raise ValueError(
                    f"Unknown objective '{self.name}'{hint}. Available: {list(OBJECTIVES)}"
                )
            self.fn = OBJECTIVES[self.name]

    def sign(self) -> float:
        return 1.0 if self.direction == "minimize" else -1.0

    def compute(self, simrun, ref_obj) -> float:
        """
        Evaluate objective. Returns sign * fn(simrun, ref_obj) so scipy
        always minimises regardless of direction. A diverged simulation
        (fn returns inf/NaN) always gets +inf, the worst value, whatever
        the direction.

        Parameters
        ----------
        simrun  : SimRun  — output of SimRun.simulate()
        ref_obj : DataHandle — CFD reference for this sea state.
                  Provides reference time grid, state columns, and damping.
        """
        val = self.fn(simrun, ref_obj)
        if not np.isfinite(val):
            return np.inf
        return self.sign() * val

    def value(self, simrun, ref_obj) -> float:
        """The objective itself, without the optimisation sign: the value to
        store and report (compute() is what the optimiser minimises).
        NaN for a diverged simulation."""
        val = float(self.fn(simrun, ref_obj))
        return val if np.isfinite(val) else np.nan

    def unsigned(self, costs):
        """Signed costs from compute() back to objective values (NaN where
        the simulation diverged)."""
        costs = np.asarray(costs, dtype=float)
        return np.where(np.isfinite(costs), self.sign() * costs, np.nan)

    def best(self, values: dict):
        """Key of the best finite value of {key: value} for this direction
        (None if no value is finite)."""
        finite = {k: v for k, v in values.items() if np.isfinite(v)}
        if not finite:
            return None
        pick = min if self.direction == "minimize" else max
        return pick(finite, key=finite.get)

    def label(self) -> str:
        return self.name

    @classmethod
    def from_dict(cls, d) -> "Objective":
        """
        Build from config dict or string shorthand.
        String: "rmse_x"
        Dict:   {"name": "rmse_x", "direction": "minimize"}
        """
        if isinstance(d, str):
            return cls(name=d)
        return cls(
            name=d.get("name", "rmse_x"),
            direction=d.get("direction", "minimize"),
        )
