import logging

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

from source.classes.Narx import Narx
from source.classes.NN import NN
from source.classes.Regressor import Regressor
from source.function.fe_conv import fe_conv
from source.classes.Wave import Wave
from source.function.sea_state_utils import wavenumber

"""
# -------------------------------------------------------------------------
# Name:            Model.py
# Description:     1DOF body dynamics, built from composable
#                  force terms, physics based and data-driven
#
# force_terms (model.json). A term is a string, or a dict with parameters
# {"type": ..., "n_wave_components": ...}. Absent key = no term.
#
#   restoring (static pressure, incl. gravity -mg -> columns fhs_*):
#     linear              -K x                                   fhs_lin
#     nonlinear           sphere, eta = 0, analytic              fhs_nl
#     nonlinear_eta       flat measured eta(t), ref. z = eta (B) fhs_nl_eta
#     nonlinear_eta_z0    flat measured eta(t), ref. z = 0 (A),
#                         analytic, Giorgi Eq. 11                fhs_nl_eta_z0
#     nonlinear_eta_x     eta(x,t) from components, B, panels    fhs_nl_eta_x
#     nonlinear_eta_z0_x  eta(x,t) from components, A, panels    fhs_nl_eta_z0_x
#   radiation:  state_space                                      fr_damp (+ fr_lin)
#   fk (Froude-Krylov, dynamic incident-wave pressure only):
#     linear_conv         BEM FK IRF convolution                 f_fk_lin
#     nonlinear           panels, flat measured eta(t)           f_fk_nl
#     nonlinear_x         panels, eta(x,t) from components       f_fk_nl_x
#   diffraction (scattered wave, linear):
#     linear_conv         BEM diffraction IRF convolution        fd_lin
#   Full linear excitation = fk linear_conv + diffraction linear_conv.
#   pressure_field (static A + dynamic, one panel pass, two columns):
#     airy                flat measured eta(t)    fhs_nl_eta_z0 + f_fk_nl
#     airy_x              eta(x,t)                fhs_nl_eta_z0_x + f_fk_nl_x
#   drag:       viscous                                          f_visc
#   pto:        {"stiffness": k | "cfd", "damping": b | "cfd"}   fs_pto, fd_pto
#               ("cfd" = gains of the CFD case); absent -> no PTO
#   learned:    grey surrogate force G (run_identify scheme surrogate):
#               {"type": "narx", "target", "inputs", "path": "learned",
#                "t_past_max", "t_future_max"}; learner + regressor read
#               from <model folder>/<path> (model_dir)            f_learned
#
#   "cfd" in any category (pto included): {"type": "cfd", "force": <column>}
#   prescribes a force column of the CFD case as a time series -> column
#   cfd_<column>, role of its category. pressure_field cfd: {"static_force":
#   ..., "dynamic_force": ...}. A prescribed radiation has no states (LHS
#   mass m). Needs a CFD case (error for synthetic waves). Interpolation key
#   "cfd".
#
# Generic role columns (same name in every model, zeros if the category is
# absent), added in post-processing next to the specific columns:
#   F_static  static force (incl. -m*g)     F_exc  excitation (fk + diffraction)
#   F_rad     total radiation (= fr_lin)    F_drag viscous drag
#   F_hyd     total fluid force = F_static + m*g (if static present)
#             + F_exc + F_rad + F_drag (+ F_learned) -> comparable to CFD fhyd_cfd
#   F_learned learned force (only when the model has one)
#
# Wave components (A, w, k, phi): eta(x,t) = sum A cos(w t - k x + phi),
# waves along +x, x = 0 at the buoy centre (wave gauge position).
# The wetted surface uses the true wave (measured eta for flat terms, the
# full recomposed band for _x terms); the dynamic pressure uses the
# n_wave_components largest components (term parameter, default all).
#
# Author:          Antoine
# Collaborator:    Bona
# Date created:    06/2026
# Project:         surrogate_hydro
# -------------------------------------------------------------------------
"""


log = logging.getLogger(__name__)

# model types (model.json "type"): physics (force terms, incl. a learned
# grey term, solved by RK) | discrete (black surrogate map x(k+1), solver
# "discrete"; model.json: "pto" and "learned" instead of force_terms)
MODEL_TYPES = ("physics", "discrete")

# force_terms keys (anything else is an error)
FORCE_TERM_KEYS = (
    "restoring",
    "radiation",
    "added_mass",
    "fk",
    "diffraction",
    "pressure_field",
    "drag",
    "pto",
    "learned",
)

# learners of the surrogate models: "type" of a learned term -> class
# (predict_one, load(folder)); also the registry of the surrogate scheme
LEARNERS = {"narx": Narx, "nn": NN}

# solver.interpolation: all keys required, each "linear" | "cubic" (input
# interpolated at each RK sub-stage time) or null (frozen at the step start)
#   restoring  : measured eta of restoring nonlinear_eta, nonlinear_eta_z0
#   excitation : fk linear_conv / diffraction linear_conv series; measured eta
#                (wetted panels + Wheeler) of fk nonlinear and pressure_field airy
#   cfd        : prescribed CFD columns
INTERPOLATION_KEYS = ("restoring", "excitation", "cfd")
INTERPOLATION_KINDS = ("linear", "cubic", None)

# term types using the panel mesh + wave components, per category
PANEL_TYPES = {
    "restoring": {"nonlinear_eta_x", "nonlinear_eta_z0_x"},
    "fk": {"nonlinear", "nonlinear_x"},
    "pressure_field": {"airy", "airy_x"},
}


def parse_n_wave_components(value, where):
    """n_wave_components input: a positive integer, or "all" (every wave
    component). Returns the int, or None for "all". Anything else is an error."""
    if value == "all":
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    raise ValueError(
        f'{where}: n_wave_components must be a positive integer or "all", got {value!r}'
    )


def _uses_panels(ft):
    """True if a force term of force_terms dict ft uses the panel mesh."""
    return any(term_spec(ft.get(key))[0] in types for key, types in PANEL_TYPES.items())


def term_spec(spec):
    """Force term spec -> (type, params). spec: None | "type" | {"type": ..., ...}."""
    if spec is None:
        return None, {}
    if isinstance(spec, str):
        return spec, {}
    if isinstance(spec, dict):
        params = dict(spec)
        if "type" not in params:
            raise ValueError(f"Force term dict needs a 'type' key: {spec}")
        return params.pop("type"), params
    raise ValueError(f"Invalid force term spec: {spec!r}")


# %% FORCE TERMS


class ForceTerm:
    """Base contract. name is used as the output column when reporting forces.
    role: static | exc | rad | drag | pto -- the generic F_* column it feeds."""

    name = "force"
    role = None

    def begin_step(self, t0, X0=None):
        """Called once per outer solver step with the state at its start.
        Override to cache frozen values."""
        pass

    def compute(self, t, X, interpolate=None):
        raise NotImplementedError


class RestoringLinear(ForceTerm):
    """F = -k*x. Linear hydrostatic stiffness (fhs_lin) or PTO spring (fs_pto)."""

    def __init__(self, k, name="fhs_lin"):
        self.k = k
        self.name = name

    def compute(self, t, X, interpolate=None):
        return -self.k * X[0]


class LinearDamping(ForceTerm):
    """F = -b*xdot. PTO damping (fd_pto)."""

    def __init__(self, b, name="fd_pto"):
        self.b = b
        self.name = name

    def compute(self, t, X, interpolate=None):
        return -self.b * X[1]


class ViscousDragForce(ForceTerm):
    """
    Morison-type viscous drag: F = -c_v * |xdot| * xdot.
    Identified from the residual between CFD and BEM forces via least squares.
    """

    def __init__(self, c_v, name="f_visc"):
        self.c_v = c_v
        self.name = name

    def compute(self, t, X, interpolate=None):
        return -self.c_v * abs(X[1]) * X[1]


class RestoringNonlinear(ForceTerm):
    """
    Analytic nonlinear hydrostatic force of the sphere under a flat free
    surface at height eta(t), incl. gravity (fhs convention):
      reference="eta" (B): static pressure rho*g*(eta - z)
                           F = rho*g*V_sub - m*g                 (Archimedes)
      reference="z0"  (A): static pressure -rho*g*z
                           F = rho*g*(V_sub - eta*A_wp) - m*g    (Giorgi Eq. 11)
    eta = None -> still water (eta = 0), where A and B coincide (fhs_nl).
    """

    def __init__(
        self,
        r,
        rho,
        g,
        m,
        eta=None,
        interpolate=True,
        reference="eta",
        name="fhs_nl_eta",
    ):
        if reference not in ("eta", "z0"):
            raise ValueError("reference must be 'eta' or 'z0'")
        self.r, self.rho, self.g, self.m = r, rho, g, m
        self.eta = eta
        self.interpolate = interpolate
        self.reference = reference
        self.name = name
        self._frozen_eta = 0.0

    def begin_step(self, t0, X0=None):
        if self.eta is not None and not self.interpolate:
            self._frozen_eta = float(self.eta(t0))

    def _eta_at(self, t, interpolate):
        if self.eta is None:
            return 0.0
        use_interp = self.interpolate if interpolate is None else interpolate
        return float(self.eta(t)) if use_interp else self._frozen_eta

    def compute(self, t, X, interpolate=None):
        e = self._eta_at(t, interpolate)
        d = e - X[0]  # free surface height relative to the sphere centre
        h = np.clip(self.r + d, 0, 2 * self.r)
        Vs = np.pi * h**2 * (3 * self.r - h) / 3
        F = Vs * self.rho * self.g - self.m * self.g
        if self.reference == "z0":
            A_wp = np.pi * (self.r**2 - d**2) if abs(d) < self.r else 0.0
            F -= self.rho * self.g * e * A_wp  # lid correction (Giorgi Eq. 11)
        return float(F)


class RadiationStateSpace(ForceTerm):
    """
    Remainder-form radiation: F = -(Cr@z + Dr*xdot).
    Added mass is folded into (m + ma_inf) on the left-hand side, so this
    term is only the damping (memory) part: fr_damp, as in DataHandle.
    The total fr_lin = fr_damp - ma_inf*xddot is derived for output only
    in Model.force_postprocess.
    Pure state function -- no exogenous time-series, no begin_step needed.
    """

    def __init__(self, Ar, Br, Cr, Dr, name="fr_damp"):
        self.Ar, self.Br, self.Cr, self.Dr = Ar, Br, Cr, Dr
        self.name = name

    def compute(self, t, X, interpolate=None):
        return -(self.Cr @ X[2:] + self.Dr * X[1])

    def state_derivative(self, t, X):
        return self.Ar @ X[2:] + self.Br * X[1]


class ExcitationLinearConv(ForceTerm):
    """
    Linear excitation force fe = IRF * eta (convolution), precomputed over
    the full wave signal, wrapped in an interpolator.

    NOTE: the convolution is causal -- fe[0:n_irf] is inaccurate because
    the simulation has no wave history before t=0. Apply a t_warmup cutoff
    when computing metrics to exclude this startup transient.
    """

    def __init__(self, fe_series, t_series, interp="linear", name="fe_lin"):
        # interp: "linear" | "cubic" (at each RK sub-stage) | None (frozen per step)
        self._interp = interp1d(
            t_series,
            fe_series,
            kind=interp or "linear",
            bounds_error=False,
            fill_value=(fe_series[0], fe_series[-1]),
        )
        self.interpolate = interp is not None
        self.name = name
        self._frozen = 0.0

    def begin_step(self, t0, X0=None):
        if not self.interpolate:
            self._frozen = float(self._interp(t0))

    def compute(self, t, X, interpolate=None):
        use_interp = self.interpolate if interpolate is None else interpolate
        return float(self._interp(t)) if use_interp else self._frozen


class PanelPressure(ForceTerm):
    """
    Pressure integration over the wetted panels of the body mesh:
        F = -sum_wetted p * n_z * dS   (+ gravity -m*g with the static part)

    Panel lab position: z = z_c + x_body (heave x up), x = x_c.
    Wetted mask: z < eta, with
      surface="flat": measured eta(t) at the gauge (buoy centre), uniform
      surface="x"   : eta(x_c, t) = sum A cos(w t - k x_c + phi) from the
                      full component set (recomposed wave)
    Static part (column static_name, incl. -m*g):
      static="z0" (A): p = -rho*g*z
      static="eta"(B): p = rho*g*(eta - z)
    Dynamic part (column dynamic_name), n_max largest components, linear
    (Airy) pressure profile with Wheeler stretching, any water depth h:
      p = rho*g * sum A f_k(z_s) cos(w t [- k x_c] + phi)
      f_k(z_s) = cosh(k (z_s + h)) / cosh(k h),  z_s = h (z - eta) / (h + eta)
               (written overflow-free; deep water: f_k = exp(k (z - eta)))
    k of every component from the dispersion relation w^2 = g k tanh(k h)
    with water_depth (h in m, or "deep"), whatever k the components carry.
    The phase uses the exact sub-stage time; for surface="flat" the
    interpolate flag only freezes the measured eta (mask + Wheeler).

    compute() returns the total (used by the solver); compute_parts()
    returns {column: value} for each part (used in post-processing), from a
    single panel pass. Fully vectorised over panels x components.
    """

    def __init__(
        self,
        panels,
        rho,
        g,
        m,
        surface="flat",
        static=None,
        dynamic=False,
        wave_components=None,
        n_max=None,
        eta_t=None,
        eta_values=None,
        water_depth="deep",
        interp="linear",
        static_name=None,
        dynamic_name=None,
    ):
        if surface not in ("flat", "x"):
            raise ValueError("surface must be 'flat' or 'x'")
        if static not in (None, "z0", "eta"):
            raise ValueError("static must be None, 'z0' or 'eta'")
        if static is None and not dynamic:
            raise ValueError("PanelPressure needs a static and/or a dynamic part")

        c = np.asarray(panels["centroids"], dtype=float)
        self.zc = c[:, 2]
        self.xc = c[:, 0]
        self.nzA = np.asarray(panels["normals"], dtype=float)[:, 2] * np.asarray(
            panels["areas"], dtype=float
        )
        self.rho, self.g, self.m = rho, g, m
        self.surface, self.static, self.dynamic = surface, static, dynamic
        # interp (flat surface, measured eta): "linear" | "cubic" | None (frozen)
        self.interpolate = interp is not None
        self._frozen_eta = 0.0

        # water depth: wavenumbers recomputed from w (dispersion relation)
        self.h = None if water_depth == "deep" else float(water_depth)

        def _arrays(comps):
            a = np.asarray(comps, dtype=float).reshape(-1, 4)
            return a[:, 0], a[:, 1], wavenumber(a[:, 1], water_depth, g), a[:, 3]

        # free surface
        if surface == "flat":
            self._eta_interp = interp1d(
                eta_t,
                eta_values,
                kind=interp or "linear",
                bounds_error=False,
                fill_value=(float(eta_values[0]), float(eta_values[-1])),
            )
        else:
            if not wave_components:
                raise ValueError("surface='x' needs wave components")
            self._A_s, self._w_s, k_s, self._phi_s = _arrays(wave_components)
            self._C_s = np.exp(-1j * np.outer(self.xc, k_s))  # (n_panels, n_comp)

        # dynamic pressure components
        if dynamic:
            if not wave_components:
                raise ValueError("dynamic pressure needs wave components")
            comps = Wave.largest(wave_components, n_max)
            self.n_components = len(comps)
            self._A_d, self._w_d, self._k_d, self._phi_d = _arrays(comps)
            if self.h is not None:
                self._e2kh = np.exp(-2 * self._k_d * self.h)
            if surface == "x":
                self._C_d = np.exp(-1j * np.outer(self.xc, self._k_d))

        self.static_name = static_name
        self.dynamic_name = dynamic_name
        self.output_names = [
            n for n, on in ((static_name, static), (dynamic_name, dynamic)) if on
        ]
        self.name = "+".join(self.output_names)
        self.output_roles = {static_name: "static", dynamic_name: "exc"}

    def begin_step(self, t0, X0=None):
        if self.surface == "flat" and not self.interpolate:
            self._frozen_eta = float(self._eta_interp(t0))

    def _eta(self, t, use_interp):
        if self.surface == "flat":
            return float(self._eta_interp(t)) if use_interp else self._frozen_eta
        v = self._A_s * np.exp(1j * (self._w_s * t + self._phi_s))
        return (self._C_s @ v).real  # eta at every panel x_c

    def compute_parts(self, t, X, interpolate=None):
        use_interp = self.interpolate if interpolate is None else interpolate
        z = self.zc + X[0]
        eta = self._eta(t, use_interp)
        wet = z < eta
        z_w = z[wet]
        eta_w = eta if np.ndim(eta) == 0 else eta[wet]
        nzA = self.nzA[wet]
        rg = self.rho * self.g
        parts = {}

        if self.static is not None:
            p = -rg * z_w if self.static == "z0" else rg * (eta_w - z_w)
            parts[self.static_name] = float(-np.sum(p * nzA) - self.m * self.g)

        if self.dynamic:
            F = 0.0
            if z_w.size:
                E = self._profile(z_w, eta_w)  # Wheeler-stretched depth decay
                if self.surface == "flat":
                    p = rg * (E @ (self._A_d * np.cos(self._w_d * t + self._phi_d)))
                else:
                    v = self._A_d * np.exp(1j * (self._w_d * t + self._phi_d))
                    p = rg * ((E * self._C_d[wet]) @ v).real
                F = float(-np.sum(p * nzA))
            parts[self.dynamic_name] = F

        return parts

    def _profile(self, z, eta):
        """Depth decay f_k at the wetted panels (n_panels, n_components)."""
        if self.h is None:  # deep water
            return np.exp(np.outer(z - eta, self._k_d))
        zs = self.h * (z - eta) / (self.h + eta)  # Wheeler stretching, z_s in [-h, 0]
        # cosh(k (zs + h)) / cosh(k h), overflow-free
        return (
            np.exp(np.outer(zs, self._k_d))
            + np.exp(-np.outer(zs + 2 * self.h, self._k_d))
        ) / (1 + self._e2kh)

    def compute(self, t, X, interpolate=None):
        return float(sum(self.compute_parts(t, X, interpolate).values()))


class CFDForce(ForceTerm):
    """
    Force prescribed as a time series from a column of the CFD reference
    (DataHandle dataset), interpolated at the solver time (or frozen per step
    with interpolate=False).
    """

    def __init__(self, t_series, f_series, interp="linear", name="cfd"):
        # interp: "linear" | "cubic" (at each RK sub-stage) | None (frozen per step)
        self._interp = interp1d(
            t_series,
            f_series,
            kind=interp or "linear",
            bounds_error=False,
            fill_value=(float(f_series[0]), float(f_series[-1])),
        )
        self.interpolate = interp is not None
        self.name = name
        self._frozen = 0.0

    def begin_step(self, t0, X0=None):
        if not self.interpolate:
            self._frozen = float(self._interp(t0))

    def compute(self, t, X, interpolate=None):
        use_interp = self.interpolate if interpolate is None else interpolate
        return float(self._interp(t)) if use_interp else self._frozen


class LearnedForce(ForceTerm):
    """
    Learned force G of a grey surrogate: G(k) = learner(phi(k)), phi(k) from
    the Regressor layout of the training (OnlineRegressor). Evaluated once
    per outer solver step from the state at its start (begin_step) and held
    over the RK stages: the solver dt must be the training dt.
    Signals: eta (record, future known), x(k), xdot(k), xddot(k-1) (central
    difference of xdot, as the handled xddot), the target = past G (output
    feedback). Before the start, the history holds the initial state (0 for
    xddot and G): the first t_past_max s are a transient (time margins).
    """

    role = "learned"

    def __init__(self, learner, reg, target, eta_t, eta_values, name="f_learned"):
        self.learner, self.reg, self.target, self.name = learner, reg, target, name
        self.dt = reg.dt
        self.t_start = float(eta_t[0])
        n_steps = int(np.floor((float(eta_t[-1]) - self.t_start) / self.dt + 1e-9))
        grid = self.t_start + self.dt * np.arange(n_steps + 1)
        exo = {"eta": np.interp(grid, eta_t, eta_values)} if "eta" in reg.signals else {}
        initial = {s: 0.0 for s in reg.signals if s not in exo}
        self.online = reg.online(n_steps, exo, initial)
        self.G = np.full(n_steps + 1, np.nan)
        self.xdot = np.full(n_steps + 1, np.nan)
        self._held = 0.0

    def _k(self, t):
        k = (t - self.t_start) / self.dt
        if abs(k - round(k)) > 1e-6:
            raise ValueError(
                f"learned force: time {t} not on the training grid (dt = {self.dt} s): "
                "the solver dt must be the training dt"
            )
        return int(round(k))

    def _eval(self, k, X):
        """G at step k from the state X at t_k (computed once, then stored)."""
        if not np.isnan(self.G[k]):
            return self.G[k]
        sig, P = self.reg.signals, self.online.P
        if k == 0:  # history before the start: the initial state
            for s, v in (("x", X[0]), ("xdot", X[1])):
                if s in sig:
                    self.online.hist[s][: P + 1] = v
        self.xdot[k] = X[1]
        values = {s: v for s, v in (("x", X[0]), ("xdot", X[1])) if s in sig}
        self.online.push(k, values)
        if "xddot" in sig and k >= 1:
            if k >= 2:
                a = (self.xdot[k] - self.xdot[k - 2]) / (2 * self.dt)
            else:
                a = (self.xdot[1] - self.xdot[0]) / self.dt
            self.online.push(k - 1, {"xddot": a})
        G = self.learner.predict_one(self.online.vector(k))
        if self.target in sig:
            self.online.push(k, {self.target: G})
        self.G[k] = G
        return G

    def begin_step(self, t0, X0=None):
        self._held = self._eval(self._k(t0), X0)

    def compute(self, t, X, interpolate=None):
        # post-processing (interpolate=True, saved samples t_k): the value of
        # the step starting at t_k; integration: the held value
        if interpolate:
            return self._eval(self._k(t), X)
        return self._held


# %% DISCRETE MODEL (black surrogate)


class DiscreteModel:
    """
    Black surrogate: discrete map x(k+1) = learner(phi(k)) at the training
    dt, solved by the "discrete" solver (SimRun). State [x, xdot], xdot =
    backward difference of x (as in training; xdot0 at the start).
    Signals: eta (record, future known), x(k), xdot(k), fpto(k) = -K x(k) -
    B xdot(k) (PTO gains fed back). Before the start the history holds the
    initial state: the first t_past_max s are a transient (time margins).
    Same interface as Model for SimRun (initial_state, begin_step,
    force_postprocess); next_state instead of derivative.
    """

    is_discrete = True
    n_radiation_states = 0

    def __init__(self, learner, reg, eta_t, eta_values, stiffness, damping):
        self.learner, self.reg = learner, reg
        self.dt = reg.dt
        self.K, self.B = float(stiffness), float(damping)
        self.t_start = float(eta_t[0])
        n_steps = int(np.floor((float(eta_t[-1]) - self.t_start) / self.dt + 1e-9))
        grid = self.t_start + self.dt * np.arange(n_steps + 1)
        exo = {"eta": np.interp(grid, eta_t, eta_values)} if "eta" in reg.signals else {}
        self.online = reg.online(n_steps, exo, {s: 0.0 for s in reg.signals if s not in exo})

    def initial_state(self, x0=0.0, xdot0=0.0):
        values = {"x": x0, "xdot": xdot0, "fpto": -self.K * x0 - self.B * xdot0}
        P = self.online.P
        for s, v in values.items():
            if s in self.reg.signals:
                self.online.hist[s][: P + 1] = v
        return np.array([x0, xdot0], dtype=float)

    def begin_step(self, t0, X0=None):
        pass

    def next_state(self, t, X):
        k = (t - self.t_start) / self.dt
        if abs(k - round(k)) > 1e-6:
            raise ValueError(
                f"discrete model: time {t} not on the training grid (dt = {self.dt} s): "
                "the solver dt must be the training dt"
            )
        k = int(round(k))
        values = {"x": X[0], "xdot": X[1], "fpto": -self.K * X[0] - self.B * X[1]}
        self.online.push(k, {s: v for s, v in values.items() if s in self.reg.signals})
        x_next = self.learner.predict_one(self.online.vector(k))
        return np.array([x_next, (x_next - X[0]) / self.dt])

    def force_postprocess(self, t_hist, X_hist):
        """PTO force only (no force terms): fs_pto, fd_pto, fpto."""
        fs = -self.K * X_hist[:, 0]
        fd = -self.B * X_hist[:, 1]
        return {"fs_pto": fs, "fd_pto": fd, "fpto": fs + fd}

    @classmethod
    def from_config(cls, model_def, eta_t, eta_values, pto=None, reference=None, model_dir=None):
        learned = model_def.get("learned")
        if learned is None or model_dir is None:
            raise ValueError("discrete model: needs a 'learned' entry and model_dir (model folder)")
        if learned.get("type") not in LEARNERS:
            raise ValueError(f"learned: type {learned.get('type')!r}, available {list(LEARNERS)}")
        folder = Path(model_dir) / learned["path"]
        with open(folder / "regressor.json") as f:
            reg = Regressor.from_dict(json.load(f))
        spec = pto if pto is not None else model_def.get("pto")
        if spec is None:
            raise ValueError("discrete model: a PTO is required (model 'pto' or pto argument)")
        gains = {}
        for key in ("stiffness", "damping"):
            v = spec[key]
            if v == "cfd":
                if reference is None or getattr(reference, key) is None:
                    raise ValueError(f"discrete model: pto {key} 'cfd' needs a CFD case with PTO gains")
                v = getattr(reference, key)
            gains[key] = float(v)
        return cls(LEARNERS[learned["type"]].load(folder), reg, eta_t, eta_values,
                   gains["stiffness"], gains["damping"])


# %% MODEL


class Model:
    """
    Equation of motion: (m + ma_inf)*xddot = sum(forces), ma_inf > 0 only
    with the force term added_mass (-ma_inf*xddot moved to the left).
    Linear vs weakly nonlinear = same class, different restoring term.
    """

    def __init__(
        self, m, forces, ma_inf=0.0, radiation_term=None, n_radiation_states=0, g=9.81
    ):
        self.m = m
        self.g = g
        self.ma_inf = ma_inf
        self.forces = forces
        self.radiation_term = radiation_term
        self.n_radiation_states = n_radiation_states

    def begin_step(self, t0, X0=None):
        for force in self.forces:
            force.begin_step(t0, X0)

    def derivative(self, t, X):
        F = sum(force.compute(t, X) for force in self.forces)
        xdot = X[1]
        xddot = F / (self.m + self.ma_inf)
        if self.radiation_term is not None:
            return np.concatenate(
                ([xdot, xddot], self.radiation_term.state_derivative(t, X))
            )
        return np.array([xdot, xddot])

    def initial_state(self, x0=0.0, xdot0=0.0):
        """
        Return the augmented initial state vector [x, xdot, z1, z2, ...].
        NOTE: x0/xdot0 are scalars covering the physics-model case.
        Data-driven models that require a past-window of inputs as their
        "initial state" need a different entry point -- to be designed when
        a data-driven model is added.
        """
        return np.concatenate(([x0, xdot0], np.zeros(self.n_radiation_states)))

    def force_postprocess(self, t_hist, X_hist):
        """
        Re-evaluate every force term over a recorded trajectory with
        interpolate=True, regardless of how the term was configured during
        integration. Returns {term.name: array} for all output columns.
        The saved values are the forces applied by the solver: at a saved
        time t_i a frozen input (interpolation null) holds its value at t_i,
        which is what the interpolated input gives at t_i. Frozen and
        interpolated inputs differ only at the intermediate solver stages
        inside a step, which are not saved.

        With state-space radiation, also returns fr_lin, the total linear
        radiation force incl. added mass (same convention as DataHandle):
            fr_lin = fr_damp - ma_inf * xddot,  xddot = sum(F) / (m + ma_inf)
        This is output only -- the dynamics keep ma_inf on the left-hand side,
        so nothing is counted twice. Equivalent form of the equation of motion:
            m * xddot = fr_lin + (all other force terms)
        Do not add fr_damp and fr_lin together: fr_lin already contains fr_damp.
        """
        n = len(t_hist)
        out = {}

        def _unique(name):
            # two terms with the same column (e.g. restoring + pressure_field
            # both giving fhs_nl_eta_z0): keep both, suffix the second
            if name not in out:
                return name
            i = 2
            while f"{name}_{i}" in out:
                i += 1
            log.warning(
                "Duplicate force column '%s' -- saved as '%s_%d'", name, name, i
            )
            return f"{name}_{i}"

        roles = {}  # output column -> role
        for force in self.forces:
            if hasattr(force, "compute_parts"):
                rows = [
                    force.compute_parts(t, X, interpolate=True)
                    for t, X in zip(t_hist, X_hist)
                ]
                for col in force.output_names:
                    name = _unique(col)
                    out[name] = np.array([r[col] for r in rows], dtype=float)
                    roles[name] = force.output_roles[col]
            else:
                name = _unique(force.name)
                out[name] = np.asarray(
                    [
                        force.compute(t, X, interpolate=True)
                        for t, X in zip(t_hist, X_hist)
                    ],
                    dtype=float,
                ).reshape(n)
                roles[name] = force.role

        ma_inf = float(np.squeeze(self.ma_inf))
        xddot = np.sum(list(out.values()), axis=0) / (self.m + ma_inf)
        if self.radiation_term is not None:
            out["fr_lin"] = out[self.radiation_term.name] - ma_inf * xddot

        # generic role columns (computed after fr_lin: not part of its sum)
        def _sum(role):
            cols = [c for c, r in roles.items() if r == role]
            return np.sum([out[c] for c in cols], axis=0) if cols else np.zeros(n)

        if any(r == "learned" for r in roles.values()):
            out["F_learned"] = _sum("learned")
        has_static = any(r == "static" for r in roles.values())
        out["F_static"] = _sum("static")
        out["F_exc"] = _sum("exc")
        # total radiation: rad-role columns minus the added-mass force kept on
        # the LHS (state space: = fr_lin; CFD fr_lin column: = the column)
        out["F_rad"] = _sum("rad") - ma_inf * xddot
        out["F_drag"] = _sum("drag")
        out["fpto"] = _sum("pto")  # total PTO force, whatever the PTO term
        out["F_hyd"] = (
            out["F_static"]
            + (self.m * self.g if has_static else 0.0)
            + out["F_exc"]
            + out["F_rad"]
            + out["F_drag"]
            + out.get("F_learned", 0.0)
        )
        return out

    def forces_on_motion(self, t, x, xdot, exclude_roles=("pto",)):
        """
        Sum of the force terms evaluated along a prescribed motion (e.g. the
        CFD x, xdot), inputs interpolated, terms whose role is in
        exclude_roles left out. Radiation states are integrated from xdot
        with RK4, input linear between samples (as DataHandle.processData),
        started at 0: the first t_warmup s are not valid.
        Not used by the pipelines (the grey surrogate learns its target
        column as is): a tool to build or check a target.
        """
        t = np.asarray(t, dtype=float)
        n = len(t)
        X = np.zeros((n, 2 + self.n_radiation_states))
        X[:, 0], X[:, 1] = x, xdot
        rt = self.radiation_term
        if rt is not None:
            z = np.zeros((n, self.n_radiation_states))
            for k in range(1, n):
                h = t[k] - t[k - 1]
                u0, u1 = X[k - 1, 1], X[k, 1]
                uh = 0.5 * (u0 + u1)
                k1 = rt.Ar @ z[k - 1] + rt.Br * u0
                k2 = rt.Ar @ (z[k - 1] + 0.5 * h * k1) + rt.Br * uh
                k3 = rt.Ar @ (z[k - 1] + 0.5 * h * k2) + rt.Br * uh
                k4 = rt.Ar @ (z[k - 1] + h * k3) + rt.Br * u1
                z[k] = z[k - 1] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            X[:, 2:] = z
        total = np.zeros(n)
        for force in self.forces:
            if force.role in exclude_roles:
                continue
            total += np.array(
                [float(np.squeeze(force.compute(ti, Xi, interpolate=True))) for ti, Xi in zip(t, X)]
            )
        return total

    @classmethod
    def from_config(
        cls,
        model_def,
        hydro_sphere,
        eta_t,
        eta_values,
        wave_components=None,
        pto=None,
        interpolation=None,
        reference=None,
        model_dir=None,
    ):
        """
        Build a Model from a model definition dict and a pre-instantiated
        HydroSphere. PTO: the model's "pto" term (absent -> no PTO); the pto
        argument {"stiffness", "damping"}, used by the identification schemes
        (e.g. gains being optimised), overrides it. reference: CFD DataHandle
        of the wave case, needed by the "cfd" options (None for synthetic).
        model_dir: folder of the model definition, needed by a learned term
        (its learner and regressor files).
        """
        model_type = model_def.get("type")
        if model_type not in MODEL_TYPES:
            raise ValueError(
                f"model.json 'type' must be one of {list(MODEL_TYPES)}, got {model_type!r}"
            )
        if model_type == "discrete":
            return DiscreteModel.from_config(
                model_def, eta_t, eta_values, pto=pto, reference=reference, model_dir=model_dir
            )
        interpolation = interpolation or {}
        if set(interpolation) != set(INTERPOLATION_KEYS) or not all(
            v in INTERPOLATION_KINDS for v in interpolation.values()
        ):
            raise ValueError(
                f"solver.interpolation must give exactly the keys "
                f'{list(INTERPOLATION_KEYS)}, each "linear", "cubic" or null; '
                f"got {interpolation}"
            )
        body = model_def["body"]
        r = hydro_sphere.r
        rho = body.get("rho", 1025)
        g = body.get("g", 9.81)

        m = hydro_sphere.mass
        S = hydro_sphere.stiffness

        ft = model_def["force_terms"]
        unknown_keys = set(ft) - set(FORCE_TERM_KEYS)
        missing_keys = set(FORCE_TERM_KEYS) - set(ft)
        if unknown_keys or missing_keys:
            raise ValueError(
                f"force_terms must give every key ({', '.join(FORCE_TERM_KEYS)}), "
                "null for no term. "
                f"Unknown: {sorted(unknown_keys) or 'none'}; "
                f"missing: {sorted(missing_keys) or 'none'}"
            )
        forces = []
        ma_inf = 0.0
        radiation_term = None
        n_radiation_states = 0

        rest_type, rest_p = term_spec(ft.get("restoring"))
        rad_type, rad_p = term_spec(ft.get("radiation"))
        am_type, _ = term_spec(ft.get("added_mass"))
        fk_type, fk_p = term_spec(ft.get("fk"))
        diff_type, diff_p = term_spec(ft.get("diffraction"))
        pf_type, pf_p = term_spec(ft.get("pressure_field"))

        if _uses_panels(ft):
            if not hasattr(hydro_sphere, "water_depth"):
                raise RuntimeError(
                    "HydroSphere has no water_depth -- regenerate the pkl with "
                    "run_makeHydroSphere (water_depth input)."
                )
            if getattr(hydro_sphere, "panels", None) is None:
                raise RuntimeError(
                    "Panel force terms need a mesh -- call hydro_sphere.make_mesh() "
                    "(run_makeHydroSphere) before building the model."
                )
            if not wave_components:
                raise ValueError(
                    "Panel force terms need wave components -- pass "
                    "Wave.component_tuples() or DataHandle.wave_components()."
                )

        def _panel(surface, static, dynamic, params, interp_key, sname, dname):
            # dynamic pressure: n_wave_components required (int or "all");
            # static-only: no parameter (the wetted surface always uses the
            # full wave)
            allowed = {"n_wave_components"} if dynamic else set()
            what = dname or sname
            unknown = set(params) - allowed
            if unknown:
                raise ValueError(
                    f"{what}: unknown parameter(s) {sorted(unknown)}. "
                    f"Available: {sorted(allowed) or 'none'}"
                )
            n_max = None
            if dynamic:
                if "n_wave_components" not in params:
                    raise ValueError(
                        f"{what}: missing parameter 'n_wave_components' "
                        '(positive integer or "all")'
                    )
                n_max = parse_n_wave_components(params["n_wave_components"], what)
            return PanelPressure(
                hydro_sphere.panels,
                rho,
                g,
                m,
                surface=surface,
                static=static,
                dynamic=dynamic,
                wave_components=wave_components,
                n_max=n_max,
                eta_t=eta_t,
                eta_values=eta_values,
                water_depth=hydro_sphere.water_depth,
                interp=interpolation[interp_key] if interp_key else "linear",
                static_name=sname,
                dynamic_name=dname,
            )

        def _eta_measured(kind):
            return interp1d(
                eta_t,
                eta_values,
                kind=kind or "linear",
                bounds_error=False,
                fill_value=0.0,
            )

        def _tag(start, role):
            for f in forces[start:]:
                f.role = role

        def _need_ref(what):
            if reference is None:
                raise ValueError(
                    f"{what} needs a CFD case as wave source (cfd_case) -- "
                    "there is no CFD data for synthetic waves."
                )

        def _cfd(params, what, column_key="force"):
            """CFDForce from a force column of the CFD reference."""
            _need_ref(what)
            col = params.get(column_key)
            if col is None:
                raise ValueError(f"{what}: missing parameter '{column_key}'")
            if col not in reference.dataset.columns:
                raise ValueError(
                    f"{what}: column '{col}' not in the CFD case. Available: "
                    f"{list(reference.dataset.columns)}"
                )
            return CFDForce(
                reference.dataset["t"].to_numpy(),
                reference.dataset[col].to_numpy(),
                interp=interpolation["cfd"],
                name=f"cfd_{col}",
            )

        # restoring (static pressure, incl. gravity)
        i0 = len(forces)
        if rest_type is None:
            pass
        elif rest_type == "linear":
            forces.append(RestoringLinear(S, name="fhs_lin"))
        elif rest_type == "nonlinear":
            forces.append(RestoringNonlinear(r, rho, g, m, eta=None, name="fhs_nl"))
        elif rest_type in ("nonlinear_eta", "nonlinear_eta_z0"):
            forces.append(
                RestoringNonlinear(
                    r,
                    rho,
                    g,
                    m,
                    eta=_eta_measured(interpolation["restoring"]),
                    interpolate=interpolation["restoring"] is not None,
                    reference="eta" if rest_type == "nonlinear_eta" else "z0",
                    name={
                        "nonlinear_eta": "fhs_nl_eta",
                        "nonlinear_eta_z0": "fhs_nl_eta_z0",
                    }[rest_type],
                )
            )
        elif rest_type == "nonlinear_eta_x":
            forces.append(_panel("x", "eta", False, rest_p, None, "fhs_nl_eta_x", None))
        elif rest_type == "nonlinear_eta_z0_x":
            forces.append(
                _panel("x", "z0", False, rest_p, None, "fhs_nl_eta_z0_x", None)
            )
        elif rest_type == "cfd":
            forces.append(_cfd(rest_p, "restoring cfd"))
        else:
            raise ValueError(
                f"Unknown restoring '{rest_type}'. Available: linear, nonlinear, "
                "nonlinear_eta, nonlinear_eta_z0, nonlinear_eta_x, nonlinear_eta_z0_x, cfd"
            )

        _tag(i0, "static")

        # radiation
        i0 = len(forces)
        if rad_type == "state_space":
            rad_ss = hydro_sphere.rad_ss
            radiation_term = RadiationStateSpace(
                rad_ss["Ar"],
                rad_ss["Br"],
                rad_ss["Cr"],
                rad_ss["Dr"],
                name="fr_damp",
            )
            forces.append(radiation_term)
            n_radiation_states = rad_ss["Ar"].shape[0]
        elif rad_type == "cfd":
            forces.append(_cfd(rad_p, "radiation cfd"))
        elif rad_type is not None:
            raise ValueError(
                f"Unknown radiation '{rad_type}'. Available: state_space, cfd"
            )

        _tag(i0, "rad")

        # added mass: force -ma_inf*xddot, implicit in xddot, so it is moved
        # to the left-hand side: (m + ma_inf)*xddot = sum(forces)
        if am_type == "bem_inf":
            ma_inf = hydro_sphere.ma_inf
        elif am_type is not None:
            raise ValueError(f"Unknown added_mass '{am_type}'. Available: bem_inf")

        def _conv(irf, interp_key, name):
            """Linear convolution of the measured eta with a BEM IRF."""
            series = fe_conv(eta_values, irf, eta_t, hydro_sphere.t_irf)
            return ExcitationLinearConv(
                series, eta_t, interp=interpolation[interp_key], name=name
            )

        # Froude-Krylov (dynamic incident-wave pressure; interpolation key "excitation")
        i0 = len(forces)
        if fk_type is None:
            pass
        elif fk_type == "linear_conv":
            forces.append(_conv(hydro_sphere.fk_irf, "excitation", "f_fk_lin"))
        elif fk_type == "nonlinear":
            forces.append(
                _panel("flat", None, True, fk_p, "excitation", None, "f_fk_nl")
            )
        elif fk_type == "nonlinear_x":
            forces.append(_panel("x", None, True, fk_p, None, None, "f_fk_nl_x"))
        elif fk_type == "cfd":
            forces.append(_cfd(fk_p, "fk cfd"))
        else:
            raise ValueError(
                f"Unknown fk '{fk_type}'. Available: linear_conv, nonlinear, "
                "nonlinear_x, cfd"
            )

        # diffraction (linear; interpolation key "excitation")
        if diff_type is None:
            pass
        elif diff_type == "linear_conv":
            forces.append(_conv(hydro_sphere.diff_irf, "excitation", "fd_lin"))
        elif diff_type == "cfd":
            forces.append(_cfd(diff_p, "diffraction cfd"))
        else:
            raise ValueError(
                f"Unknown diffraction '{diff_type}'. Available: linear_conv, cfd"
            )

        _tag(i0, "exc")

        # pressure field (static A + dynamic in one panel pass; roles per part)
        if pf_type is None:
            pass
        elif pf_type == "airy":
            forces.append(
                _panel(
                    "flat", "z0", True, pf_p, "excitation", "fhs_nl_eta_z0", "f_fk_nl"
                )
            )
        elif pf_type == "airy_x":
            forces.append(
                _panel("x", "z0", True, pf_p, None, "fhs_nl_eta_z0_x", "f_fk_nl_x")
            )
        elif pf_type == "cfd":
            i_pf = len(forces)
            if "static_force" in pf_p:
                forces.append(_cfd(pf_p, "pressure_field cfd", "static_force"))
                _tag(i_pf, "static")
            i_pf = len(forces)
            if "dynamic_force" in pf_p:
                forces.append(_cfd(pf_p, "pressure_field cfd", "dynamic_force"))
                _tag(i_pf, "exc")
        else:
            raise ValueError(
                f"Unknown pressure_field '{pf_type}'. Available: airy, airy_x, cfd"
            )

        # PTO: model "pto" term ({"stiffness", "damping"} or "cfd" option);
        # absent -> no PTO. The pto argument (identification) overrides it.
        i0 = len(forces)
        pto_spec = ft.get("pto")
        if pto is not None:
            pto_spec = {"stiffness": pto["stiffness"], "damping": pto["damping"]}
        if pto_spec is None:
            pass
        elif isinstance(pto_spec, dict) and pto_spec.get("type") == "cfd":
            forces.append(_cfd(pto_spec, "pto cfd"))
        elif isinstance(pto_spec, dict):
            gains = {}
            for key in ("stiffness", "damping"):
                v = pto_spec.get(key)
                if v is None:
                    raise ValueError(f"pto: missing parameter '{key}'")
                if v == "cfd":
                    _need_ref(f"pto {key} 'cfd'")
                    v = getattr(reference, key)
                    if v is None:
                        raise ValueError(
                            f"pto {key} 'cfd': the reference case has no PTO gains "
                            "(wave-only case) -- give numeric gains"
                        )
                gains[key] = float(v)
            forces.append(RestoringLinear(gains["stiffness"], name="fs_pto"))
            forces.append(LinearDamping(gains["damping"], name="fd_pto"))
        else:
            raise ValueError(
                'pto must be {"stiffness": ..., "damping": ...} or '
                '{"type": "cfd", "force": ...}'
            )

        _tag(i0, "pto")

        # viscous drag -- c_v identified by run_optimize, stored in model_def["identified"]
        i0 = len(forces)
        drag_type, drag_p = term_spec(ft.get("drag"))
        if drag_type is None:
            pass
        elif drag_type == "cfd":
            forces.append(_cfd(drag_p, "drag cfd"))
        elif drag_type == "viscous":
            c_v = model_def.get("identified", {}).get("c_v")
            if c_v is None:
                raise ValueError(
                    "Viscous drag model requires an identified c_v -- "
                    "run run_optimize.py with scheme 'viscous_drag' first."
                )
            forces.append(ViscousDragForce(float(c_v), name="f_visc"))
        else:
            raise ValueError(f"Unknown drag '{drag_type}'. Available: viscous, cfd")
        _tag(i0, "drag")

        # learned force (grey surrogate)
        i0 = len(forces)
        learned = ft.get("learned")
        if learned is not None:
            if model_dir is None:
                raise ValueError("learned force term: from_config needs model_dir (model folder)")
            kind = learned.get("type")
            if kind not in LEARNERS:
                raise ValueError(f"learned: type {kind!r}, available {list(LEARNERS)}")
            folder = Path(model_dir) / learned["path"]
            with open(folder / "regressor.json") as f:
                reg = Regressor.from_dict(json.load(f))
            forces.append(
                LearnedForce(LEARNERS[kind].load(folder), reg, learned["target"], eta_t, eta_values)
            )
        _tag(i0, "learned")

        return cls(
            m=m,
            forces=forces,
            ma_inf=ma_inf,
            radiation_term=radiation_term,
            n_radiation_states=n_radiation_states,
            g=g,
        )

    @staticmethod
    def compute_time_margins(model_def: dict, hydro_sphere) -> tuple:
        """
        Compute (t_warmup, t_causal) time margins in seconds from the model definition.

        t_warmup : time to skip at the START of the simulation before results
                   are physically valid. Driven by:
                   - radiation state-space: 30s hardcoded (state initialised at 0)
                   - excitation IRF causal side: t_irf[-1] (positive end)
                   Conservative = max across all force terms.

        t_causal   : time to exclude from the END of the simulation. Driven by:
                   - excitation IRF non-causal side: |t_irf[0]| (negative end)
                     The convolution cannot see future η beyond the signal end.
                   - radiation: 0 (looks backward only, no end effect)
                   Conservative = max across all force terms.

        Parameters
        ----------
        model_def     : dict from model.json
        hydro_sphere  : HydroSphere object (provides t_irf)

        Returns
        -------
        (t_warmup, t_causal) : both in seconds, both >= 0
        """
        ft = model_def.get("force_terms") or {}  # None: discrete model
        t_warmup = 0.0
        t_causal = 0.0

        # radiation state-space: states initialised to 0, need ~30s to stabilise
        if term_spec(ft.get("radiation"))[0] == "state_space":
            t_warmup = max(t_warmup, 30.0)

        # IRF convolutions (fk / diffraction linear_conv): eta is unknown before
        # and after the record, so the first t_irf[-1] s and the last
        # |t_irf[0]| s of the convolved force are not valid. Terms without an
        # IRF (nonlinear FK, pressure_field) need no margin; run_validate
        # takes the largest margins across the models of a run anyway.
        fk_type = term_spec(ft.get("fk"))[0]
        diff_type = term_spec(ft.get("diffraction"))[0]
        if fk_type == "linear_conv" or diff_type == "linear_conv":
            t_irf = hydro_sphere.t_irf
            # positive side: causal warmup
            t_warmup = max(t_warmup, float(t_irf[-1]))
            # negative side: non-causal end clip
            t_causal = max(t_causal, float(abs(t_irf[0])))

        # learned term: its inputs need the physics terms valid (training
        # used the same margins), then a full regressor history (held
        # constant before the start); eta future beyond the record is held
        learned = ft.get("learned") or model_def.get("learned")
        if learned is not None:
            t_warmup += float(learned["t_past_max"])
            t_causal += float(learned["t_future_max"])

        return float(t_warmup), float(t_causal)

    @staticmethod
    def needs_wave_components(model_def: dict) -> bool:
        """True if any force term of the model uses the wave components."""
        return _uses_panels(model_def.get("force_terms") or {})
