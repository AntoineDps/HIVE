import numpy as np

"""
# -------------------------------------------------------------------------
# Name:            Regressor.py
# Description:     Regressor vector phi(k) of the surrogate (data-driven)
#                   models: at each time step k, the past, current and
#                   future samples of the input signals, merged into one
#                   vector. Lags are samples of the dataset time step dt
#                   (no resampling). Same layout offline (training matrix,
#                   Regressor.matrix) and online (simulation, OnlineRegressor),
#                   so training and simulation see the same inputs.
#
#                   Report notation (ARX / KGP): t_past of the output = n_a,
#                   t_past of an input = n_b, t_future = input advance
#                   (negative delay n_k).
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

# signals with a known future (exogenous): only the wave elevation for now.
# A prescribed PTO force could be added later; PTO gains feed back the state,
# so their fpto has no known future.
EXOGENOUS_FUTURE = ("eta",)


def _n_samples(seconds, dt, what):
    """Window length in seconds -> whole number of samples of dt."""
    if seconds is None or seconds < 0:
        raise ValueError(f"{what}: window must be a number >= 0 s, got {seconds!r}")
    n = seconds / dt
    if abs(n - round(n)) > 1e-6:
        raise ValueError(
            f"{what}: window {seconds} s is not a multiple of the data time step "
            f"dt = {dt} s"
        )
    return int(round(n))


class Regressor:
    """
    Layout of the regressor vector phi(k).

    Parameters
    ----------
    t_past   : {signal: seconds} past window of each signal (0 = current
               sample only). The order of the keys is the order of the blocks
               in phi.
    t_future : {signal: seconds} future window, exogenous signals only
               (EXOGENOUS_FUTURE). Missing signal = 0.
    dt       : data time step (s): lag spacing.
    no_current : signals whose current sample k is excluded (only k-1 ...
               k-n): the predicted output fed back (grey target) and xddot
               (implicit at the current step). Their t_past must be > 0.

    Block of signal s in phi(k):
        s(k-n_past), ..., s(k-1), [s(k)], s(k+1), ..., s(k+n_future)
    """

    def __init__(self, t_past: dict, t_future: dict, dt: float, no_current=()):
        if not t_past:
            raise ValueError("Regressor: t_past must give at least one signal")
        unknown = set(t_future) - set(t_past)
        if unknown:
            raise ValueError(
                f"Regressor: t_future signal(s) {sorted(unknown)} not in t_past"
            )
        not_exo = [s for s, v in t_future.items() if v and s not in EXOGENOUS_FUTURE]
        if not_exo:
            raise ValueError(
                f"Regressor: future window only for {list(EXOGENOUS_FUTURE)}, "
                f"got {not_exo}"
            )
        self.dt = float(dt)
        self.signals = list(t_past)
        self.no_current = set(no_current)
        self.n_past = {s: _n_samples(t_past[s], dt, f"t_past[{s}]") for s in self.signals}
        self.n_future = {
            s: _n_samples(t_future.get(s, 0), dt, f"t_future[{s}]") for s in self.signals
        }
        for s in self.no_current:
            if s in self.n_past and self.n_past[s] == 0:
                raise ValueError(
                    f"Regressor: '{s}' enters without its current sample: "
                    "t_past must be > 0"
                )
        # relative sample offsets of each block, oldest first
        self.offsets = {}
        for s in self.signals:
            past = range(-self.n_past[s], 0)
            current = [] if s in self.no_current else [0]
            future = range(1, self.n_future[s] + 1)
            self.offsets[s] = np.array([*past, *current, *future], dtype=int)
        self.max_past = max(self.n_past.values())
        self.max_future = max(self.n_future.values())

    # %% LAYOUT

    @property
    def n_features(self) -> int:
        return int(sum(len(o) for o in self.offsets.values()))

    @property
    def feature_names(self) -> list:
        """e.g. ['eta(k-2)', 'eta(k-1)', 'eta(k)', 'eta(k+1)', 'x(k)', ...]"""
        names = []
        for s in self.signals:
            for o in self.offsets[s]:
                names.append(f"{s}(k)" if o == 0 else f"{s}(k{o:+d})")
        return names

    def to_dict(self) -> dict:
        """Window spec in seconds (saved with the learned model)."""
        return {
            "t_past": {s: self.n_past[s] * self.dt for s in self.signals},
            "t_future": {
                s: self.n_future[s] * self.dt for s in self.signals if self.n_future[s]
            },
            "dt": self.dt,
            "no_current": sorted(self.no_current),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Regressor":
        return cls(d["t_past"], d["t_future"], d["dt"], d["no_current"])

    # %% OFFLINE (training)

    def matrix(self, series: dict) -> tuple:
        """
        Regressor matrix of one time series record.

        series : {signal: 1-D array}, all of the same length N, sampled at dt.
        Returns (Phi, k): Phi (n_rows, n_features), one row phi(k) per valid
        step k (whole window inside the record), and the step indices k.
        """
        missing = [s for s in self.signals if s not in series]
        if missing:
            raise ValueError(f"Regressor.matrix: missing signal(s) {missing}")
        n = len(series[self.signals[0]])
        k = np.arange(self.max_past, n - self.max_future)
        if len(k) == 0:
            raise ValueError(
                f"Regressor.matrix: record of {n} samples shorter than the window "
                f"({self.max_past} past + {self.max_future} future samples)"
            )
        blocks = []
        for s in self.signals:
            x = np.asarray(series[s], dtype=float)
            if len(x) != n:
                raise ValueError("Regressor.matrix: signals of different lengths")
            blocks.append(x[k[:, None] + self.offsets[s][None, :]])
        return np.hstack(blocks), k

    # %% ONLINE (simulation)

    def online(self, n_steps: int, exogenous: dict, initial: dict) -> "OnlineRegressor":
        return OnlineRegressor(self, n_steps, exogenous, initial)


class OnlineRegressor:
    """
    phi(k) during a simulation of n_steps + 1 samples (k = 0 ... n_steps).

    exogenous : {signal: array of n_steps + 1 samples} known record of the
                exogenous signals (eta) on the simulation grid; samples
                outside the record repeat its first / last value.
    initial   : {signal: value} value of every other signal before the start
                (k < 0): the history is unknown, it is held constant. The
                time margins (t_warmup >= t_past) remove this start.
    Each step: push(k, {signal: value}) the samples at k known at that step,
    then vector(k).
    """

    def __init__(self, reg: Regressor, n_steps: int, exogenous: dict, initial: dict):
        self.reg = reg
        self.P = reg.max_past
        size = self.P + n_steps + 1 + reg.max_future
        self.hist = {}
        for s in reg.signals:
            if s in exogenous:
                rec = np.asarray(exogenous[s], dtype=float)
                if len(rec) != n_steps + 1:
                    raise ValueError(
                        f"OnlineRegressor: exogenous '{s}' has {len(rec)} samples, "
                        f"expected {n_steps + 1}"
                    )
                h = np.empty(size)
                h[: self.P] = rec[0]
                h[self.P : self.P + len(rec)] = rec
                h[self.P + len(rec) :] = rec[-1]
            else:
                if s not in initial:
                    raise ValueError(f"OnlineRegressor: no initial value for '{s}'")
                h = np.full(size, float(initial[s]))
            self.hist[s] = h
        self.exogenous = set(exogenous)

    def push(self, k: int, values: dict):
        """Record the samples of step k (non-exogenous signals)."""
        for s, v in values.items():
            if s in self.exogenous:
                raise ValueError(f"OnlineRegressor: '{s}' is exogenous (known record)")
            self.hist[s][self.P + k] = v

    def vector(self, k: int) -> np.ndarray:
        i = self.P + k
        return np.concatenate([self.hist[s][i + self.reg.offsets[s]] for s in self.reg.signals])
