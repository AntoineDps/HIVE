import json
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path

import numpy as np

"""
# -------------------------------------------------------------------------
# Name:            Narx.py
# Description:     NARX surrogate, maths only: Kolmogorov-Gabor polynomial
#                   (KGP) of the regressor vector phi(k), full expansion up to
#                   `degree` (constant included, no term selection), fitted by
#                   linear least squares (numpy lstsq: SVD, accurate when the
#                   lags are nearly collinear). degree 1 = ARX.
#                   The regressor phi(k) (lags, windows) is built by
#                   Regressor; the data by DDFeed; the search by Optimizer.
#
#                   y(k) = sum_j theta_j * prod_{i in term j} phi_i(k)
#                   Normalisation: one normaliser per signal (all its lags
#                   share it), fitted on the training data only; the output
#                   uses the normaliser of its signal (target, or x for
#                   black) and predictions are mapped back to physical units.
#                   A full polynomial with a constant is closed under these
#                   affine maps: the normalisation changes the conditioning
#                   of the least squares, not the fitted model (exact
#                   arithmetic).
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

NORMALIZATIONS = ("none", "zscore", "minmax", "maxabs")


class SizeError(ValueError):
    """Polynomial too large for the memory limit (trial fails cleanly)."""


class Narx:
    """
    Polynomial NARX model.

    Parameters
    ----------
    degree        : 1..3, polynomial degree (1 = ARX)
    normalization : NORMALIZATIONS, scaling of each signal
    feature_names : names of the phi entries (Regressor.feature_names,
                    "<signal>(k<offset>)")
    output        : signal of the output (its normaliser; also fitted on y)
    """

    name = "narx"
    # model-specific hyperparameters (input "hyperparameter.specific"): allowed values
    HYPERPARAMETERS = {"degree": (1, 2, 3)}
    # memory limit of the regression matrix P (bytes, float64)
    MAX_BYTES = 2 * 1024**3

    def __init__(self, degree: int, normalization: str, feature_names: list, output: str = "y"):
        if degree not in self.HYPERPARAMETERS["degree"]:
            raise ValueError(f"narx: degree must be one of {self.HYPERPARAMETERS['degree']}, got {degree!r}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"narx: normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
        self.degree = int(degree)
        self.normalization = normalization
        self.feature_names = list(feature_names)
        self.output = output
        n = len(self.feature_names)
        # every monomial of degree <= d: d indices among the n entries plus a
        # constant 1 (index n), with repetition -> C(n + d, d) terms
        self.terms = np.array(
            list(combinations_with_replacement(range(n + 1), self.degree)), dtype=int
        )
        self.theta = None
        self.shift = None  # per phi entry (from its signal's normaliser)
        self.scale = None
        self.y_shift, self.y_scale = 0.0, 1.0  # output normaliser
        self.normalizers = {}  # signal -> [shift, scale]
        self.info = {}

    # %% SIZE

    @staticmethod
    def n_terms(n_features: int, degree: int) -> int:
        return comb(n_features + degree, degree)

    @classmethod
    def check_size(cls, n_rows: int, n_features: int, degree: int):
        """Raise SizeError if the regression matrix exceeds MAX_BYTES."""
        n_t = cls.n_terms(n_features, degree)
        size = n_rows * n_t * 8
        if size > cls.MAX_BYTES:
            raise SizeError(
                f"narx: {n_t} polynomial terms x {n_rows} samples = {size / 1024**3:.1f} GiB "
                f"> limit {cls.MAX_BYTES / 1024**3:.1f} GiB (reduce windows or degree)"
            )
        return n_t

    @property
    def term_names(self) -> list:
        names = self.feature_names + ["1"]
        out = []
        for row in self.terms:
            f = [names[i] for i in row if i < len(self.feature_names)]
            out.append("*".join(f) if f else "1")
        return out

    # %% MATHS

    @staticmethod
    def signal_of(name: str) -> str:
        return name.split("(")[0]

    def _stats(self, v):
        """(shift, scale) of one signal's training values."""
        if self.normalization == "zscore":
            shift, scale = v.mean(), v.std()
        elif self.normalization == "minmax":
            shift, scale = v.min(), v.max() - v.min()
        elif self.normalization == "maxabs":
            shift, scale = 0.0, np.abs(v).max()
        else:
            shift, scale = 0.0, 1.0
        return float(shift), float(scale) if scale > 0 else 1.0  # constant: left as is

    def _normalize(self, Phi):
        return (np.asarray(Phi, dtype=float) - self.shift) / self.scale

    def _expand(self, Z):
        """Monomials of the normalised regressors: (n, n_terms)."""
        Z1 = np.hstack([Z, np.ones((Z.shape[0], 1))])
        P = Z1[:, self.terms[:, 0]].copy()
        for j in range(1, self.degree):
            P *= Z1[:, self.terms[:, j]]
        return P

    def fit(self, Phi, y):
        """Least squares on the training rows. Stores rank and condition number."""
        Phi = np.asarray(Phi, dtype=float)
        y = np.asarray(y, dtype=float)
        self.check_size(*Phi.shape, self.degree)
        # one normaliser per signal: all the training values of its lags
        # (and y for the output signal)
        sig = [self.signal_of(n) for n in self.feature_names]
        self.normalizers = {}
        for s in dict.fromkeys(sig + [self.output]):
            parts = [Phi[:, [j for j, q in enumerate(sig) if q == s]].ravel()]
            if s == self.output:
                parts.append(y)
            self.normalizers[s] = list(self._stats(np.concatenate(parts)))
        self.shift = np.array([self.normalizers[s][0] for s in sig])
        self.scale = np.array([self.normalizers[s][1] for s in sig])
        self.y_shift, self.y_scale = self.normalizers[self.output]
        P = self._expand(self._normalize(Phi))
        theta, _, rank, sv = np.linalg.lstsq(P, (y - self.y_shift) / self.y_scale, rcond=None)
        self.theta = theta
        self.info = {
            "n_terms": int(P.shape[1]),
            "n_samples": int(P.shape[0]),
            "rank": int(rank),
            "cond": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
        }
        return self

    def predict(self, Phi):
        """Outputs for rows of Phi (n, n_features) -> (n,)."""
        z = self._expand(self._normalize(np.atleast_2d(Phi))) @ self.theta
        return z * self.y_scale + self.y_shift

    def predict_one(self, phi) -> float:
        """Output for one regressor vector (simulation step)."""
        z = np.append((np.asarray(phi, dtype=float) - self.shift) / self.scale, 1.0)
        return float(np.prod(z[self.terms], axis=1) @ self.theta) * self.y_scale + self.y_shift

    # %% SAVE / LOAD

    def to_dict(self) -> dict:
        return {
            "model": self.name,
            "degree": self.degree,
            "normalization": self.normalization,
            "feature_names": self.feature_names,
            "output": self.output,
            "normalizers": self.normalizers,
            "y_shift": self.y_shift,
            "y_scale": self.y_scale,
            "shift": self.shift.tolist(),
            "scale": self.scale.tolist(),
            "theta": self.theta.tolist(),
            "term_names": self.term_names,
            "info": self.info,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Narx":
        obj = cls(d["degree"], d["normalization"], d["feature_names"], d.get("output", "y"))
        obj.normalizers = d.get("normalizers", {})
        obj.y_shift, obj.y_scale = d.get("y_shift", 0.0), d.get("y_scale", 1.0)
        obj.shift = np.array(d["shift"])
        obj.scale = np.array(d["scale"])
        obj.theta = np.array(d["theta"])
        obj.info = d.get("info", {})
        return obj

    def save(self, folder: Path):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "narx.json", "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, folder: Path) -> "Narx":
        with open(Path(folder) / "narx.json") as f:
            return cls.from_dict(json.load(f))
