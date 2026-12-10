import numpy as np

"""
# -------------------------------------------------------------------------
# Name:            Normalizer.py
# Description:     Per-signal normalisation of the surrogate learners (Narx,
#                   NN): one (shift, scale) per signal, shared by all its lags,
#                   fitted on the training data only; the output uses the
#                   normaliser of its signal (target, or x for black), also
#                   fitted on y. Learners normalise phi and y before fitting
#                   and map predictions back to physical units.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

NORMALIZATIONS = ("none", "zscore", "minmax", "maxabs")


def signal_of(name: str) -> str:
    """Signal of a regressor entry name '<signal>(k<offset>)'."""
    return name.split("(")[0]


def stats(v, normalization: str) -> tuple:
    """(shift, scale) of one signal's training values."""
    v = np.asarray(v, dtype=float)
    if normalization == "zscore":
        shift, scale = v.mean(), v.std()
    elif normalization == "minmax":
        shift, scale = v.min(), v.max() - v.min()
    elif normalization == "maxabs":
        shift, scale = 0.0, np.abs(v).max()
    else:
        shift, scale = 0.0, 1.0
    return float(shift), (float(scale) if scale > 0 else 1.0)  # constant: left as is


def fit_signal_normalizers(normalization: str, feature_names: list, output: str, Phi, y) -> dict:
    """
    One normaliser per signal from the training rows: all the values of its
    lags (and y for the output signal). Returns {"normalizers": {signal:
    [shift, scale]}, "shift", "scale" (per phi entry), "y_shift", "y_scale"}.
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {normalization!r}")
    Phi = np.asarray(Phi, dtype=float)
    sig = [signal_of(n) for n in feature_names]
    normalizers = {}
    for s in dict.fromkeys(sig + [output]):
        parts = [Phi[:, [j for j, q in enumerate(sig) if q == s]].ravel()]
        if s == output:
            parts.append(np.asarray(y, dtype=float))
        normalizers[s] = list(stats(np.concatenate(parts), normalization))
    return {
        "normalizers": normalizers,
        "shift": np.array([normalizers[s][0] for s in sig]),
        "scale": np.array([normalizers[s][1] for s in sig]),
        "y_shift": normalizers[output][0],
        "y_scale": normalizers[output][1],
    }
