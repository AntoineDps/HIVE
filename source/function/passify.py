import logging

import numpy as np

log = logging.getLogger(__name__)

"""
# -------------------------------------------------------------------------
# Name:            passify.py
# Description:     Passivity check and enforcement of a radiation state space
#                  (A, B, C, D = 0), kernel H(iw) = C (iw I - A)^-1 B.
#                  Passive: Re H(iw) >= 0 for every w (the radiation force
#                  never feeds energy to the body). By the KYP (positive real)
#                  lemma with D = 0, a stable (A, B, C) is passive if and only
#                  if there is P > 0 with  A'P + PA <= 0  and  B'P = C.
#                  Enforcement (LMI, as Faedo et al. 2021): keep A and B, find P
#                  satisfying the lemma and set C_new = B'P (passive by
#                  construction), with the smallest change of the kernel over
#                  the fit frequencies. Needs cvxpy.
# -------------------------------------------------------------------------
"""


def _as_2d(A, B, C):
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float).reshape(A.shape[0], -1)  # n x 1
    C = np.asarray(C, dtype=float).reshape(-1, A.shape[0])  # 1 x n
    return A, B, C


def _kernel_basis(A, B, w):
    """G[k] = (i w_k I - A)^-1 B, so that H(i w_k) = C G[k]. Shape (n_w, n)."""
    I = np.eye(A.shape[0])
    return np.array([np.linalg.solve(1j * wk * I - A, B).ravel() for wk in w])


def passivity_check_grid(w_fit):
    """Dense frequency grid for the check: up to 100 x the fit range (the
    negative damping of a fit is often above the fitted band)."""
    w_top = 100.0 * float(np.max(w_fit))
    return np.concatenate(
        [np.linspace(1e-4, 5 * np.max(w_fit), 20000), np.logspace(np.log10(5 * np.max(w_fit)), np.log10(w_top), 2000)]
    )


def check_passivity(A, B, C, w):
    """Returns (is_passive, min Re H(iw), w at the minimum) on the grid w.
    B and C may be 1-D (as stored by HydroSphere)."""
    A, B, C = _as_2d(A, B, C)
    re = np.real(_kernel_basis(A, B, w) @ C.ravel())
    i = int(np.argmin(re))
    return bool(re[i] >= 0), float(re[i]), float(w[i])


def passivity_enforcement(A, B, C, w_fit, margin=1e-9):
    """
    Passive C_new for the stable (A, B, C, D = 0): C_new = B'P with
    P > 0, A'P + PA <= -margin I (KYP lemma), minimising the change of the
    kernel sum_k |(C_new - C) G_k|^2 over the fit frequencies w_fit.
    B and C may be 1-D; C_new has the shape of C.
    Returns (C_new, rel_change) with rel_change = ||C_new - C|| / ||C||.
    """
    import cvxpy as cp

    shape_C = np.shape(C)
    A, B, C = _as_2d(A, B, C)
    n = A.shape[0]

    # scale: P ~ |C| (B'P = C); solve for P / |C|
    s = float(np.linalg.norm(C))
    Cs = C / s
    G = _kernel_basis(A, B, w_fit)  # (n_w, n) complex
    Gri = np.vstack([G.real, G.imag])  # change of Re and Im of the kernel
    Gri = Gri / np.sqrt(len(w_fit))

    P = cp.Variable((n, n), symmetric=True)
    dC = B.T @ P - Cs  # (1, n)
    cost = cp.sum_squares(Gri @ dC.T)
    constraints = [
        P >> margin * np.eye(n),
        A.T @ P + P @ A << -margin * np.eye(n),
    ]
    prob = cp.Problem(cp.Minimize(cost), constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"passivity enforcement failed: solver status {prob.status}")

    C_new = (B.T @ P.value) * s
    rel = float(np.linalg.norm(C_new - C) / s)
    log.info(
        "Passivity enforcement: ||dC||/||C|| = %.3g (solver %s)", rel, prob.status
    )
    return C_new.reshape(shape_C), rel
