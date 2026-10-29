import numpy as np


def fe_conv(eta, irf, t_eta, t_irf):
    """
    Wave force from a (non-causal) impulse response function, on the time
    grid of eta:
        f(t_n) = sum_k K(tau_k) * eta(t_n - tau_k) * dt,   tau_k = k * dt
    dt is the (uniform) time step of eta. The IRF is linearly interpolated at
    tau_k = k*dt (k integer, so tau = 0 is always a sample) within its span
    [t_irf[0], t_irf[-1]]. eta is taken as 0 outside its record (start/end
    transients, removed by the time margins). Returns an array of the same
    length as eta.
    """
    eta = np.asarray(eta, dtype=float)
    t_eta = np.asarray(t_eta, dtype=float)
    irf = np.asarray(irf, dtype=float)
    t_irf = np.asarray(t_irf, dtype=float)
    if len(eta) != len(t_eta):
        raise ValueError(f"eta ({len(eta)}) and t_eta ({len(t_eta)}) lengths differ")
    if len(irf) != len(t_irf):
        raise ValueError(f"irf ({len(irf)}) and t_irf ({len(t_irf)}) lengths differ")

    dt = float(np.median(np.diff(t_eta)))
    if not np.allclose(np.diff(t_eta), dt, rtol=1e-6, atol=1e-9):
        raise ValueError("fe_conv needs a uniformly sampled eta")

    # IRF on the eta step, lags aligned on tau = 0
    k = np.arange(
        int(np.ceil(t_irf[0] / dt - 1e-9)), int(np.floor(t_irf[-1] / dt + 1e-9)) + 1
    )
    K = np.interp(k * dt, t_irf, irf)

    # full convolution, then f[n] = full[n - k0]
    full = np.convolve(eta, K) * dt
    idx = np.arange(len(eta)) - k[0]
    inside = (idx >= 0) & (idx < len(full))
    f = np.zeros(len(eta))
    f[inside] = full[idx[inside]]
    return f
