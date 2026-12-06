from functools import lru_cache

import numpy as np
from scipy import signal
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


def eta2all(t, eta, freq="f", wave_type="irr", S_type="JONSWAP", gamma=3.3):
    x, S_fft, S_fft_filt, S_welch = eta2S(t, eta, freq=freq)
    Te, Hs = S2param(x, S_fft_filt, freq=freq)
    J = waveJ(Te, Hs, wave_type)
    eps = steepness(Te, Hs)
    S_th = param2S(Te, Hs, x, freq=freq, gamma=gamma, type=S_type)

    if freq == "w":
        x_type = "w"
    elif freq == "f":
        x_type = "f"

    wave_params = pd.DataFrame(
        {
            x_type: x,
            "S_fft": S_fft,
            "S_fft_filt": S_fft_filt,
            "S_welch": S_welch,
            "S_th": S_th,
            "Te": Te,
            "Hs": Hs,
            "J": J,
            "eps": eps,
            "S_type": S_type,
            "gamma": gamma,
        }
    )

    return wave_params


def eta2S(t, eta, freq="f"):

    # TODO : test // f or w // welch implement // welch, fft, fft_filt compare

    # sampling parameters
    dt = t[1] - t[0]
    fs = 1.0 / dt
    N = len(eta)
    df = fs / N

    # FFT
    z = np.abs(np.fft.fft(eta))
    Nz = len(z)

    z = z[1 : N // 2 + 1]  # remove negatives and DC component

    Nz = len(z)
    A = z * 2 / N  # multipply by 2 and account for N
    if N % 2 == 0:
        A[-1] /= 2  # Nyquist bin: no negative-frequency twin, not doubled

    S_f_fft = 0.5 * A**2 / df  # spectral frequencies
    f_fft = df * np.arange(
        1, Nz + 1
    )  # frequency vector (Nz values, no float-step arange)

    # FFT filtered
    window_size = 5  # moving average filter
    S_f_fft_filt = signal.convolve(
        S_f_fft, np.ones(window_size) / window_size, mode="same"
    )

    # WELCH
    # 4096-sample segments, 25 % overlap; a shorter record is one segment
    # (fixed noverlap = 1024 crashed on records of <= 1024 samples)
    nperseg = min(4096, N)
    noverlap = nperseg // 4

    f_welch, S_f_welch = signal.welch(
        np.asarray(eta),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )

    mask = f_welch > 0

    f_welch = f_welch[mask]
    S_f_welch = S_f_welch[mask]

    interp = interp1d(  # Interpolate Welch onto FFT frequency grid
        f_welch, S_f_welch, kind="linear", bounds_error=False, fill_value=0
    )

    S_welch_interp = interp(f_fft)

    # freq variable #!
    if freq == "w":
        w_fft = 2.0 * np.pi * f_fft
        S_w_fft = S_f_fft / (2.0 * np.pi)
        S_w_fft_filt = S_f_fft_filt / (2.0 * np.pi)
        S_welch_interp = S_welch_interp / (2.0 * np.pi)
        return w_fft, S_w_fft, S_w_fft_filt, S_welch_interp
    else:
        return f_fft, S_f_fft, S_f_fft_filt, S_welch_interp


def S2param(x, S, freq="f"):

    df = x[1] - x[0]
    m0 = np.sum(S * df)
    m_minus1 = np.sum((x**-1) * S * df)

    # not rounded (a 0.01 m rounding is up to 10 % on Hs at lab scale); file
    # names format Hs and Te with one decimal on their own
    Hs = 4 * np.sqrt(m0)

    if freq == "f":
        Te = m_minus1 / m0

    elif freq == "w":
        Te = 2 * np.pi * m_minus1 / m0

    return Te, Hs


@lru_cache(maxsize=None)
def te_over_tp(gamma: float) -> float:
    """
    Te/Tp of the JONSWAP spectrum of param2S for the peak enhancement gamma
    (0.857 for gamma = 1, 0.903 for gamma = 3.3, 0.931 for gamma = 7).
    Te = m_-1/m0 computed on a dimensionless grid (wp = 1); the ratio does not
    depend on Tp or Hs.
    """
    w = np.linspace(0.05, 40.0, 400000)
    alpha = 1 - 0.287 * np.log(gamma)
    theta = np.where(w <= 1.0, 0.07, 0.09)
    S = alpha * w**-5 * np.exp(-5 / 4 * w**-4) * gamma ** np.exp(
        -((w - 1.0) ** 2) / (2 * theta**2)
    )
    return float(np.trapezoid(S / w, w) / np.trapezoid(S, w))


def param2S(T, H, x, freq="f", gamma=3.3, type="JONSWAP"):
    """
    Convert wave parameters to power spectral density S(w) or S(f).
    T is the energy period Te: the peak period is Tp = Te / te_over_tp(gamma).
    """

    if type == "JONSWAP":
        if freq == "w":
            w = x
            wp = 2 * np.pi / (T / te_over_tp(gamma))
            alpha = 1 - 0.287 * np.log(gamma)
            theta = np.zeros_like(w)
            theta[w <= wp] = 0.07
            theta[w > wp] = 0.09

            S = (
                alpha
                * 5
                / 16
                * wp**4
                / w**5
                * H**2
                * np.exp(-5 / 4 * (wp / w) ** 4)
                * gamma ** np.exp(-((w - wp) ** 2) / (2 * theta**2 * wp**2))
            )

        elif freq == "f":
            f = x
            fp = 1 / (T / te_over_tp(gamma))
            alpha = 1 - 0.287 * np.log(gamma)
            theta = np.zeros_like(f)
            theta[f <= fp] = 0.07
            theta[f > fp] = 0.09

            S = (
                alpha
                * 5
                / 16
                * fp**4
                / f**5
                * H**2
                * np.exp(-5 / 4 * (fp / f) ** 4)
                * gamma ** np.exp(-((f - fp) ** 2) / (2 * theta**2 * fp**2))
            )

    return S


def S2eta(x, S, t, freq="f", seed=None):
    """Random-phase realisation of the spectrum S. seed: int for a
    reproducible wave (same phases at every run), None for new phases."""

    L = len(S)
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-np.pi, np.pi, L)  # random phases in [-π, π]
    eta = np.zeros_like(t)
    A = []

    if freq == "w":
        w = x
        dw = w[1] - w[0]

        for i in range(L):  # Sum all harmonic components
            a_i = np.sqrt(2 * S[i] * dw)
            w_i = w[i]
            eta += a_i * np.cos(w_i * t - phi[i])
            A.append(a_i)

    elif freq == "f":
        f = x
        df = f[1] - f[0]

        for i in range(L):  # Sum all harmonic components
            a_i = np.sqrt(2 * S[i] * df)
            f_i = f[i]
            eta += a_i * np.cos(2 * np.pi * f_i * t - phi[i])
            A.append(a_i)

    return t, eta, phi, A


def wavenumber(w, water_depth="deep", g=9.81, tol=1e-10, max_iter=100):
    """
    Wavenumber k [rad/m] of angular frequency w (scalar or array) from the
    linear dispersion relation w^2 = g k tanh(k h), valid in any depth (deep,
    intermediate, shallow). water_depth: h [m], or "deep" (k = w^2 / g).
    Newton iteration from the deep-water k, stopped when the relative change
    of every k is below tol (error if not converged in max_iter iterations).
    """
    w = np.asarray(w, dtype=float)
    k = w**2 / g
    if water_depth == "deep":
        return k
    if isinstance(water_depth, str):
        raise ValueError(
            f'water_depth must be a depth in m or "deep", got {water_depth!r}'
        )
    h = float(water_depth)
    if h <= 0:
        raise ValueError(f"water depth must be > 0, got {water_depth!r}")
    k = np.where(k > 0, np.maximum(k, w / np.sqrt(g * h)), k)  # start >= shallow k
    for _ in range(max_iter):
        th = np.tanh(k * h)
        df = g * th + g * k * h * (1 - th**2)
        dk = np.where(df > 0, (g * k * th - w**2) / np.where(df > 0, df, 1.0), 0.0)
        k = k - dk
        if np.all(np.abs(dk) <= tol * np.maximum(k, 1e-30)):
            return k
    raise RuntimeError(f"wavenumber: no convergence in {max_iter} iterations (h={h})")


def depth_type(T, water_depth, g=9.81):
    """
    Depth type of a wave of period T: "deep", "intermediate" or "shallow",
    from h / L0 (L0 = g T^2 / (2 pi), deep-water wave length):
        deep: h/L0 > 1/2,  shallow: h/L0 < 1/20,  intermediate: in between.
    water_depth: depth h [m], or "deep" (no depth needed).
    """
    if water_depth == "deep":
        return "deep"
    if isinstance(water_depth, str):
        raise ValueError(
            f'water_depth must be a depth in m or "deep", got {water_depth!r} '
            "(shallow and intermediate formulas need the depth)"
        )
    h = float(water_depth)
    if h <= 0:
        raise ValueError(f"water depth must be > 0, got {water_depth!r}")
    ratio = h / (g * T**2 / (2 * np.pi))
    if ratio > 0.5:
        return "deep"
    if ratio < 0.05:
        return "shallow"
    return "intermediate"


def wave_length(T, water_depth="deep", g=9.81, tol=1e-10, max_iter=100):
    """
    Wave length [m] of a wave of period T, with the formula of its depth type
    (see depth_type):
        deep         : L = g T^2 / (2 pi)
        shallow      : L = T sqrt(g h)
        intermediate : linear dispersion w^2 = g k tanh(k h), L = 2 pi / k,
                       Newton iteration from the deep-water k, stopped when
                       the relative change of k is below tol (error if not
                       converged in max_iter iterations)
    water_depth: depth h [m], or "deep". Returns (L, depth type).
    """
    kind = depth_type(T, water_depth, g)
    if kind == "deep":
        return g * T**2 / (2 * np.pi), kind
    h = float(water_depth)
    if kind == "shallow":
        return float(T * np.sqrt(g * h)), kind
    w = 2 * np.pi / T
    k = w**2 / g
    for _ in range(max_iter):
        th = np.tanh(k * h)
        dk = (g * k * th - w**2) / (g * th + g * k * h * (1 - th**2))
        k -= dk
        if abs(dk) < tol * k:
            return float(2 * np.pi / k), kind
    raise RuntimeError(
        f"wave_length: no convergence in {max_iter} iterations (T={T}, h={h})"
    )


def steepness(T, H):
    g = 9.81

    eps = H / (g * T**2)

    return eps


def CWR(P, J, r):
    CWR = P / (J * 2 * r)
    return CWR


def waveJ(T, H, type, rho=1025, water_depth="deep"):
    """
    Wave energy flux J = E * cg [W/m]:
        E  = rho g H^2 / 8 (regular, H) or rho g Hs^2 / 16 (irregular, Hs, T = Te)
        cg = n * w / k,  n = 1/2 (1 + 2 k h / sinh(2 k h)),  k from the
             dispersion relation (wavenumber); deep water: cg = g T / (4 pi)
    water_depth: h [m] or "deep" (gives the usual deep-water formulas).
    """
    g = 9.81  # Acceleration due to gravity [m/s²]

    if type == "reg":
        E = rho * g * H**2 / 8
    elif type == "irr":
        E = rho * g * H**2 / 16
    else:
        raise ValueError("Invalid wave type. Use 'reg' or 'irr'.")

    if water_depth == "deep":
        cg = g * T / (4 * np.pi)
    else:
        w = 2 * np.pi / T
        k = float(wavenumber(w, water_depth, g))
        kh = k * float(water_depth)
        n = 0.5 * (1 + 2 * kh / np.sinh(2 * kh)) if kh < 350 else 0.5
        cg = n * w / k

    return E * cg
