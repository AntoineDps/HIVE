# %% PACKAGES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import butter, filtfilt

from source.config import OUT_DIR

OUT = OUT_DIR / "signals"
OUT.mkdir(parents=True, exist_ok=True)


# %% FUNCTIONS


def schroeder_phases(N):
    k = np.arange(N)
    return -np.pi * k * (k - 1) / N


def multisine(t, freqs_hz, amplitudes, phase="schroeder", seed=None):
    freqs_hz = np.asarray(freqs_hz)
    amplitudes = np.asarray(amplitudes)
    N = len(freqs_hz)

    if phase == "schroeder":
        phases = schroeder_phases(N)
    elif phase == "random":
        rng = np.random.default_rng(seed)
        phases = rng.uniform(-np.pi, np.pi, N)
    elif phase == "zero":
        phases = np.zeros(N)
    else:
        raise ValueError(
            f"Unknown phase option '{phase}'. Choose 'schroeder', 'random', or 'zero'."
        )

    return sum(
        a * np.sin(2 * np.pi * f * t + p)
        for f, a, p in zip(freqs_hz, amplitudes, phases)
    )


def save_signals(path: Path, t, **signals):
    df = pd.DataFrame({"t [s]": t, **signals})
    df.to_csv(path, index=False)


def compute_fft(signal, dt):
    N = len(signal)
    X = np.fft.rfft(signal) * 2 / N  # one-sided, peak normalisation
    X[0] /= 2  # DC
    if N % 2 == 0:
        X[-1] /= 2  # Nyquist
    w = 2 * np.pi * np.fft.rfftfreq(N, dt)  # rad/s
    return w, X


# %% GENERAL INPUTS

dt = 0.05

w_min_waves = 0.5
w_max_waves = 2.4
n_waves = 100  # number of components
amp_waves = 0.2
phase_waves = "random"

# %% SIGNAL 1: wave elevation only (multi-sin)

# inputs
w_min_1 = w_min_waves
w_max_1 = w_max_waves
n_1 = n_waves
amp_1 = amp_waves
phase_1 = phase_waves
file_1 = OUT / "eta_multisine_signal_1.csv"

# compute
dw_1 = (w_max_1 - w_min_1) / (n_1 - 1)
k_min_1 = int(np.round(w_min_1 / dw_1))
w_1 = (k_min_1 + np.arange(n_1)) * dw_1
T_1 = 2 * np.pi / w_1
f_1 = w_1 / (2 * np.pi)
tper_1 = 2 * np.pi / dw_1
t_1 = np.arange(0, tper_1, dt)
amps_1 = np.full(n_1, amp_1)

# generate eta
wave_1 = multisine(t_1, f_1, amps_1, phase=phase_1, seed=42)

# frequency domain
w_fft_1, fft_1 = compute_fft(wave_1, dt)

# save
save_signals(file_1, t_1, **{"eta": wave_1})

# %% SIGNAL 2: wave elevation (multi-sin) + PTO force (random)

# inputs wave
w_min_2 = w_min_waves
w_max_2 = w_max_waves
n_2 = n_waves
amp_2 = amp_waves
phase_2 = phase_waves

# input pto
amp_pto_2 = 900000  # N    — uniform random between -AMP_PTO_2 and +AMP_PTO_2
seed_2 = 42
w_filt_max_2 = 50  # rad/s — low-pass filter cutoff for PTO signal

file_2 = OUT / "eta_multisine_fpto_random_signal_2.csv"

# compute wave
dw_2 = (w_max_2 - w_min_2) / (n_2 - 1)
k_min_2 = int(np.round(w_min_2 / dw_2))
w_2 = (k_min_2 + np.arange(n_2)) * dw_2
T_2 = 2 * np.pi / w_2
f_2 = w_2 / (2 * np.pi)
tper_2 = 2 * np.pi / dw_2
t_2 = np.arange(0, tper_2, dt)
amps_2 = np.full(n_2, amp_2)

# compute pto
b_filt, a_filt = butter(4, w_filt_max_2 / (np.pi / dt), btype="low")

# generate eta
# wave_2 = multisine(t_2, f_2, amps_2, phase=phase_2, seed=42)

# generate PTO
rng_pto_2 = np.random.default_rng(seed_2)
pto_2 = rng_pto_2.uniform(-amp_pto_2, amp_pto_2, size=len(t_2))
pto_filt_2 = filtfilt(b_filt, a_filt, pto_2)
pto_filt_2 = np.clip(pto_filt_2, -1e6, 1e6)

# frequency domain
w_fft_21, fft_21 = compute_fft(wave_1, dt)
w_fft_22, fft_22 = compute_fft(pto_2, dt)
w_fft_filt_22, fft_filt_22 = compute_fft(pto_filt_2, dt)

# save
save_signals(file_2, t_2, **{"eta": wave_1, "fpto": pto_filt_2})

# %% SIGNAL 3: wave elevation (multi-sin) + PTO force (multisin)

# inputs wave
w_min_eta_3 = w_min_waves
w_max_eta_3 = w_max_waves
n_eta_3 = n_waves
amp_eta_3 = amp_waves
phase_eta_3 = phase_waves

# input pto
w_min_pto_3 = 0.1
w_max_pto_3 = 55
n_pto_3 = 3000  # number of components
amp_pto_3 = 10000
phase_pto_3 = "random"
seed_3 = 43  # fixed: the same file at every run (wave phases use 42)

file_3 = OUT / "eta_multisine_fpto_multisin_signal_3.csv"

# compute wave
dw_eta_3 = (w_max_eta_3 - w_min_eta_3) / (n_eta_3 - 1)
k_min_eta_3 = int(np.round(w_min_eta_3 / dw_eta_3))
w_eta_3 = (k_min_eta_3 + np.arange(n_eta_3)) * dw_eta_3
f_eta_3 = w_eta_3 / (2 * np.pi)
tper_eta_3 = 2 * np.pi / dw_eta_3
t_3 = np.arange(0, tper_eta_3, dt)
amps_eta_3 = np.full(n_eta_3, amp_eta_3)

# compute pto
dw_pto_3 = (w_max_pto_3 - w_min_pto_3) / (n_pto_3 - 1)
k_min_pto_3 = int(np.round(w_min_pto_3 / dw_pto_3))
w_pto_3 = (k_min_pto_3 + np.arange(n_pto_3)) * dw_pto_3
f_pto_3 = w_pto_3 / (2 * np.pi)
tper_pto_3 = 2 * np.pi / dw_pto_3
t_pto_3 = np.arange(0, tper_pto_3, dt)
amps_pto_3 = np.full(n_pto_3, amp_pto_3)

# generate
# wave_3 = multisine(t_3, f_eta_3, amps_eta_3, phase=phase_eta_3, seed=42)
pto_3 = multisine(t_3, f_pto_3, amps_pto_3, phase=phase_pto_3, seed=seed_3)
pto_3 = np.clip(pto_3, -1e6, 1e6)

# frequency domain
w_fft_31, fft_31 = compute_fft(wave_1, dt)
w_fft_32, fft_32 = compute_fft(pto_3, dt)

# save
save_signals(file_3, t_3, **{"eta": wave_1, "fpto": pto_3})

# %% PLOT

fig, axes = plt.subplots(6, 1, figsize=(14, 6))

# eta
axes[0].set_title(
    f"Signal 1: multisin wave elevation — period = {tper_eta_3:.1f} s - frequencies: {min(w_eta_3):.2f} to {max(w_eta_3):.2f} rad/s"
)

axes[0].plot(t_3, wave_1, lw=0.7)
axes[0].set(ylabel="eta [m]", xlabel="t [s]")
axes[0].grid(True)

axes[1].plot(w_fft_31, np.abs(fft_31), lw=0.7)
axes[1].set(ylabel="eta [m]", xlabel="ω [rad/s]")
axes[1].grid(True)

# pto 2
axes[2].set_title(
    f"Signal 2: random PTO — uniform ±{amp_pto_2:.0f} N (seed {seed_2}), low-pass {w_filt_max_2} rad/s (saved: filtered)"
)
axes[2].plot(t_2, pto_2, lw=0.5, color="0.7", label="raw")
axes[2].plot(t_2, pto_filt_2, lw=0.7, color="green", label="filtered")
axes[2].set(ylabel="f_pto [N]", xlabel="t [s]")
axes[2].legend(fontsize=7, loc="upper right")
axes[2].grid(True)

axes[3].plot(w_fft_22, np.abs(fft_22), lw=0.5, color="0.7", label="raw")
axes[3].plot(w_fft_filt_22, np.abs(fft_filt_22), lw=0.7, color="green", label="filtered")
axes[3].axvline(w_filt_max_2, color="k", ls="--", lw=0.7)
axes[3].set(ylabel="f_pto [N]", xlabel="ω [rad/s]")
axes[3].legend(fontsize=7, loc="upper right")
axes[3].grid(True)

# pto 3
axes[4].set_title(
    f"Signal 3: multisin PTO — period = {tper_pto_3:.1f} s - frequencies: {min(w_pto_3):.2f} to {max(w_pto_3):.2f} rad/s"
)
axes[4].plot(t_3, pto_3, lw=0.7, color="red")
axes[4].set(ylabel="f_pto [N]", xlabel="t [s]")
axes[4].grid(True)

axes[5].plot(w_fft_32, np.abs(fft_32), lw=0.7, color="red")
axes[5].set(ylabel="f_pto [N]", xlabel="ω [rad/s]")
axes[5].grid(True)

plt.tight_layout()

# %% PLOT

plt.show()
