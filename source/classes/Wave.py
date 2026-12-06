import json
import logging
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from source.function.sea_state_utils import (
    param2S,
    eta2S,
    S2eta,
    waveJ,
    wavenumber,
    wave_length,
)
from source.function.error_utils import metricError
# from source.function.waveJ import waveJ
# from source.function.eta2S import eta2S
# from source.function.S2eta import S2eta
# from source.function.S2param import S2param

"""
# -------------------------------------------------------------------------
# Name:            Wave.py
# Description:     Class for wave generation and analysis, including methods 
#                   to compute wave spectra, wave elevation, and energy flux 
#                   for both regular and irregular waves.
#                   Single source of the wave component decomposition used
#                   by the nonlinear Froude-Krylov force, for every type:
#                     irr    -- components of the generated spectrum
#                     reg    -- one component
#                     import -- FFT of a recorded eta (e.g. a CFD case)
#                   Convention (absolute time t, k from w^2 = g k tanh(k h)):
#                     eta(t) = sum_i A_i * cos(w_i * t + phi_i)
#                   All components inside the energetic band are kept: the
#                   contiguous band [w_lo, w_hi] holding energy_fraction of
#                   the energy (equal energy trimmed from both tails). The
#                   frequency step is the one of the source (FFT: 2*pi/T_record,
#                   irr: dw). eta_rec is the recomposed elevation; its relative
#                   RMS error is ~ sqrt(1 - energy_fraction) for recorded waves.
#                   Generated irr waves are built from the band only (spectrum
#                   bounded by the same energy criterion), so eta_rec = eta.
#                   How many components the nonlinear FK force uses is a
#                   model parameter (force_terms.n_wave_components), not set here.
#
# Author:          Antoine
# Collaborator:    Bona
# Date created:    06/2026
# Project:         surrogate_hydro
# -------------------------------------------------------------------------
"""


log = logging.getLogger(__name__)

G = 9.81
COMP_COLUMNS = ["A", "w", "k", "phi"]


class Wave:
    # default energy fraction kept by the decomposition -- the only place
    # this default is defined; override with energy_fraction (config key
    # "wave_energy_fraction"). 0.999 -> eta_rec error ~3 %, and it stops
    # before the noise floor of recorded signals.
    DEFAULT_ENERGY_FRACTION = 0.999

    # default frequency grid of generated (irr) waves [rad/s]: w = dw..w_end.
    # The generated wave repeats itself every 2*pi/dw seconds (628 s for 0.01).
    DEFAULT_DW = 0.01
    DEFAULT_W_END = 8.0

    def __init__(
        self,
        type,
        T=None,
        H=None,
        gamma=None,
        w_end=DEFAULT_W_END,
        dw=DEFAULT_DW,
        t_end=100,
        dt=0.01,
        eta=None,
        t=None,
        energy_fraction=DEFAULT_ENERGY_FRACTION,
        water_depth="deep",
        seed=None,
    ):
        """
        Constructor for Wave class. seed: random phases of an irregular wave
        (int: the same wave at every run, None: new phases each time).
        """
        self.seed = seed
        self.T = T
        self.H = H
        self.type = type  # 'irr' for irregular, 'regular' for regular waves
        self.gamma = gamma  # peak enhancement factor for JONSWAP spectrum
        self.t_end = t_end
        self.w_end = w_end
        self.dt = dt
        self.dw = dw
        self.w = np.arange(dw, w_end, dw)
        self.energy_fraction = energy_fraction
        # water depth [m] or "deep": wavenumbers of the components (dispersion
        # relation) and energy flux
        self.water_depth = water_depth
        T_input = T  # regular-wave component uses the requested period

        if self.type == "irr":
            # time
            self.t = np.arange(0, t_end, dt)
            if t_end > 2 * np.pi / dw:
                log.warning(
                    "Irregular wave: duration %.0f s exceeds the repeat period "
                    "2*pi/dw = %.0f s (dw=%s) -- the wave repeats itself. "
                    "Use a smaller dw for longer runs.",
                    t_end,
                    2 * np.pi / dw,
                    dw,
                )

            # spectrum on the full grid dw..w_end, then bounded to the energy
            # band (energy_fraction): the wave is generated only from the band,
            # so its w vector is the same as the components' (_wave_recon)
            self.S = param2S(
                self.T, self.H, self.w, freq="w", gamma=self.gamma, type="JONSWAP"
            )
            band = self.select_band(
                pd.DataFrame({"A": np.sqrt(2 * self.S * dw), "w": self.w}),
                energy_fraction,
            )
            in_band = (self.w >= band["w"].min() - dw / 2) & (
                self.w <= band["w"].max() + dw / 2
            )
            self.w, self.S = self.w[in_band], self.S[in_band]

            # wave elevation
            # freq="w": self.w is angular frequency (S2eta defaults to "f")
            self.t, self.eta, self.phi, self.A = S2eta(
                self.w, self.S, self.t, freq="w", seed=self.seed
            )

            # energy flux
            self.J = waveJ(self.T, self.H, self.type, water_depth=water_depth)

            # components: same frequencies as the spectrum, convention checked
            comp = self._components_from_spectral(self.A, self.w, self.phi)

        elif self.type == "reg":
            # time
            self.t = np.arange(0, t_end, dt)

            # wave elevation
            self.eta = self.H / 2 * np.sin(1 / self.T * 2 * np.pi * self.t)

            # spectrum (for plot_spectrum only)
            self.w, self.S, _, _ = eta2S(self.t, self.eta, freq="w")

            # T and H stay the requested values: a regular wave is exactly
            # defined by them (a spectral estimate would give Hs = sqrt(2)*H)

            # energy flux
            self.J = waveJ(self.T, self.H, self.type, water_depth=water_depth)

            # component: H/2 * sin(w t) = H/2 * cos(w t - pi/2)
            w_reg = 2 * np.pi / T_input
            comp = pd.DataFrame(
                {
                    "A": [H / 2],
                    "w": [w_reg],
                    "k": [float(wavenumber(w_reg, water_depth))],
                    "phi": [-np.pi / 2],
                }
            )

        elif self.type == "import":
            # recorded elevation (e.g. CFD wave gauge). Only the decomposition
            # is computed here -- spectrum and energy flux of recorded waves
            # come from DataHandle.wave_params.
            self.t = np.asarray(t, dtype=float)
            self.dt = self.t[1] - self.t[0]
            self.eta = np.asarray(eta, dtype=float)
            comp = self.decompose(self.t, self.eta, water_depth)

        else:
            raise ValueError("Wave type not recognized. Use 'irr', 'reg' or 'import'.")

        # keep all components of the energetic band, recompose
        # (irr: already generated on the band only -- keep every component)
        if self.type == "irr":
            self.comp = comp.sort_values("w").reset_index(drop=True)
        else:
            self.comp = self.select_band(comp, self.energy_fraction)
        self.eta_rec = self.reconstruct(self.t)

    # %% DECOMPOSITION

    @staticmethod
    def decompose(t, eta, water_depth="deep") -> pd.DataFrame:
        """
        FFT decomposition of a uniformly sampled elevation into components
        (A, w, k, phi) in the absolute-time convention
            eta(t) = sum A cos(w t + phi).
        The FFT phase refers to the first sample t0; it is shifted by -w*t0
        so the components are valid at absolute time. Mean (w = 0) excluded.
        """
        t = np.asarray(t, dtype=float)
        eta = np.asarray(eta, dtype=float)
        n = len(eta)
        dt = float(np.median(np.diff(t)))
        if not np.allclose(np.diff(t), dt, rtol=1e-3, atol=1e-9):
            raise ValueError("Wave.decompose needs a uniformly sampled time vector.")

        X = np.fft.rfft(eta) / n
        w = 2 * np.pi * np.fft.rfftfreq(n, d=dt)
        A = 2.0 * np.abs(X)
        if n % 2 == 0:
            A[-1] /= 2.0  # Nyquist bin is not doubled
        phi = np.angle(X) - w * t[0]  # reference: absolute time
        phi = np.angle(np.exp(1j * phi))  # wrap to (-pi, pi]

        keep = w > 0  # every FFT bin; the energy band selects the kept ones
        return pd.DataFrame(
            {
                "A": A[keep],
                "w": w[keep],
                "k": wavenumber(w[keep], water_depth),
                "phi": phi[keep],
            }
        )

    def _components_from_spectral(self, A, w, phi) -> pd.DataFrame:
        """
        Components of a generated (irr) wave from the S2eta amplitudes and
        phases. S2eta builds eta = sum A cos(w t - phi), so phi -> -phi gives
        the Wave convention cos(w t + phi). Checked against self.eta.
        """
        A = np.asarray(A, dtype=float).ravel()
        w = np.asarray(w, dtype=float).ravel()
        phi_c = -np.asarray(phi, dtype=float).ravel()

        eta = np.asarray(self.eta, dtype=float)
        rec = self._sum_components(self.t, A, w, phi_c)
        err = np.sqrt(np.mean((rec - eta) ** 2)) / (np.sqrt(np.mean(eta**2)) or 1.0)
        if err > 1e-6:
            raise ValueError(
                f"S2eta components do not reproduce eta (relative error {err:.2e}) "
                "-- the S2eta convention eta = sum A cos(w t - phi) may have changed."
            )
        comp = pd.DataFrame(
            {
                "A": A,
                "w": w,
                "k": wavenumber(w, self.water_depth),
                "phi": np.angle(np.exp(1j * phi_c)),
            }
        )
        return comp

    @staticmethod
    def select_band(comp: pd.DataFrame, energy_fraction=None) -> pd.DataFrame:
        """
        Keep every component of the contiguous band [w_lo, w_hi] holding
        energy_fraction of the total energy (energy ~ A^2), trimming
        (1 - energy_fraction)/2 from each tail. None or 1 = keep all.
        Returned sorted by frequency.
        """
        comp = comp.sort_values("w").reset_index(drop=True)
        if energy_fraction is None or energy_fraction >= 1 or len(comp) <= 1:
            return comp
        E = np.cumsum(comp["A"].to_numpy() ** 2)
        E = E / E[-1]
        tail = (1.0 - float(energy_fraction)) / 2.0
        i_lo = int(np.searchsorted(E, tail, side="left"))
        i_hi = int(np.searchsorted(E, 1.0 - tail, side="left"))
        return comp.iloc[i_lo : i_hi + 1].reset_index(drop=True)

    @staticmethod
    def _sum_components(t, A, w, phi):
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t)
        for a, wi, p in zip(A, w, phi):  # loop over components: memory-safe
            out += a * np.cos(wi * t + p)
        return out

    def reconstruct(self, t) -> np.ndarray:
        """Recomposed elevation at times t from the kept components."""
        c = self.comp
        return self._sum_components(t, c["A"], c["w"], c["phi"])

    def component_tuples(self) -> list:
        """Components as a list of (A, w, k, phi) -- input of FKNonlinear."""
        return Wave.comp_to_tuples(self.comp)

    @staticmethod
    def largest(components: list, n_max=None) -> list:
        """n_max largest-amplitude (A, w, k, phi) tuples (None = all)."""
        if n_max is None:
            return list(components)
        return sorted(components, key=lambda c: -c[0])[: int(n_max)]

    @staticmethod
    def comp_to_tuples(comp: pd.DataFrame) -> list:
        return [tuple(float(v) for v in row) for row in comp[COMP_COLUMNS].to_numpy()]

    def reconstruction_nrmse(self) -> float:
        """Fit of the recomposed wave: NRMSE of eta_rec vs eta, normalised by
        the true values (error_utils.metricError "nrmse_true", as in Metric)."""
        return float(
            metricError(self.eta_rec, np.asarray(self.eta, dtype=float), "nrmse_true")
        )

    # %% SAVE

    def save(self, path, name):
        """
        Save everything needed to reproduce / inspect the wave:
          <name>_wave_ts.csv    : t, eta, eta_rec
          <name>_wave_recon.csv : A, w, k, phi  (kept components)
          <name>_wave_param.json: type, T, H, gamma, t_end, dt, energy band, ...
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "t": self.t,
                "eta": np.asarray(self.eta, dtype=float),
                "eta_rec": self.eta_rec,
            }
        ).to_csv(path / f"{name}_wave_ts.csv", index=False)
        self.comp.to_csv(path / f"{name}_wave_recon.csv", index=False)

        def _num(v):
            try:
                return None if v is None else float(np.squeeze(v))
            except (TypeError, ValueError):
                return None

        params = {
            "type": self.type,
            "T": _num(self.T),
            "H": _num(self.H),
            "gamma": _num(self.gamma),
            "seed": self.seed,
            "t_end": _num(self.t_end),
            "dt": _num(self.dt),
            "energy_fraction": self.energy_fraction,
            "dw": _num(self.dw) if self.type == "irr" else None,
            "w_end": _num(self.w_end) if self.type == "irr" else None,
            "w_band": [float(self.comp["w"].min()), float(self.comp["w"].max())],
            "n_components": int(len(self.comp)),
            "eta_rec_nrmse_true": self.reconstruction_nrmse(),
            "phase_convention": "eta(t) = sum A cos(w t + phi), absolute time",
            "dispersion": "w^2 = g k tanh(k h)",
            "water_depth": self.water_depth,
            "J": _num(getattr(self, "J", None)),
        }
        if self.type in ("irr", "reg"):
            L, kind = wave_length(float(self.T), self.water_depth)
            params["depth_type"] = kind
            params["wave_length"] = L
        with open(path / f"{name}_wave_param.json", "w") as f:
            json.dump(params, f, indent=2)

    def plot_eta(self):
        """Plot wave elevation η(t)."""
        plt.figure(figsize=(8, 4))
        plt.plot(self.t, self.eta)
        plt.xlabel("Time [s]")
        plt.ylabel("Wave elevation η [m]")
        plt.title("Wave Elevation")
        plt.grid(True)
        plt.tight_layout()
        plt.show()

    def plot_spectrum(self):
        """Plot wave spectrum S(ω) for irregular waves."""
        if not hasattr(self, "S"):
            raise ValueError("Spectrum not available for regular waves.")
        plt.figure(figsize=(8, 4))
        plt.plot(self.w, self.S)
        plt.xlabel("Angular frequency ω [rad/s]")
        plt.ylabel("Spectral density S(ω) [m²s]")
        plt.title("Wave Spectrum")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
