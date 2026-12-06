import logging

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
from pathlib import Path
from scipy import signal
from scipy.linalg import expm

from source.function.get_ccPIgains import get_ccPIgains
from source.function.passify import (
    check_passivity,
    passivity_check_grid,
    passivity_enforcement,
)

log = logging.getLogger(__name__)

"""
# -------------------------------------------------------------------------
# Name:            HydroSphere.py
# Description:     Class for hydrodynamic body. Reads the WAMIT output
#                   directly (added mass, radiation damping, excitation total /
#                   Froude-Krylov / diffraction coefficients, F2T IRFs), fits
#                   the radiation state space, computes the FK and diffraction
#                   excitation IRFs, computes PI controller gains, generates the
#                   sphere panel mesh, and plots / saves all of it.
#
# Author:          Antoine
# Collaborator:    Bona
# Date created:    06/2026
# Project:         surrogate_hydro
#
# WAMIT files read from <wamit_dir>/<name_input><ext> (heave, mode 3):
#   .1     : w, I, J, A_bar, B_bar    (special rows, period convention:
#            -1 -> zero frequency (A_0), 0 -> infinite frequency (A_inf))
#   .3     : w, beta, I, mod, pha, Re, Im   total excitation (diffraction method)
#   .3fk   : same, Froude-Krylov part
#   .3sc   : same, scattering (= diffraction) part
#   _JR.3  : t, K   excitation IRF from F2T (total)
#   _KR.1  : t, K   radiation IRF from F2T
# The first column of the numeric files is the angular frequency w (WAMIT
# output in frequency). Header lines are skipped. Dimensional values
# (g, L = ulen: inputs, same as used in WAMIT):
#   A = A_bar*rho*L^3,  B = B_bar*rho*w*L^3,  X = X_bar*rho*g*L^2,
#   K_exc = K_bar*rho*g*L^2,  K_rad = K_bar*rho*L^3
# -------------------------------------------------------------------------
"""


def _read_wamit(path):
    """Rows of a WAMIT numeric output file as lists of floats (rows may have
    different lengths, e.g. the w = 0 / infinite rows of the .1 file)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"WAMIT file not found: {path}")
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append([float(v) for v in line.replace("D", "E").split()])
            except ValueError:
                continue  # header line
    return [r for r in rows if r]


class HydroSphere:
    """
    Class for hydrodynamic body (heave sphere)
    """

    def __init__(
        self,
        name_input,
        name_output,
        r,
        wamit_dir,
        water_depth,
        rho=1025.0,
        g=9.81,
        ulen=1.0,
        n_state=6,
        rad_tol=1e-4,
    ):
        """
        name_input : WAMIT file name: files <wamit_dir>/<name_input>.*
        name_output: object name: pkl saved as <name_output>/<name_output>.pkl,
                     plots as <name_output>_*.png
        r          : sphere radius [m]
        wamit_dir  : folder with the WAMIT output files
        water_depth: water depth of the WAMIT run [m], or "deep" (infinite
                     depth). Used by the models for the wave kinematics
                     (dispersion relation, pressure profile) so they match
                     the BEM.
        rho, g     : water density, gravity (dimensionalisation, mass,
                     stiffness)
        ulen       : WAMIT length scale ULEN (dimensionalisation)
        n_state    : maximum order tried for the radiation state space
        rad_tol    : radiation fit tolerance (NMSE): lowest stable order
                     reaching it is kept
        """
        self.name_input = name_input
        self.name = name_output
        self.r = r
        if water_depth != "deep" and (
            isinstance(water_depth, str) or float(water_depth) <= 0
        ):
            raise ValueError(
                f'water_depth must be a depth > 0 in m or "deep", got {water_depth!r}'
            )
        self.water_depth = water_depth
        self.rho = rho
        self.g = g
        self.ulen = ulen
        self.wamit_dir = Path(wamit_dir)
        self.panels = None  # populated by make_mesh()

        self.load_wamit()
        self.fit_radiation_ss(n_state, rad_tol)
        self.compute_excitation_irf()

        self.mass = 0.5 * 4 / 3 * np.pi * self.r**3 * self.rho
        self.stiffness = np.pi * self.r**2 * self.rho * self.g

        self.wn = np.sqrt(self.stiffness / (self.mass + self.ma_inf))
        self.fn = self.wn / (2 * np.pi)
        self.Tn = 1 / self.fn

        # compute PI controller gains
        self.Kp, self.Ki = get_ccPIgains(
            self.w, self.mass, self.ma, self.B, self.stiffness
        )

        self.print_checks()

    # %% WAMIT

    def _file(self, ext):
        return self.wamit_dir / f"{self.name_input}{ext}"

    def _read_excitation(self, ext):
        """Heave excitation coefficient (complex, dimensional) from .3/.3fk/.3sc,
        first wave heading only."""
        rows = [r for r in _read_wamit(self._file(ext)) if int(r[2]) == 3]
        if not rows:
            raise ValueError(f"No heave (mode 3) rows in {self._file(ext)}")
        beta0 = rows[0][1]
        rows = sorted((r for r in rows if r[1] == beta0), key=lambda r: r[0])
        w = np.array([r[0] for r in rows])
        X = np.array([r[5] + 1j * r[6] for r in rows])
        return w, X * self.rho * self.g * self.ulen**2

    def _read_irf(self, ext, scale):
        rows = np.array(_read_wamit(self._file(ext)))
        return rows[:, 0], rows[:, 1] * scale

    def load_wamit(self):
        """Read the WAMIT frequency-domain coefficients and the F2T IRFs."""
        L3 = self.ulen**3

        # added mass, radiation damping (.1)
        rows = [
            r
            for r in _read_wamit(self._file(".1"))
            if int(r[1]) == 3 and int(r[2]) == 3
        ]
        inf_rows = [r for r in rows if r[0] == 0]  # zero period
        zero_rows = [r for r in rows if r[0] == -1]  # infinite period
        if not inf_rows:
            raise ValueError(
                f"No infinite-frequency row (first column 0) in "
                f"{self._file('.1')}: A_inf is needed"
            )
        self.ma_inf = inf_rows[0][3] * self.rho * L3
        self.ma_0 = zero_rows[0][3] * self.rho * L3 if zero_rows else np.nan
        rows = sorted((r for r in rows if r[0] > 0), key=lambda r: r[0])
        self.w = np.array([r[0] for r in rows])
        self.ma = np.array([r[3] for r in rows]) * self.rho * L3
        self.B = np.array([r[4] for r in rows]) * self.rho * self.w * L3

        # excitation: total, Froude-Krylov, diffraction (scattering)
        for ext, attr in ((".3", "Fe"), (".3fk", "Ffk"), (".3sc", "Fdiff")):
            w, X = self._read_excitation(ext)
            if len(w) != len(self.w) or not np.allclose(w, self.w):
                raise ValueError(
                    f"Frequencies of {self._file(ext)} differ from the .1 file"
                )
            setattr(self, attr, X)
        self.Fe_mod = np.abs(self.Fe)
        self.Fe_ang = np.angle(self.Fe)

        # F2T IRFs: excitation total (_JR.3), radiation (_KR.1)
        self.t_irf, self.fe_irf = self._read_irf(
            "_JR.3", self.rho * self.g * self.ulen**2
        )
        self.t_rad_irf, self.rad_irf = self._read_irf("_KR.1", self.rho * L3)

    # %% RADIATION STATE SPACE

    @staticmethod
    def _fit_rational(w, H, order, n_iter=30):
        """Fit H(iw) ~ N(s)/D(s), deg N = order-1, D monic of degree order,
        by Sanathanan-Koerner iterations (weighted linear least squares).
        Frequency and magnitude are scaled for conditioning.
        Returns (num, den) in descending powers of s (scipy convention)."""
        ws = float(np.max(w))
        hs = float(np.max(np.abs(H)))
        s = 1j * w / ws
        h = H / hs
        n = order
        weight = np.ones(len(w))
        a = np.zeros(n)
        for _ in range(n_iter):
            # N(s) - h * sum_k a_k s^k = h * s^n   (weighted by 1/|D_prev|)
            M = np.hstack(
                [
                    np.vander(s, n, increasing=True),
                    -h[:, None] * np.vander(s, n, increasing=True),
                ]
            )
            rhs = h * s**n
            Mw = M * weight[:, None]
            rw = rhs * weight
            sol, *_ = np.linalg.lstsq(
                np.vstack([Mw.real, Mw.imag]),
                np.concatenate([rw.real, rw.imag]),
                rcond=None,
            )
            b, a = sol[:n], sol[n:]
            D = s**n + np.vander(s, n, increasing=True) @ a
            weight = 1.0 / np.abs(D)
        # back to physical s: coefficient of s^k divided by ws^k
        k_num = np.arange(n)
        k_den = np.arange(n + 1)
        num = hs * b / ws**k_num
        den = np.append(a, 1.0) / ws**k_den
        num, den = num[::-1], den[::-1]
        return num / den[0], den / den[0]

    def fit_radiation_ss(self, n_state, rad_tol=1e-4):
        """Radiation state space from the frequency-domain kernel
            H(iw) = B(w) + i*w*(A(w) - A_inf)
        Orders 1..n_state are fitted (error = normalised complex MSE). The
        lowest stable order with error <= rad_tol is kept; if none reaches
        rad_tol, the stable fit with the lowest error. (Taking the lowest
        error regardless of order tends to add spurious, almost undamped
        poles that only fit noise.) The kept fit is then made passive if it
        is not (Re H_fit >= 0 checked up to 100 x the WAMIT frequency range;
        C corrected by the KYP-lemma LMI of passify.py, poles unchanged).
        Stores self.rad_ss {Ar, Br, Cr, Dr} and self.rad_fit (order, error,
        kernel and fit, passivity) for plots."""
        H = self.B + 1j * self.w * (self.ma - self.ma_inf)
        fits = []
        for order in range(1, n_state + 1):
            num, den = self._fit_rational(self.w, H, order)
            if not np.all(np.real(np.roots(den)) < 0):
                continue
            _, H_fit = signal.freqs(num, den, worN=self.w)
            err = float(np.mean(np.abs(H_fit - H) ** 2) / np.mean(np.abs(H) ** 2))
            fits.append(
                {"order": order, "nmse": err, "num": num, "den": den, "H_fit": H_fit}
            )
        if not fits:
            raise RuntimeError("No stable radiation state space found")
        ok = [f for f in fits if f["nmse"] <= rad_tol]
        best = ok[0] if ok else min(fits, key=lambda f: f["nmse"])

        Ar, Br, Cr, Dr = signal.tf2ss(best["num"], best["den"])
        Br, Cr = Br.ravel(), Cr.ravel()

        # passivity: Re H_fit(iw) >= 0 at every w (else the radiation term can
        # feed energy to the body). Not guaranteed by the fit: enforced on C
        # (passify.py, KYP lemma), A and B (poles) unchanged.
        w_chk = passivity_check_grid(self.w)
        passive, re_min, w_min = check_passivity(Ar, Br, Cr, w_chk)
        passivity = {"passive_fit": passive, "min_damping_fit": re_min, "w_min": w_min}
        H_fit, nmse = best["H_fit"], best["nmse"]
        if not passive:
            Cr, rel = passivity_enforcement(Ar, Br, Cr, self.w)
            ok, re_min_new, _ = check_passivity(Ar, Br, Cr, w_chk)
            if not ok:
                raise RuntimeError(
                    f"Radiation fit still not passive after enforcement "
                    f"(min damping {re_min_new:.3g})"
                )
            I = np.eye(Ar.shape[0])
            H_fit = np.array([Cr @ np.linalg.solve(1j * wk * I - Ar, Br) for wk in self.w])
            nmse = float(np.mean(np.abs(H_fit - H) ** 2) / np.mean(np.abs(H) ** 2))
            passivity.update({"enforced": True, "dC_rel": rel})
            log.warning(
                f"Radiation fit (order {best['order']}) not passive: min damping "
                f"{re_min:.3g} N s/m at w = {w_min:.3g} rad/s -> enforced "
                f"(|dC|/|C| = {rel:.3g}, NMSE {best['nmse']:.3g} -> {nmse:.3g})"
            )
        else:
            passivity["enforced"] = False

        self.rad_ss = {
            "Ar": Ar,
            "Br": Br,
            "Cr": Cr,
            "Dr": float(Dr.ravel()[0]),
        }
        self.rad_fit = {
            "order": best["order"],
            "nmse": nmse,
            "H_ref": H,
            "H_fit": H_fit,
            "passivity": passivity,
        }

    def rad_ss_irf(self, t):
        """Impulse response C exp(A t) B of the fitted radiation state space."""
        A, B, C = self.rad_ss["Ar"], self.rad_ss["Br"], self.rad_ss["Cr"]
        return np.array([C @ expm(A * ti) @ B for ti in t])

    # %% EXCITATION IRF

    @staticmethod
    def excitation_irf(w, X, t):
        """IRF of an excitation coefficient (same definition as F2T):
            K(t) = 1/pi * int_0^w_max Re[X(w) exp(i w t)] dw
        X is extended to w = 0 with X(0) = Re X(w_min) (X(-w) = conj X(w), so
        Im X(0) = 0) and interpolated linearly on a fine uniform grid."""
        t = np.asarray(t)
        dw = min(float(np.min(np.diff(w))) / 4, np.pi / (20 * float(np.max(np.abs(t)))))
        w_f = np.arange(0.0, w[-1] + dw / 2, dw)
        w_ext = np.concatenate([[0.0], w])
        X_f = np.interp(
            w_f, w_ext, np.concatenate([[X[0].real], X.real])
        ) + 1j * np.interp(w_f, w_ext, np.concatenate([[0.0], X.imag]))
        K = np.empty(len(t))
        for i0 in range(0, len(t), 200):  # chunks: limit memory
            tc = t[i0 : i0 + 200]
            K[i0 : i0 + 200] = (
                np.trapezoid(
                    np.real(X_f[None, :] * np.exp(1j * w_f[None, :] * tc[:, None])),
                    w_f,
                    axis=1,
                )
                / np.pi
            )
        return K

    def compute_excitation_irf(self):
        """FK and diffraction IRFs on the F2T time grid t_irf."""
        self.fk_irf = self.excitation_irf(self.w, self.Ffk, self.t_irf)
        self.diff_irf = self.excitation_irf(self.w, self.Fdiff, self.t_irf)

    def resample_irf(self, dt_new):
        """Resample the excitation IRFs (total, FK, diffraction) to dt_new."""
        t_old = self.t_irf
        n_new = int(np.floor((t_old[-1] - t_old[0]) / dt_new)) + 1
        t_new = t_old[0] + dt_new * np.arange(n_new)
        self.fe_irf = np.interp(t_new, t_old, self.fe_irf)
        self.fk_irf = np.interp(t_new, t_old, self.fk_irf)
        self.diff_irf = np.interp(t_new, t_old, self.diff_irf)
        self.t_irf = t_new

    # %% CHECKS

    @staticmethod
    def _nrmse(pred, ref):
        return float(np.sqrt(np.mean((pred - ref) ** 2)) / (np.max(ref) - np.min(ref)))

    def checks(self):
        """Verification numbers: FK + diffraction vs total (coefficients,
        IRF vs F2T), radiation fit, A_inf vs hemisphere value 0.5*rho*V."""
        Fsum = self.Ffk + self.Fdiff
        return {
            "coef_fk_diff_vs_total_max_rel": float(
                np.max(np.abs(Fsum - self.Fe)) / np.max(np.abs(self.Fe))
            ),
            "irf_fk_diff_vs_f2t_nrmse": self._nrmse(
                self.fk_irf + self.diff_irf, self.fe_irf
            ),
            "irf_python_total_vs_f2t_nrmse": self._nrmse(
                self.excitation_irf(self.w, self.Fe, self.t_irf), self.fe_irf
            ),
            "rad_order": self.rad_fit["order"],
            "rad_fit_nmse": self.rad_fit["nmse"],
            "rad_passivity_enforced": self.rad_fit.get("passivity", {}).get("enforced"),
            "ma_inf_over_half_rhoV": float(
                self.ma_inf / (0.5 * self.rho * 2 / 3 * np.pi * self.r**3)
            ),
        }

    def print_checks(self):
        c = checks = self.checks()
        log.info(
            f"HydroSphere '{self.name}': {len(self.w)} frequencies "
            f"[{self.w[0]:.3f}, {self.w[-1]:.3f}] rad/s, water depth {self.water_depth}\n"
            f"  FK + diff vs total coefficient : max rel. error {c['coef_fk_diff_vs_total_max_rel']:.2e}\n"
            f"  FK + diff IRF vs F2T total IRF : NRMSE {c['irf_fk_diff_vs_f2t_nrmse']:.2e}\n"
            f"  Python total IRF vs F2T IRF    : NRMSE {c['irf_python_total_vs_f2t_nrmse']:.2e}\n"
            f"  radiation state space          : order {c['rad_order']}, NMSE {c['rad_fit_nmse']:.2e}, "
            f"passivity enforced: {c['rad_passivity_enforced']}\n"
            f"  A_inf / (0.5 rho V)            : {c['ma_inf_over_half_rhoV']:.3f} "
            f"(floating hemisphere: 1.000)"
        )
        return checks

    # %% PI GAINS

    def PI_map(self, T, H=None, save_path="PI_map", show=False):
        """
        Optimal PI gains (complex-conjugate control) against the wave period:
        <save_path>.png (Kp and Ki vs T) and <save_path>.csv (T, Kp, Ki).
        The gains depend on the period only (linear hydrodynamics), not on
        the wave height: H is accepted for old callers and ignored.
        show=False: the figure is saved and closed (no blocking window).
        """
        T = np.sort(np.atleast_1d(np.asarray(T, dtype=float)))
        Kp, Ki = np.array([self.pi_gain(t) for t in T]).T

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, gain, name in ((axes[0], Kp, "Kp"), (axes[1], Ki, "Ki")):
            ax.plot(T, gain, marker="o")
            ax.set_xlabel("T [s]")
            ax.set_ylabel(name)
            ax.set_title(f"Optimal {name} vs period (independent of H)")
            ax.grid(True)
        fig.tight_layout()

        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path.with_name(save_path.name + ".png"), dpi=300)
        pd.DataFrame({"T": T, "Kp": Kp, "Ki": Ki}).to_csv(
            save_path.with_name(save_path.name + ".csv"), index=False
        )
        if show:
            plt.show()
        else:
            plt.close(fig)

    def pi_gain(self, T):
        """
        Calculate the complex conjugate control associated PI controller gain for period T
        """
        wi = 2 * np.pi / T
        Ki = np.interp(wi, self.w, self.Ki)
        Kp = np.interp(wi, self.w, self.Kp)

        return Kp, Ki

    # %% PLOTS
    # Each plot saves <save_dir>/<name>_<plot>.png when save_dir is given.

    def _finish(self, fig, save_dir, plot, show):
        fig.tight_layout()
        if save_dir is not None:
            save_dir = Path(save_dir)
            save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_dir / f"{self.name}_{plot}.png", dpi=200)
        if show:
            plt.show()
        else:
            plt.close(fig)

    def plot_hydro(self, save_dir=None, show=True):
        """Added mass (with A_0, A_inf) and radiation damping."""
        fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
        axes[0].plot(self.w, self.ma, label="A(w)")
        axes[0].axhline(self.ma_inf, ls="--", color="k", label="A_inf")
        if np.isfinite(self.ma_0):
            axes[0].axhline(self.ma_0, ls=":", color="k", label="A_0")
        axes[0].set_ylabel("Added mass [kg]")
        axes[0].set_title(f"Radiation coefficients  —  {self.name}")
        axes[0].legend()
        axes[1].plot(self.w, self.B)
        axes[1].set_ylabel("Radiation damping [N.s/m]")
        axes[1].set_xlabel("omega [rad/s]")
        for ax in axes:
            ax.grid(True)
        self._finish(fig, save_dir, "hydro_coef", show)

    def plot_excitation(self, save_dir=None, show=True):
        """Excitation coefficients: total, FK, diffraction and FK + diffraction
        (verification: FK + diffraction must equal the total)."""
        Fsum = self.Ffk + self.Fdiff
        fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
        for X, label, style in (
            (self.Fe, "total (.3)", "-"),
            (self.Ffk, "FK (.3fk)", "-"),
            (self.Fdiff, "diffraction (.3sc)", "-"),
            (Fsum, "FK + diffraction", "--"),
        ):
            axes[0].plot(self.w, np.abs(X), style, label=label)
            axes[1].plot(self.w, np.angle(X), style, label=label)
        axes[0].set_ylabel("|X| [N/m]")
        axes[0].set_title(f"Excitation coefficients  —  {self.name}")
        axes[0].legend()
        axes[1].set_ylabel("phase [rad]")
        axes[1].set_xlabel("omega [rad/s]")
        for ax in axes:
            ax.grid(True)
        self._finish(fig, save_dir, "excitation_coef", show)

    def plot_irf(self, save_dir=None, show=True):
        """Excitation IRFs: F2T total vs FK + diffraction (verification), and
        the FK and diffraction IRFs."""
        nrmse = self._nrmse(self.fk_irf + self.diff_irf, self.fe_irf)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(self.t_irf, self.fe_irf, label="total (F2T _JR.3)")
        ax.plot(self.t_irf, self.fk_irf + self.diff_irf, "--", label="FK + diffraction")
        ax.plot(self.t_irf, self.fk_irf, label="FK")
        ax.plot(self.t_irf, self.diff_irf, label="diffraction")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("K(t) [N/(m.s)]")
        ax.set_title(
            f"Excitation IRF  —  {self.name}  (FK + diff vs F2T: NRMSE = {nrmse:.2e})"
        )
        ax.legend()
        ax.grid(True)
        self._finish(fig, save_dir, "excitation_irf", show)

    def plot_radiation(self, save_dir=None, show=True):
        """Radiation kernel vs state-space fit, and radiation IRF (F2T _KR.1)
        vs the state-space impulse response."""
        H, H_fit = self.rad_fit["H_ref"], self.rad_fit["H_fit"]
        fig, axes = plt.subplots(3, 1, figsize=(8, 9))
        axes[0].plot(self.w, np.abs(H), label="WAMIT")
        axes[0].plot(self.w, np.abs(H_fit), "--", label="state space")
        axes[0].set_ylabel("|H(iw)| [N.s/m]")
        axes[0].set_title(
            f"Radiation state space  —  {self.name}  (order {self.rad_fit['order']}, "
            f"NMSE = {self.rad_fit['nmse']:.2e})"
        )
        axes[0].legend()
        axes[1].plot(self.w, np.angle(H), label="WAMIT")
        axes[1].plot(self.w, np.angle(H_fit), "--", label="state space")
        axes[1].set_ylabel("phase [rad]")
        axes[1].set_xlabel("omega [rad/s]")
        axes[2].plot(self.t_rad_irf, self.rad_irf, label="F2T _KR.1")
        axes[2].plot(
            self.t_rad_irf, self.rad_ss_irf(self.t_rad_irf), "--", label="state space"
        )
        axes[2].set_ylabel("K_rad(t) [N/m]")
        axes[2].set_xlabel("t [s]")
        axes[2].legend()
        for ax in axes:
            ax.grid(True)
        self._finish(fig, save_dir, "radiation", show)

    def plot_pi_gains(self, save_dir=None, show=True):
        """Plot PI controller gains."""
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(self.w, self.Kp, label="Kp")
        ax.plot(self.w, self.Ki, label="Ki")
        ax.set_xlabel("Frequency [rad/s]")
        ax.set_ylabel("Gain value")
        ax.set_title("PI Controller Gains")
        ax.legend()
        ax.grid(True)
        self._finish(fig, save_dir, "pi_gains", show)

    def plot_all(self, save_dir=None, show=True):
        """All hydro plots (and the mesh if generated)."""
        self.plot_hydro(save_dir, show)
        self.plot_excitation(save_dir, show)
        self.plot_irf(save_dir, show)
        self.plot_radiation(save_dir, show)
        self.plot_pi_gains(save_dir, show)
        if self.panels is not None:
            self.plot_mesh(save_dir, show)

    # %% MESH

    def make_mesh(self, n_theta=20, n_phi=20):
        """
        Generate a sphere panel mesh using capytaine and store it as
        self.panels. Re-call with different resolution to regenerate.

        Parameters
        ----------
        n_theta : int  -- number of elevation divisions
        n_phi   : int  -- number of azimuth divisions

        Stores
        ------
        self.panels : dict with keys
            centroids  (N, 3)  -- panel centroid in body frame [m]
            normals    (N, 3)  -- outward unit normal at centroid
            areas      (N,)    -- panel area [m^2]
            n_panels, n_theta, n_phi
            _mesh              -- the raw capytaine Mesh object
        """
        import capytaine as cpt

        mesh = cpt.mesh_sphere(
            radius=self.r,
            center=(0.0, 0.0, 0.0),
            resolution=(n_theta, n_phi),
        )

        self.panels = {
            "centroids": mesh.faces_centers,
            "normals": mesh.faces_normals,
            "areas": mesh.faces_areas,
            "n_theta": n_theta,
            "n_phi": n_phi,
            "n_panels": mesh.nb_faces,
            "_mesh": mesh,  # kept for plot and export
        }
        self.panels["equilibrium_offset"] = self.equilibrium_offset(self.panels)
        log.info(
            f"Mesh generated: {mesh.nb_faces} panels (n_theta={n_theta}, n_phi={n_phi}), "
            f"equilibrium offset {self.panels['equilibrium_offset'] * 1e3:.2f} mm"
        )
        return self.panels

    def equilibrium_offset(self, panels):
        """
        Mesh quality of the panel hydrostatics: heave offset [m] of the body
        equilibrium predicted by the panel method, in still water.
        Panel static force at rest (x = 0, eta = 0, wetted panels z_c < 0):
            F0 = -sum(-rho*g*z_c * n_z * dS) - m*g   (exact: 0)
        offset = F0 / K, K = rho*g*pi*r^2. Positive: the panel model floats
        higher than the exact sphere. Stored in panels["equilibrium_offset"].
        """
        z = panels["centroids"][:, 2]
        nzA = panels["normals"][:, 2] * panels["areas"]
        wet = z < 0
        F0 = -np.sum(-self.rho * self.g * z[wet] * nzA[wet]) - self.mass * self.g
        return float(F0 / self.stiffness)

    def plot_mesh(self, save_dir=None, show=True):
        """3D view of the panel mesh (matplotlib, so it can be saved)."""
        if self.panels is None:
            raise RuntimeError("No mesh -- call make_mesh() first.")
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        mesh = self.panels["_mesh"]
        polys = [mesh.vertices[face] for face in mesh.faces]
        wet = self.panels["centroids"][:, 2] < 0
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(projection="3d")
        ax.add_collection3d(
            Poly3DCollection(
                polys,
                facecolors=np.where(wet, "tab:blue", "lightgrey"),
                edgecolors="k",
                linewidths=0.2,
                alpha=0.8,
            )
        )
        lim = 1.1 * self.r
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.set_title(
            f"Mesh  —  {self.name}  ({self.panels['n_panels']} panels, "
            f"equilibrium offset {self.panels['equilibrium_offset'] * 1e3:.2f} mm)"
        )
        self._finish(fig, save_dir, "mesh", show)

    def export_mesh(self, path, fmt="gdf"):
        """
        Export the panel mesh to a file using capytaine writers.

        Parameters
        ----------
        path : str or Path  -- output path (extension added automatically)
        fmt  : 'gdf' (WAMIT) or 'stl'
        """
        if self.panels is None:
            raise RuntimeError("No mesh -- call make_mesh() first.")

        from capytaine.io.mesh_writers import write_GDF, write_STL

        path = Path(path)
        mesh = self.panels["_mesh"]

        if fmt == "gdf":
            out = path.with_suffix(".gdf")
            write_GDF(str(out), mesh.vertices, mesh.faces)
            log.info(f"GDF mesh exported: {out}")
        elif fmt == "stl":
            out = path.with_suffix(".stl")
            write_STL(str(out), mesh.vertices, mesh.faces)
            log.info(f"STL mesh exported: {out}")
        else:
            raise ValueError(f"Unknown format '{fmt}'. Use 'gdf' or 'stl'.")

    # %% SAVE

    def save(self, out_dir):
        """Save <out_dir>/<name_output>/<name_output>.pkl and return that
        folder (the plots go in the same folder)."""
        folder = Path(out_dir) / self.name
        folder.mkdir(parents=True, exist_ok=True)
        file_path = folder / f"{self.name}.pkl"
        with open(file_path, "wb") as f:
            pickle.dump(self, f)
        log.info(f"HydroSphere saved: {file_path}")
        return folder
