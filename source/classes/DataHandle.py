import json
import logging
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from source.function.sea_state_utils import eta2all, CWR, wave_length, waveJ
from source.function.sea_state_plot import draw_ss_grid, draw_mehaute, eps_norm
from source.function.fe_conv import fe_conv
from source.function.resample import resample
from source.function.name_utils import num_tag
from source.function.save_pathing import save_pathing
from source.classes.Plotter import Plotter
from source.classes.Wave import Wave

log = logging.getLogger(__name__)

# raw CFD files (data/cfd/<case>/) and the raw data columns each must contain.
# wg0.csv is required. displacement.csv and force.csv are the body files: both
# present (body case) or both absent (wave-only case, e.g. empty basin).
# Time vector: from displacement.csv (time_s_) for a body case -- the time
# column of the CFD wg0.csv is not reliable --, from wg0.csv (Time_s_) for a
# wave-only case. The files are put side by side row by row.
# wg0.csv may hold several gauges: Elevation_0_m_ is the reference gauge at the
# body position (x = 0), used for every sea-state computation (eta); the other
# gauges Elevation_<i>_m_ are kept as eta_wg<i> when their positions are given
# in wg_positions.csv (gauge;x_m_), and ignored (warning) otherwise.
RAW_FILES = {
    "wg0.csv": ("Elevation_0_m_",),
    "displacement.csv": ("center_z_m_", "fvel_z_m_s_"),
    "force.csv": ("ForceFluid_z_N_", "ForceTotal_z_N_"),
}
TIME_BODY = ("displacement.csv", "time_s_")
TIME_WAVE_ONLY = ("wg0.csv", "Time_s_")
BODY_FILES = ("displacement.csv", "force.csv")
WG_POSITIONS = "wg_positions.csv"
WG_EXTRA = re.compile(r"^Elevation_(\d+)_m_$")

#! check fr
#! check fe

# %% CONSTRUCTOR


class DataHandle:
    def __init__(
        self,
        case_path: Path,
        wave_type,
        T_case,
        H_case,
        damping=0,
        stiffness=0,
        tag=None,
        cut_time: tuple = None,
        duration=None,
        data_name={
            "time_s_": "t",
            "center_z_m_": "x",
            "fvel_z_m_s_": "xdot",
            "Elevation_0_m_": "eta",
            "ForceFluid_z_N_": "fhyd_cfd",
            "ForceTotal_z_N_": "ftot",
        },
        g=9.81,
        rho=1025,
    ):
        self.T_case = T_case
        self.H_case = H_case
        self.wave_type = wave_type
        self.damping = damping
        self.stiffness = stiffness
        self.tag = tag
        self.cut_time = cut_time
        self.duration = duration
        self.data = data_name
        self.rho = rho
        self.g = g
        self.wave_comp = None  # wave components (A, w, k, phi), see decompose_wave
        self.wg_positions = (
            None  # gauge -> x [m] (several gauges only), see load_cfd_data
        )

        # build case file
        self.param2case(T_case, H_case)

        # load files
        self.load_cfd_data(case_path, data_name)

        # body case (motion + forces) or wave-only case (empty basin)
        if self.has_body and (damping is None or stiffness is None):
            raise ValueError(
                f"{self.case}: body case (displacement.csv, force.csv) needs numeric "
                f"PTO damping and stiffness, got {damping}, {stiffness}"
            )
        if not self.has_body and (damping is not None or stiffness is not None):
            raise ValueError(
                f"{self.case}: wave-only case (no displacement.csv / force.csv) -- "
                f"damping and stiffness must be null, got {damping}, {stiffness}"
            )

        # dt: the CFD time step, assumed uniform (gradients, cumulated energies)
        steps = np.diff(self.dataset["t"].to_numpy())
        self.dt = float(steps[0])
        if np.max(np.abs(steps - self.dt)) > 1e-6 * self.dt:
            log.warning(
                "%s: non-uniform time step (%.6g to %.6g s): dt = %.6g s assumed; "
                "set a resampling dt",
                self.case,
                steps.min(),
                steps.max(),
                self.dt,
            )

    @property
    def has_body(self) -> bool:
        """True if the case has body motion and forces (CFD with a body),
        False for a wave-only case (empty basin)."""
        return "x" in self.dataset.columns

    # %% METHODS

    @staticmethod
    def case_names(T, H, damping, stiffness, tag) -> tuple:
        """
        (raw CFD folder name, compact save name) of a case. PTO gains and tag
        are left out when None (wave-only case: no gains), e.g.
          out_Case_65_20_120000_-430000_example / Hs2p0_Te6p5_d120000_k-430000_example
          out_Case_66_20_emptybasin             / Hs2p0_Te6p6_emptybasin
        """
        parts = ["out", "Case", str(T).replace(".", ""), str(H).replace(".", "")]
        save_parts = [f"Hs{num_tag(H)}", f"Te{num_tag(T)}"]
        if damping is not None:
            parts.append(str(damping))
            save_parts.append(f"d{int(damping)}")
        if stiffness is not None:
            parts.append(str(stiffness))
            save_parts.append(f"k{int(stiffness)}")
        if tag is not None:
            parts.append(tag)
            save_parts.append(tag)
        return "_".join(parts), "_".join(save_parts)

    def param2case(self, T, H):  #: format depend on sim
        """
        case name input -> raw data file name (CFD folder name, unchanged).
        Also sets save_name: the compact name used for processed output files.
        """
        self.case, self.save_name = self.case_names(
            T, H, self.damping, self.stiffness, self.tag
        )

    def load_cfd_data(self, case_path, data_name):
        """
        load data: from cfd and process or from processed file.
        Looks for both new format (save_name) and old format (case).
        """

        # try new compact save_name format first
        # (name + ".csv", as save_pathing: with_suffix would cut a name with a dot)
        if (case_path / f"{self.save_name}_data.csv").is_file():
            self.dataset = pd.read_csv(case_path / f"{self.save_name}_data.csv")
            self.wave_params = pd.read_csv(case_path / f"{self.save_name}_wave.csv")
            self._load_wave_comp(case_path, self.save_name)
            pos = case_path / f"{self.save_name}_{WG_POSITIONS}"
            if pos.is_file():
                self.wg_positions = pd.read_csv(pos)
        # look for existing specific name file (legacy)
        elif (case_path.with_suffix(".csv")).is_file():
            case_path = case_path.parent / case_path.name.rsplit("_", 1)[0]
            self.dataset = pd.read_csv(
                (case_path.parent / (case_path.name + "_data")).with_suffix(".csv")
            )
            self.wave_params = pd.read_csv(
                (case_path.parent / (case_path.name + "_wave")).with_suffix(".csv")
            )
        # look for existing old-format name file
        elif ((case_path / f"{self.case}_data").with_suffix(".csv")).is_file():
            self.dataset = pd.read_csv(
                (case_path / f"{self.case}_data").with_suffix(".csv")
            )
            self.wave_params = pd.read_csv(
                (case_path / f"{self.case}_wave").with_suffix(".csv")
            )
            self._load_wave_comp(case_path, self.case)

            # process from scratch
        else:
            full_path = case_path / f"{self.case}"
            if not (full_path / "wg0.csv").is_file():
                raise FileNotFoundError(
                    f"{self.case}: wave gauge file wg0.csv not found in {full_path}"
                )
            present = [f for f in BODY_FILES if (full_path / f).is_file()]
            if len(present) == 1:
                raise FileNotFoundError(
                    f"{self.case}: {present[0]} without "
                    f"{[f for f in BODY_FILES if f not in present][0]} -- a body case "
                    "needs both, a wave-only case neither"
                )
            if not present:
                log.warning(
                    "%s: no displacement.csv / force.csv -- wave-only case (no body "
                    "motion and forces)",
                    self.case,
                )
            files = ["wg0.csv"] + present

            time_file, time_col = TIME_BODY if present else TIME_WAVE_ONLY
            extra_kept = (full_path / WG_POSITIONS).is_file()
            frames = []
            for f in files:
                df = pd.read_csv(full_path / f, sep=";")
                missing = [c for c in RAW_FILES[f] if c not in df.columns]
                if missing:
                    raise KeyError(
                        f"{self.case}: column(s) {missing} not found in {f} "
                        f"(columns: {list(df.columns)})"
                    )
                keep = list(RAW_FILES[f])
                if f == time_file:
                    if time_col not in df.columns:
                        raise KeyError(
                            f"{self.case}: time column {time_col!r} not found in {f} "
                            f"(columns: {list(df.columns)})"
                        )
                    df = df.rename(columns={time_col: "t"})
                    keep = ["t"] + keep
                if f == "wg0.csv":
                    others = [
                        c
                        for c in df.columns
                        if WG_EXTRA.match(c) and c != "Elevation_0_m_"
                    ]
                    if others and extra_kept:
                        keep += others
                    elif others:
                        log.warning(
                            "%s: %d extra gauge(s) in wg0.csv ignored (no %s)",
                            self.case,
                            len(others),
                            WG_POSITIONS,
                        )
                frames.append(df[keep])
            log.info("%s: time vector from %s (%s)", self.case, time_file, time_col)
            df_all = pd.concat(frames, axis=1)

            # rename: mapped columns, extra gauges Elevation_<i>_m_ -> eta_wg<i>
            extra = {
                c: f"eta_wg{WG_EXTRA.match(c).group(1)}"
                for c in df_all.columns
                if WG_EXTRA.match(c) and c != "Elevation_0_m_"
            }
            df_all = df_all.rename(columns={**data_name, **extra})

            # gauge positions (several gauges)
            if extra:
                pos = pd.read_csv(full_path / WG_POSITIONS, sep=";")
                if list(pos.columns) != ["gauge", "x_m_"]:
                    raise KeyError(
                        f"{self.case}: {WG_POSITIONS} columns must be gauge;x_m_"
                    )
                gauges = {0} | {int(WG_EXTRA.match(c).group(1)) for c in extra}
                if set(pos["gauge"]) != gauges:
                    raise ValueError(
                        f"{self.case}: {WG_POSITIONS} gauges do not match wg0.csv"
                    )
                x0 = float(pos.loc[pos["gauge"] == 0, "x_m_"].iloc[0])
                if x0 != 0.0:
                    raise ValueError(
                        f"{self.case}: reference gauge 0 must be at x = 0 (body position), got {x0}"
                    )
                self.wg_positions = pos.sort_values("gauge").reset_index(drop=True)
                log.info(
                    "%s: %d wave gauges, reference gauge 0 at x = 0",
                    self.case,
                    len(gauges),
                )

            # cut the dataframe at the first row with a NaN (record ended
            # early in one of the files); a NaN in the first row leaves no data
            nan_rows = df_all.isna().any(axis=1)
            if nan_rows.any():
                nan_row_idx = nan_rows.idxmax()
                if nan_row_idx == df_all.index[0]:
                    cols = list(df_all.columns[df_all.iloc[0].isna()])
                    raise ValueError(
                        f"{self.case}: NaN in the first row of the CFD data, "
                        f"column(s) {cols}"
                    )
                df_all = df_all.loc[: nan_row_idx - 1]

            # cut transient
            if self.cut_time is not None:
                t_end = df_all["t"].iloc[-1] - self.cut_time[1]
                df_all = df_all[
                    (df_all["t"] >= self.cut_time[0]) & (df_all["t"] <= t_end)
                ].copy()

            # cut duration
            if self.duration is None:
                self.duration = df_all["t"].iloc[-1] - df_all["t"].iloc[0]
            else:
                t_end = df_all["t"].iloc[0] + self.duration
                df_all = df_all[(df_all["t"] <= t_end)]

            # log
            df_all.reset_index(drop=True, inplace=True)
            self.dataset = df_all

    def _load_wave_comp(self, case_path: Path, name: str):
        path = case_path / f"{name}_wave_recon.csv"
        if path.is_file():
            self.wave_comp = pd.read_csv(path)

    def decompose_wave(self, energy_fraction=Wave.DEFAULT_ENERGY_FRACTION):
        """
        Decompose the recorded eta into wave components via Wave (type
        "import"). Call on the final time grid (after resample).
        Stores:
          self.wave_comp       : DataFrame A, w, k, phi (all components of
                                 the band holding energy_fraction of the energy)
          dataset["eta_rec"]   : recomposed elevation from those components
          wave_params columns  : wave_energy_fraction, n_wave_comp, w_start,
                                 w_end, eta_rec_nrmse_true (fit of eta_rec vs eta)
          wave_params rows     : spectrum cut to the same band, so the w (or f)
                                 rows of _wave.csv and _wave_recon.csv match
        All are written by save(). Returns eta_rec_nrmse_true.
        """
        wave = Wave(
            type="import",
            T=self.T_case,
            H=self.H_case,
            t=self.dataset["t"].to_numpy(),
            eta=self.dataset["eta"].to_numpy(),
            energy_fraction=energy_fraction,
            water_depth=self.water_depth,
        )
        self.wave_comp = wave.comp
        self.dataset["eta_rec"] = wave.eta_rec

        nrmse = wave.reconstruction_nrmse()

        # same frequency vector for the spectrum (_wave.csv) and the
        # components (_wave_recon.csv): keep the spectrum rows inside the band
        x_col = "w" if "w" in self.wave_params.columns else "f"
        x_w = self.wave_params[x_col].to_numpy() * (1.0 if x_col == "w" else 2 * np.pi)
        w_c = wave.comp["w"].to_numpy()
        tol = 0.5 * float(np.median(np.diff(w_c))) if len(w_c) > 1 else 1e-9
        in_band = (x_w >= w_c.min() - tol) & (x_w <= w_c.max() + tol)
        self.wave_params = self.wave_params[in_band].reset_index(drop=True)
        if len(self.wave_params) != len(w_c):
            log.warning(
                "%s: %d spectrum rows vs %d wave components in the band",
                self.label,
                len(self.wave_params),
                len(w_c),
            )

        self.wave_params["wave_energy_fraction"] = energy_fraction
        self.wave_params["n_wave_comp"] = len(wave.comp)
        self.wave_params["w_start"] = float(wave.comp["w"].min())
        self.wave_params["w_end"] = float(wave.comp["w"].max())
        self.wave_params["eta_rec_nrmse_true"] = nrmse
        return nrmse

    def compute_nonlinear_forces(self, hydro_sphere, n_wave_components=None):
        """
        Forces evaluated with the CFD motion (x, xdot) and the reconstructed
        wave eta(x, t), with the same force classes as the models (same column
        names, so model and CFD can be compared by name):
          fhs_nl_eta_x     V_sub static (reference z = eta), panels, incl. -m*g
          fhs_nl_eta_z0_x  Giorgi static (reference z = 0), panels, incl. -m*g
          f_fk_nl_x        nonlinear FK dynamic pressure, panels
        Call after decompose_wave. Needs hydro_sphere.panels (skipped with a
        warning otherwise). n_wave_components: components of the FK dynamic
        pressure (None = all of the band).
        """
        from source.classes.Model import PanelPressure

        if not self.has_body:
            raise ValueError(
                f"{self.label}: wave-only case, no body motion for the forces"
            )
        panels = getattr(hydro_sphere, "panels", None)
        if panels is None:
            log.warning(
                "%s: no mesh in the HydroSphere -- fhs_nl_eta_x, fhs_nl_eta_z0_x, "
                "f_fk_nl_x not computed",
                self.label,
            )
            return
        ds = self.dataset
        t = ds["t"].to_numpy()
        X = np.column_stack([ds["x"].to_numpy(), ds["xdot"].to_numpy()])
        m = hydro_sphere.mass
        comps = self.wave_components()
        terms = [
            PanelPressure(  # Giorgi static + FK dynamic, one panel pass
                panels,
                self.rho,
                self.g,
                m,
                "x",
                "z0",
                True,
                wave_components=comps,
                n_max=n_wave_components,
                water_depth=hydro_sphere.water_depth,
                static_name="fhs_nl_eta_z0_x",
                dynamic_name="f_fk_nl_x",
            ),
            PanelPressure(  # V_sub static
                panels,
                self.rho,
                self.g,
                m,
                "x",
                "eta",
                False,
                wave_components=comps,
                water_depth=hydro_sphere.water_depth,
                static_name="fhs_nl_eta_x",
            ),
        ]
        for term in terms:
            rows = [
                term.compute_parts(ti, Xi, interpolate=True) for ti, Xi in zip(t, X)
            ]
            for col in term.output_names:
                ds[col] = [row[col] for row in rows]

    def wave_components(self) -> list:
        """
        Wave components as a list of (A, w, k, phi) for FKNonlinear.
        Uses the components saved when the case was handled. Cases handled
        before the decomposition existed are decomposed in memory (warning).
        """
        if self.wave_comp is None:
            log.warning(
                "No saved wave components for %s -- decomposing in memory with "
                "energy_fraction=%s. Re-run run_handle_data to store them.",
                self.label,
                Wave.DEFAULT_ENERGY_FRACTION,
            )
            self.decompose_wave()
        return Wave.comp_to_tuples(self.wave_comp)

    def processData(
        self,
        water_depth,
        r=None,
        hydro_sphere=None,
        freq="f",
        S_type="JONSWAP",
        gamma=3.3,
    ):
        """
        force convention:
            CFD:
            fhyd_cfd: total nonlinear fluid force from CFD [loaded]

            NL:
            fhs_nl_eta: nonlinear hydrostatic force considering eta and including gravity [computed]
            fb_nl_eta: nonlinear buoyancy force considering eta [computed]
            fhd_nl_eta_r: nonlinear hydrodynamic force considering eta and radiation force, fhyd_cfd - fb_nl_eta [deducted]
            fhd_nl_eta: nonlinear hydrodynamic force considering eta but not radiation force, fhyd_cfd - fb_nl_eta - fr_lin [deducted]

            fhs_nl: nonlinear hydrostatic force not considering eta and including gravity [computed]
            fb_nl: nonlinear buoyancy force not considering eta [computed]
            fhd_nl_r: nonlinear hydrodynamic force not considering eta but including radiation force, fhyd_cfd - fb_nl [deducted]
            fhd_nl: nonlinear hydrodynamic force not considering eta and radiation force, fhyd_cfd - fb_nl - fr_lin [deducted]

            LIN:
            fhyd_lin: total linear fluid force from BEM [computed]
            fhd_lin_comp: equivalent to fe + fr_lin, linear hydrodynamic force [computed]
            fe_lin : fe from linear convolution (total IRF) [computed]
            f_fk_lin, fd_lin : its Froude-Krylov and diffraction parts [computed]
            fr_lin : total linear radiation force [computed]
            fr_damp : damping part of radiation from radiation state-space [computed]
            fhs_lin: linear hydrostatic force (including gravity) [computed]
            fb_lin: linear buoyancy force [computed]

            fhd_lin: nonlinear hydrodynamic force not including radiation force, fhyd_cfd - fb_lin - fr_lin [deducted]
            fhd_lin_r: nonlinear hydrodynamic force including radiation force, fhyd_cfd - fb_lin [deducted]
        """

        # the linear forces need the radius (fb_lin): taken from the
        # HydroSphere when not given, an error when the two disagree
        if hydro_sphere is not None:
            if r is None:
                r = hydro_sphere.r
            elif not np.isclose(r, hydro_sphere.r):
                raise ValueError(
                    f"{self.case}: r = {r} differs from the HydroSphere radius "
                    f"{hydro_sphere.r}"
                )

        self.S_type = S_type
        self.gamma = gamma

        # wave parameters
        self.wave_params = eta2all(
            self.dataset["t"],
            self.dataset["eta"],
            wave_type=self.wave_type,
            freq=freq,
            S_type=self.S_type,
            gamma=self.gamma,
        )
        # water depth (input: m or "deep"), depth type (from h / L0) and wave
        # length at the energy period Te with the formula of that depth type
        Te = float(self.wave_params["Te"].iloc[0])
        Hs = float(self.wave_params["Hs"].iloc[0])
        L, kind = wave_length(Te, water_depth)
        self.wave_params["water_depth"] = water_depth
        self.wave_params["depth_type"] = kind
        self.wave_params["wave_length"] = L
        # energy flux with the group velocity of that depth
        self.wave_params["J"] = waveJ(Te, Hs, self.wave_type, water_depth=water_depth)

        self.dataset["etadot"] = np.gradient(self.dataset["eta"].to_numpy(), self.dt)

        # wave-only case: no PTO, power or forces
        if not self.has_body:
            return

        # fpto
        self.dataset["fd_pto"] = -self.damping * self.dataset["xdot"]
        self.dataset["fs_pto"] = -self.stiffness * self.dataset["x"]
        self.dataset["fpto"] = self.dataset["fd_pto"] + self.dataset["fs_pto"]

        # power
        self.dataset["Pd"] = -self.dataset["fd_pto"] * self.dataset["xdot"]
        self.dataset["Ps"] = -self.dataset["fs_pto"] * self.dataset["xdot"]
        self.dataset["Pabs"] = self.dataset["Pd"] + self.dataset["Ps"]

        self.dataset["Pabs_mean"] = np.mean(self.dataset["Pabs"])
        self.dataset["Pd_mean"] = np.mean(self.dataset["Pd"])
        self.dataset["Ps_mean"] = np.mean(self.dataset["Ps"])

        self.dataset["Eabs_accum"] = np.cumsum(self.dataset["Pabs"]) * self.dt
        self.dataset["Ed_accum"] = np.cumsum(self.dataset["Pd"]) * self.dt
        self.dataset["Es_accum"] = np.cumsum(self.dataset["Ps"]) * self.dt

        if r is not None:
            self.dataset["CWRabs"] = CWR(
                self.dataset["Pabs_mean"].iloc[0], self.wave_params["J"].iloc[0], r
            )

        # others
        self.dataset["xddot"] = np.gradient(self.dataset["xdot"].to_numpy(), self.dt)

        if r is not None:
            m = self.rho * 2 / 3 * np.pi * r**3
            self.dataset["fg"] = -m * self.g
            # ftot: total force on the body, read from the CFD (ForceTotal)
            # role column shared with the models (total fluid force, no gravity)
            self.dataset["F_hyd"] = self.dataset["fhyd_cfd"]
            self.dataset["fi"] = m * self.dataset["xddot"]

        # base hydro
        if r is not None:
            # fhs_nl
            h = r - self.dataset["x"]
            h = np.clip(h, 0, 2 * r)
            self.dataset["Sw"] = 2 * np.pi * r * h
            self.dataset["Vs"] = (np.pi * h**2 * (3 * r - h)) / 3
            self.dataset["fb_nl"] = self.dataset["Vs"] * self.rho * self.g
            self.dataset["fhs_nl"] = self.dataset["fb_nl"] + self.dataset["fg"]

            # fhs_nl_eta
            h_eta = r + (self.dataset["eta"] - self.dataset["x"])
            h_eta = np.clip(h_eta, 0, 2 * r)
            self.dataset["Sw_eta"] = 2 * np.pi * r * h_eta
            self.dataset["Vs_eta"] = (np.pi * h_eta**2 * (3 * r - h_eta)) / 3
            self.dataset["fb_nl_eta"] = self.dataset["Vs_eta"] * self.rho * self.g
            self.dataset["fhs_nl_eta"] = self.dataset["fb_nl_eta"] + self.dataset["fg"]

            # fb_lin
            self.dataset["fhs_lin"] = (
                -self.dataset["x"] * np.pi * r**2 * self.rho * self.g
            )

            self.dataset["fb_lin"] = self.dataset["fhs_lin"] - self.dataset["fg"]

        if hydro_sphere is not None:
            fe_irf = hydro_sphere.fe_irf
            t_irf = hydro_sphere.t_irf
            rad_ss = hydro_sphere.rad_ss
            ma_inf = hydro_sphere.ma_inf

            # fe (total, F2T IRF) and its parts: Froude-Krylov, diffraction
            self.dataset["fe_lin"] = fe_conv(
                self.dataset["eta"], fe_irf, self.dataset["t"], t_irf
            )
            self.dataset["f_fk_lin"] = fe_conv(
                self.dataset["eta"], hydro_sphere.fk_irf, self.dataset["t"], t_irf
            )
            self.dataset["fd_lin"] = fe_conv(
                self.dataset["eta"], hydro_sphere.diff_irf, self.dataset["t"], t_irf
            )

            # fr

            Ar = rad_ss["Ar"]
            Br = rad_ss["Br"]
            Cr = rad_ss["Cr"]
            Dr = rad_ss["Dr"]

            xdot = self.dataset["xdot"]

            n_steps = len(xdot)
            n_states = Ar.shape[0]

            z = np.zeros((n_steps, n_states))
            fr_damp = np.zeros(n_steps)

            for k in range(1, n_steps):
                # RK4 (input linearly interpolated at half step)
                u0, u1 = xdot[k - 1], xdot[k]
                uh = 0.5 * (u0 + u1)
                k1 = Ar @ z[k - 1] + Br * u0
                k2 = Ar @ (z[k - 1] + 0.5 * self.dt * k1) + Br * uh
                k3 = Ar @ (z[k - 1] + 0.5 * self.dt * k2) + Br * uh
                k4 = Ar @ (z[k - 1] + self.dt * k3) + Br * u1
                z[k] = z[k - 1] + self.dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

                fr_damp[k] = Cr @ z[k] + Dr * xdot[k]

            self.dataset["fr_damp"] = -fr_damp
            self.dataset["fr_lin"] = -(fr_damp + ma_inf * self.dataset["xddot"])

            # fhd_lin, fhyd_lin
            self.dataset["fhd_lin_comp"] = (
                self.dataset["fe_lin"] + self.dataset["fr_lin"]
            )
            self.dataset["fhyd_lin"] = (
                self.dataset["fhd_lin_comp"] + self.dataset["fb_lin"]
            )

        # deduced hydro
        if r is not None:
            self.dataset["fhd_lin_r"] = (
                self.dataset["fhyd_cfd"] - self.dataset["fb_lin"]
            )
            self.dataset["fhd_nl_r"] = self.dataset["fhyd_cfd"] - self.dataset["fb_nl"]
            self.dataset["fhd_nl_eta_r"] = (
                self.dataset["fhyd_cfd"] - self.dataset["fb_nl_eta"]
            )

            if hydro_sphere is not None:
                self.dataset["fhd_lin"] = (
                    self.dataset["fhyd_cfd"]
                    - self.dataset["fb_lin"]
                    - self.dataset["fr_lin"]
                )
                self.dataset["fhd_nl"] = (
                    self.dataset["fhyd_cfd"]
                    - self.dataset["fb_nl"]
                    - self.dataset["fr_lin"]
                )
                self.dataset["fhd_nl_eta"] = (
                    self.dataset["fhyd_cfd"]
                    - self.dataset["fb_nl_eta"]
                    - self.dataset["fr_lin"]
                )

        # active draft
        if r is not None:
            self.dataset["d"] = r + (self.dataset["eta"] - self.dataset["x"])
            self.dataset["d"] = np.clip(self.dataset["d"], 0, 2 * r)

    def resample(self, new_dt, time_col="t", kind="linear"):
        # same step up to round-off (t[1] - t[0] of the CFD, e.g.
        # 0.05000000000000071): no interpolation, dt set to the exact value
        steps = np.diff(self.dataset[time_col].to_numpy())
        uniform = np.max(np.abs(steps - new_dt)) <= 1e-6 * new_dt
        if np.isclose(new_dt, self.dt, rtol=1e-9, atol=0.0) and uniform:
            log.info("%s: data already at dt = %g s, not resampled", self.case, new_dt)
            self.dt = new_dt
            return
        if new_dt <= 0:
            raise ValueError("new_dt must be a positive value.")

        t = self.dataset[time_col].values
        new_data = {}
        t_new = None
        for col in self.dataset.columns:
            if col == time_col:
                continue
            t_new, x_new = resample(
                t, self.dataset[col].values, new_dt=new_dt, kind=kind
            )
            new_data[col] = x_new
        new_data[time_col] = t_new

        self.dataset = pd.DataFrame(new_data)
        self.dt = new_dt

    @staticmethod
    def cut_time(
        dataset,
        t_start,
        t_end,
        time_col="t",
        inclusive="both",
    ):
        if t_start >= t_end:
            raise ValueError("t_start must be smaller than t_end")

        def _cut_df(df: pd.DataFrame) -> pd.DataFrame:
            if time_col not in df.columns:
                raise KeyError(f"'{time_col}' not found in DataFrame")

            mask = df[time_col].between(t_start, t_end, inclusive=inclusive)
            return df.loc[mask].reset_index(drop=True)

        # Case 1: single DataFrame
        if isinstance(dataset, pd.DataFrame):
            return _cut_df(dataset)

        # Case 2: dict of DataFrames
        if isinstance(dataset, dict):
            out = {}
            for k, v in dataset.items():
                if not isinstance(v, pd.DataFrame):
                    raise TypeError(
                        f"Value for key '{k}' is not a DataFrame (got {type(v)})"
                    )
                out[k] = _cut_df(v)
            return out

        # Otherwise
        raise TypeError("dataset must be a pandas DataFrame or a dict of DataFrames")

    def save(self, path, name=None):

        # name — use compact save_name by default
        if name is None:
            name = self.save_name

        # make path
        full_path_data = save_pathing(path, name, "data", ".csv")
        full_path_wave = save_pathing(path, name, "wave", ".csv")

        # save to csv
        self.dataset.to_csv(full_path_data, index=False, encoding="utf-8")
        self.wave_params.to_csv(full_path_wave, index=False, encoding="utf-8")
        if self.wave_comp is not None:
            full_path_comp = save_pathing(path, name, "wave_recon", ".csv")
            self.wave_comp.to_csv(full_path_comp, index=False, encoding="utf-8")
        if self.wg_positions is not None:
            self.wg_positions.to_csv(
                Path(path) / f"{name}_{WG_POSITIONS}", index=False, encoding="utf-8"
            )

    @property
    def water_depth(self):
        """Water depth of the case (input of the handled case): m or "deep"."""
        if self.wave_params is None or "water_depth" not in self.wave_params.columns:
            raise KeyError(
                f"{self.label}: no water_depth in the wave parameters -- re-run "
                "run_handle_data (water_depth input)"
            )
        v = self.wave_params["water_depth"].iloc[0]
        return "deep" if v == "deep" else float(v)

    @property
    def label(self):
        """Case name from the measured Hs and Te (2 decimals) and the PTO
        gains and tag, e.g. Hs2p03_Te5p87_d120000_k-430000. Used as key and
        in output file names."""
        return self._label(decimals=2)

    @property
    def legacy_label(self):
        """Label before 12/2026 (Hs and Te with 1 decimal): to find outputs
        saved then."""
        return self._label(decimals=1)

    def _label(self, decimals):
        parts = [
            f"Hs{num_tag(self.wave_params.Hs[0], decimals)}",
            f"Te{num_tag(self.wave_params.Te[0], decimals)}",
        ]
        if self.damping is not None:
            parts.append(f"d{int(self.damping)}")
        if self.stiffness is not None:
            parts.append(f"k{int(self.stiffness)}")
        if self.tag is not None:
            parts.append(self.tag)
        return "_".join(parts)

    @classmethod
    def load_case_in(cls, case_dir: Path, json_path: Path = None) -> list:
        """
        Reconstruct the DataHandle objects for every case saved into case_dir,
        using the exact T_case/H_case/damping/stiffness/wave_type/cut_time/duration
        recorded in json_path (the run_process_raw.py-style config copied alongside
        the data). Each case is built through the normal constructor, so
        load_cfd_data picks up the already-saved CSVs directly -- no raw reprocessing.
        """
        if json_path is None:
            json_path = case_dir / f"{case_dir.name}.json"

        if not json_path.is_file():
            raise FileNotFoundError(
                f"No config copy found at {json_path}. from_processed_folder needs "
                "the run_process_raw.py config that produced this folder to "
                "reconstruct each case's exact parameters."
            )

        with open(json_path, "r") as f:
            raw = json.load(f)

        wave_type = raw.get("wave_type")
        cut_time = tuple(raw["cut_time"]) if raw.get("cut_time") is not None else None
        duration = raw.get("duration")

        case_lookup = {}
        for c in raw["cases"]:
            case_str, save_name = cls.case_names(
                c["T"], c["H"], c["damping"], c["stiffness"], c.get("tag")
            )

            case_lookup[case_str] = c  # old format key
            case_lookup[save_name] = c  # new format key

        instances = []
        for data_path in sorted(case_dir.glob("*_data.csv")):
            case = data_path.name[: -len("_data.csv")]
            if case not in case_lookup:
                raise ValueError(
                    f"Found '{data_path.name}' with no matching entry in {json_path}"
                )

            c = case_lookup[case]
            obj = cls(
                case_path=case_dir,
                wave_type=wave_type,
                T_case=c["T"],
                H_case=c["H"],
                damping=c["damping"],
                stiffness=c["stiffness"],
                tag=c.get("tag"),
                cut_time=cut_time,
                duration=duration,
            )
            instances.append(obj)

        return instances

    # %% PLOTS

    # sea state
    @staticmethod
    def plot_seastate(objs, save_path=None, name=None):
        DataHandle.plot_spectrum(objs, save_path=save_path, name=name)
        DataHandle.plot_line(objs, y="eta", save_path=save_path, name=name)
        DataHandle.plot_eta_rec(objs, save_path=save_path)
        DataHandle.plot_grid_ss(objs, save_path=save_path, name=name)

    @staticmethod
    def plot_eta_rec(objs, save_path=None):
        """Measured eta vs recomposed eta_rec, one figure per case, with the
        fit (eta_rec_nrmse_true from the wave decomposition) in the title."""
        if not isinstance(objs, (list, tuple)):
            objs = [objs]
        for obj in objs:
            for col, where in (
                ("eta_rec", obj.dataset),
                ("eta_rec_nrmse_true", obj.wave_params),
            ):
                if col not in where.columns:
                    raise KeyError(
                        f"'{col}' not found for case '{obj.label}': rerun "
                        f"run_handle_data so the wave is decomposed"
                    )
            nrmse = float(obj.wave_params["eta_rec_nrmse_true"].iloc[0])
            DataHandle.plot_line(
                [obj],
                y=["eta", "eta_rec"],
                ylabel="eta [m]",
                title=f"eta vs eta_rec  —  {obj.label}  (NRMSE = {nrmse:.2e})",
                save_path=save_path,
                name=obj.label,
                suffix="eta_rec",
            )

    @staticmethod
    def plot_spectrum(objs, save_path=None, name=None):

        if not isinstance(objs, (list, tuple)):
            objs = [objs]

        if "w" in objs[0].wave_params.columns:
            x_col, xlabel = "w", "omega [rad/s]"
        elif "f" in objs[0].wave_params.columns:
            x_col, xlabel = "f", "f [Hz]"
        else:
            raise KeyError("wave_params must contain either 'w' or 'f'")

        # one figure, one subplot per wave: measured spectra (FFT, filtered
        # FFT, Welch) vs the theoretical spectrum
        panels = []
        for obj in objs:
            wp = obj.wave_params
            x = wp[x_col]
            panels.append(
                (
                    obj.label,
                    [
                        (x, wp.S_fft, "S_fft"),
                        (x, wp.S_fft_filt, "S_fft_filt"),
                        (x, wp.S_welch, "S_welch"),
                        (
                            x,
                            wp.S_th,
                            f"theoretical ({wp.S_type[0]}, gamma={wp.gamma[0]})",
                        ),
                    ],
                )
            )
        Plotter.plot_lines_subplots(
            panels,
            xlabel=xlabel,
            ylabel="m^2.Hz",
            title="Spectrum realization",
            save_path=save_path,
            name=name,
            suffix="spectrum",
        )

    @staticmethod
    def plot_grid_ss(objs, save_path=None, name=None):
        """
        Sea states of the cases: Te x Hs plane colored by the steepness
        Hs/(g Te^2) (left), and the wave theory validity diagram of
        Le Mehaute (right). Shared with the metric report (sea_state_plot).
        """
        if not isinstance(objs, (list, tuple)):
            objs = [objs]

        wp = [obj.wave_params for obj in objs]
        group = {
            "label": "cases",
            "Te": np.array([w.Te.iloc[0] for w in wp]),
            "Hs": np.array([w.Hs.iloc[0] for w in wp]),
            "depth": [w.water_depth.iloc[0] if "water_depth" in w.columns else None for w in wp],
        }
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        norm = eps_norm([group])
        sc = draw_ss_grid(axes[0], [group], norm, fontsize=9)
        draw_mehaute(axes[1], [group], norm, fontsize=9)
        fig.colorbar(sc, ax=axes, label="steepness Hs / (g Te²)")
        fig.suptitle("Sea state grid", fontsize=11)
        Plotter._save(fig, save_path, name, "ss_grid")

    # power
    @staticmethod
    def plot_power(objs, save_path=None, name=None):
        DataHandle.plot_line(objs, y="power", save_path=save_path, name=name)
        DataHandle.plot_grid_power(
            objs, metric="Pabs_mean", save_path=save_path, name=name
        )
        DataHandle.plot_grid_power(
            objs, metric="CWRabs", save_path=save_path, name=name
        )
        DataHandle.plot_accumulated_energy(objs, save_path=save_path, name=name)

    @staticmethod
    def plot_grid_power(objs, metric="Pabs_mean", save_path=None, name=None):
        """
        Scatter cases on the (Te, Hs) grid (marker size ~ energy flux J),
        colored by any scalar-per-case dataset column, e.g. "Pabs_mean",
        "Puse_mean", "CWRabs", "CWRuse".
        """
        if not isinstance(objs, (list, tuple)):
            objs = [objs]

        if metric not in objs[0].dataset.columns:
            raise KeyError(f"'{metric}' not found in dataset")

        Te = np.array([obj.wave_params.Te[0] for obj in objs])
        Hs = np.array([obj.wave_params.Hs[0] for obj in objs])
        J = np.array([obj.wave_params.J[0] for obj in objs])
        values = np.array([obj.dataset[metric][0] for obj in objs])

        Plotter.plot_grid(
            Te,
            Hs,
            s=J,
            c=values,
            xlabel="Te [s]",
            ylabel="Hs [m]",
            clabel=metric,
            title=f"{metric} grid",
            save_path=save_path,
            name=name,
            suffix=f"grid_{metric}",
        )

    @staticmethod
    def plot_accumulated_energy(objs, variable="Eabs_accum", save_path=None, name=None):
        if not isinstance(objs, (list, tuple)):
            objs = [objs]

        if variable not in objs[0].dataset.columns:
            raise KeyError(f"'{variable}' not found in dataset")

        series = [(obj.dataset["t"], obj.dataset[variable], obj.label) for obj in objs]

        Plotter.plot_lines(
            series,
            xlabel="t [s]",
            ylabel="Energy [J]",
            title="Accumulated energy",
            save_path=save_path,
            name=name,
            suffix="energy_accum",
        )

    # dynamics
    @staticmethod
    def plot_dynamics(objs, save_path=None, name=None):
        # x vs xdot
        DataHandle.plot_line(
            objs,
            x="x",
            y="xdot",
            xlabel="x [m]",
            ylabel="xdot [m/s]",
            title="Phase plot (x vs xdot)",
            save_path=save_path,
            name=name,
            suffix="phase",
        )
        # x, eta, xdot vs time (the default plot_line shortcut)
        DataHandle.plot_line(objs, save_path=save_path, name=name)

    # variable: takes a column name or list of column names instead of true/false
    @staticmethod
    def variable_entries(variable):
        """Normalise the "variable" plot option. Each entry is a column name
        (own figure) or a list of column names (overlaid on one figure).
        Returns [(columns, tag)], tag = names joined by '_' (title, file name)."""
        entries = variable if isinstance(variable, list) else [variable]
        out = []
        for entry in entries:
            cols = [entry] if isinstance(entry, str) else list(entry)
            if not cols or not all(isinstance(c, str) for c in cols):
                raise ValueError(
                    f"'variable' entries must be a column name or a list of "
                    f"column names, got {entry!r}"
                )
            out.append((cols, "_".join(cols)))
        return out

    @staticmethod
    def plot_variable(objs, variable, save_path=None, name=None):
        """Plot dataset columns by name via plot_line. A sub-list overlays its
        columns on one figure, e.g. [["eta", "eta_rec"], "x"].
        name (the wave/case name) is added to the title, like plot_states."""
        for cols, tag in DataHandle.variable_entries(variable):
            label = " vs ".join(cols)
            DataHandle.plot_line(
                objs,
                y=cols[0] if len(cols) == 1 else cols,  # string keeps shortcuts
                ylabel=cols[0] if len(cols) == 1 else "Value",
                title=f"{label}  —  {name}" if name else label,
                save_path=save_path,
                name=name,
                suffix=f"variable_{tag}",  # distinct from forces/states files
            )

    # hydro
    @staticmethod
    def plot_hydro(objs, save_path=None, name=None):
        # draft variation
        DataHandle.plot_distribution(
            objs,
            variable="d",
            xlabel="Draft [m]",
            title="Draft variation",
            save_path=save_path,
            name=name,
            suffix="draft",
        )
        # linear force (added mass/radiation, hydrostatic, excitation)
        DataHandle.plot_line(objs, y="lin_force", save_path=save_path, name=name)
        # CFD force (fluid force incl mass, hydrodyn force incl mass, nl hydrostatic)
        DataHandle.plot_line(objs, y="cfd_force", save_path=save_path, name=name)
        # lin hs vs nl hs (incl mass)
        DataHandle.plot_line(objs, y="hs_lin_vs_nl", save_path=save_path, name=name)
        # fe + fr vs nlfe
        DataHandle.plot_line(objs, y="fe_lin_vs_nl", save_path=save_path, name=name)
        # total fluid force CFD (incl mass) vs BEM
        DataHandle.plot_line(objs, y="force_cfd_vs_bem", save_path=save_path, name=name)

    @staticmethod
    def plot_force_check(objs, save_path=None, name=None):
        """
        Total fluid force, CFD vs linear BEM, one figure per case: fhyd_cfd
        and fhyd_lin on top, residual fhyd_cfd - fhyd_lin below, with the
        residual RMS relative to the CFD force standard deviation (the force
        holds the static buoyancy, a large mean that its RMS would include).
        Checks the processing (sign, mass, units) and shows how nonlinear the
        case is.
        name is unused (one file per case, named by the case label).
        """
        for obj in objs:
            ds = obj.dataset
            t, f_cfd, f_lin = ds["t"], ds["fhyd_cfd"], ds["fhyd_lin"]
            res = f_cfd - f_lin
            std_cfd = float(np.std(f_cfd))
            rel = float(np.sqrt(np.mean(res**2))) / std_cfd if std_cfd > 0 else np.nan
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
            ax1.plot(t, f_cfd, color="k", lw=1.0, label="fhyd_cfd (CFD)")
            ax1.plot(t, f_lin, lw=1.0, alpha=0.8, label="fhyd_lin (BEM)")
            ax1.set_ylabel("Force [N]")
            ax1.legend(fontsize=8)
            ax1.grid(True, alpha=0.4)
            ax2.plot(t, res, color="tab:red", lw=0.8)
            ax2.axhline(0, color="k", lw=0.6)
            ax2.set_xlabel("t [s]")
            ax2.set_ylabel("fhyd_cfd - fhyd_lin [N]")
            ax2.set_title(f"residual: RMS / std(fhyd_cfd) = {rel:.3f}", fontsize=9)
            ax2.grid(True, alpha=0.4)
            fig.suptitle(f"Total fluid force, CFD vs linear BEM  —  {obj.label}")
            plt.tight_layout()
            Plotter._save(fig, save_path, obj.label, "force_check")

    def distri_data(
        self,
        variables=None,
        normalize=False,
        bins=50,
        density=True,
        save_path=None,
        name=None,
    ):
        if variables is None:
            variables = ["x", "xdot", "eta"]
        elif isinstance(variables, str):
            variables = [variables]

        series = []
        for var in variables:
            if var in self.dataset.keys():
                data = self.dataset[var]

                if normalize:
                    max_val = np.max(np.abs(data))
                    if max_val > 0:
                        data = data / max_val

                series.append((data, var))
            else:
                log.warning(f"'{var}' not recognized")

        Plotter.plot_histogram(
            series,
            xlabel="Normalized value" if normalize else "Value",
            ylabel="Probability density" if density else "Count",
            title="Distribution of variables",
            bins=bins,
            density=density,
            save_path=save_path,
            name=name,
            suffix="distri",
        )
        plt.show()

    @staticmethod
    def scatter3d(
        objs,
        x="x",
        y="xdot",
        z="eta",
        normalize=False,
        xlabel=None,
        ylabel=None,
        zlabel=None,
        title=None,
        save_path=None,
        name=None,
        suffix=None,
    ):
        """
        DataHandle's default 3D combo (x, xdot, eta) over Plotter.scatter3d.
        Pass any other column names for a different 3D view; one point
        series per case.
        """
        Plotter.scatter3d(
            objs,
            x=x,
            y=y,
            z=z,
            normalize=normalize,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            title=title if title is not None else f"{z} vs {y} vs {x}",
            save_path=save_path,
            name=name,
            suffix=suffix if suffix is not None else "scatter3d",
        )

    @staticmethod
    def plot_distribution(
        objs,
        variable,
        bins=50,
        density=True,
        normalize=False,
        xlabel=None,
        ylabel=None,
        title=None,
        save_path=None,
        name=None,
        suffix=None,
    ):
        """
        Compare one variable's distribution across one or more cases, one
        histogram per case. Different shape from distri_data (which
        compares multiple variables within a single case).
        """
        if not isinstance(objs, (list, tuple)):
            objs = [objs]

        series = []
        for obj in objs:
            if variable in obj.dataset.columns:
                data = obj.dataset[variable]

                if normalize:
                    max_val = np.max(np.abs(data))
                    if max_val > 0:
                        data = data / max_val

                series.append((data, obj.label))
            else:
                log.warning(f"'{variable}' not recognized")

        Plotter.plot_histogram(
            series,
            xlabel=xlabel
            if xlabel is not None
            else ("Normalized value" if normalize else variable),
            ylabel=ylabel
            if ylabel is not None
            else ("Probability density" if density else "Count"),
            title=title if title is not None else f"Distribution of {variable}",
            bins=bins,
            density=density,
            save_path=save_path,
            name=name,
            suffix=suffix if suffix is not None else f"distri_{variable}",
        )

    @staticmethod
    def plot_line(
        objs,
        x="t",
        y=None,
        normalize=False,
        xlabel=None,
        ylabel=None,
        title=None,
        save_path=None,
        name=None,
        suffix=None,
    ):
        """
        DataHandle's shortcut layer over Plotter.plot_line: knows what "pto",
        "power", "eta", and the default dynamics group mean for this data
        type -- which columns, which axis labels, which title. Pass any
        other column name (or list of column names) as `y` for fully
        spontaneous plotting (e.g. x="x", y="xdot" for a phase plot); in
        that case Plotter.plot_line derives labels from whatever was
        actually asked for, since there's no predefined meaning to draw on.

        The actual data extraction and drawing lives in Plotter.plot_line,
        which only assumes objects expose `.dataset` (column access) and
        `.label` -- so it works just as well for any other data type built
        the same way, not just this one.
        """
        SHORTCUTS = {
            "pto": (["fpto", "fs_pto", "fd_pto"], "Force [N]", "PTO forces", "pto"),
            "power": (
                ["Pabs", "Pd", "Ps", "Pabs_mean", "Pd_mean", "Ps_mean"],
                "Power [W]",
                "Power time series",
                "power",
            ),
            "eta": (["eta"], "eta [m]", "Free surface elevation", "eta"),
            # linear force components: radiation (incl. added mass), hydrostatic, excitation
            "lin_force": (
                ["fr_lin", "fhs_lin", "fe_lin"],
                "Force [N]",
                "Linear force components",
                "lin_force",
            ),
            # CFD-side force breakdown: raw loaded force, deduced hydrodynamic
            # (still includes radiation/added-mass), deduced nonlinear hydrostatic
            "cfd_force": (
                ["fhyd_cfd", "fhd_nl_eta_r", "fhs_nl_eta", "fb_nl_eta"],
                "Force [N]",
                "CFD force components",
                "cfd_force",
            ),
            # linear vs nonlinear hydrostatic, both including the gravity/mass term
            "hs_lin_vs_nl": (
                ["fhs_lin", "fhs_nl_eta"],
                "Force [N]",
                "Linear vs nonlinear hydrostatic force (incl. gravity)",
                "hs_lin_vs_nl",
            ),
            # linear excitation+radiation combo (fe+fr) vs its CFD-deduced
            # nonlinear equivalent (CFD force minus nonlinear hydrostatic)
            "fe_lin_vs_nl": (
                ["fhd_lin_comp", "fhd_nl_eta_r"],
                "Force [N]",
                "Linear (fe + fr) vs nonlinear hydrodynamic force",
                "fe_lin_vs_nl",
            ),
            # total fluid force as measured by CFD vs as computed by BEM
            "force_cfd_vs_bem": (
                ["fhyd_cfd", "fhyd_lin"],
                "Force [N]",
                "Total fluid force: CFD vs BEM",
                "force_cfd_vs_bem",
            ),
        }

        if y is None:
            variables, default_ylabel, default_title, default_suffix = (
                ["x", "xdot", "eta"],
                "Value",
                "Dynamics",
                "dynamics",
            )
        elif isinstance(y, str) and y in SHORTCUTS:
            variables, default_ylabel, default_title, default_suffix = SHORTCUTS[y]
        elif isinstance(y, str):
            variables, default_ylabel, default_title, default_suffix = (
                [y],
                y,
                f"{y} vs {x}",
                y,
            )
        else:
            variables, default_ylabel, default_title, default_suffix = (
                list(y),
                None,
                None,
                "line",
            )

        default_xlabel = "t [s]" if x == "t" else x

        Plotter.plot_line(
            objs,
            x=x,
            y=variables,
            normalize=normalize,
            xlabel=xlabel if xlabel is not None else default_xlabel,
            ylabel=ylabel
            if ylabel is not None
            else ("Normalized value" if normalize else default_ylabel),
            title=title if title is not None else default_title,
            save_path=save_path,
            name=name,
            suffix=suffix if suffix is not None else default_suffix,
        )
