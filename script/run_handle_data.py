import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt

from source.config import DATA_DIR, INPUT_DIR, MODEL_DIR
from source.classes.DataHandle import DataHandle
from source.classes.Model import parse_n_wave_components
from source.classes.Plotter import Plotter
from source.function.fs_utils import rmtree_retry

"""
# -------------------------------------------------------------------------
# Name:            run_handle_data.py
# Description:     process and visualize raw SPH cases
#
# Author:          Antoine
# Collaborator:    Bona
# Date created:    06/2026
# Project:         surrogate_hydro
#
# Inputs:
# - [cases.json]: SPH cases processing and plotting parameters
# - [data/cfd/<case>/]: wg0.csv (required; several gauges: Elevation_0_m_ =
#   reference gauge at x = 0, used for the sea state, + wg_positions.csv),
#   displacement.csv and force.csv (both, or neither: wave-only case, e.g.
#   empty basin, with damping and stiffness null in the config)
#
# Outputs:
# - [<config_name>.json]: copy of the config used, for traceability.
# - [run.log]: this run's log.
# - [data.csv]: case timeseries (incl. eta_rec, the recomposed wave, and the
#   forces from the CFD motion and reconstructed wave: fhs_nl_eta_x,
#   fhs_nl_eta_z0_x, f_fk_nl_x; ftot = total force on the body, from the CFD ForceTotal_z_N_).
# - [wave.csv]: case wave parameters.
# - [wave_recon.csv]: wave components A, w, k, phi (eta = sum A cos(w t + phi)),
#   same w rows as the spectrum in wave.csv (energy band).
# - [wg_positions.csv]: gauge number and x position (several gauges only);
#   the other gauges are the eta_wg<i> columns of data.csv.
# - [plots/]: plot images (.png) and pickles for active reload (.pkl), saved
#   and closed (nothing shown; rerun option [3] reopens them). Standard plots
#   always made (STANDARD_PLOTS), plus the time series listed in "variable".
#
# Dependencies:
# - [DataHandle.py]: Class
# - [Plotter.py]: Class
# - [HydroSphere.pkl]: object mentionned in the config file
# - [Hydrosphere.py]: Class
# -------------------------------------------------------------------------
"""

# %% PRELIMINARIES

from source.function.log_utils import setup_logging  # noqa: E402

setup_logging()  # before any capytaine import, see log_utils
log = logging.getLogger(__name__)

# standard plots, always made: (name, DataHandle function). Those in BODY_PLOTS
# need the body motion/forces: skipped for wave-only cases (empty basin)
STANDARD_PLOTS = {
    "sea_state": DataHandle.plot_seastate,
    "power": DataHandle.plot_power,
    "dynamics": DataHandle.plot_dynamics,
    "hydro": DataHandle.plot_hydro,
    "3d": DataHandle.scatter3d,
    "force_check": DataHandle.plot_force_check,
}
BODY_PLOTS = {"power", "dynamics", "hydro", "3d", "force_check"}

CONFIG_KEYS = {
    "wave_type", "cut_time", "duration", "hydro_sphere_pkl", "dt",
    "water_depth", "wave_energy_fraction", "n_wave_components", "cases",
    "variable",
}
CASE_KEYS = {"T", "H", "damping", "stiffness", "tag"}

# %% FUNCTIONS AND CLASSES


@dataclass
class CaseConfig:
    """Everything one run needs: processing settings, cases, and what to plot."""

    wave_type: str
    cut_time: tuple
    duration: Optional[float]
    hydro_sphere_pkl: str
    dt: Optional[float]
    water_depth: object  # water depth [m] or "deep" (wave length)
    wave_energy_fraction: float  # energy band kept by the decomposition
    n_wave_components: Optional[int]  # components of the CFD-side FK force (None = all)
    cases: list
    variable: list  # extra time series plots ([] = none)


def load_config(config_path: Path) -> CaseConfig:
    """Read a run config from a JSON (.json) file: every key required, no
    unknown key (config and each case)."""
    with open(config_path, "r") as f:
        raw = json.load(f)
    entries = [(raw, CONFIG_KEYS, "handle config")] + [
        (c, CASE_KEYS, f"case {i}") for i, c in enumerate(raw.get("cases", []))
    ]
    for entry, keys, where in entries:
        unknown, missing = set(entry) - keys, keys - set(entry)
        if unknown or missing:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown) or 'none'}, missing "
                f"key(s) {sorted(missing) or 'none'}. Expected: {sorted(keys)}"
            )
    if not isinstance(raw["variable"], list):
        raise ValueError('handle config: "variable" must be a list ([] for none)')

    return CaseConfig(
        wave_type=raw["wave_type"],
        cut_time=tuple(raw["cut_time"]),
        duration=raw["duration"],
        hydro_sphere_pkl=raw["hydro_sphere_pkl"],
        dt=raw["dt"],
        water_depth=raw["water_depth"],
        wave_energy_fraction=raw["wave_energy_fraction"],
        n_wave_components=parse_n_wave_components(
            raw["n_wave_components"], "handle case"
        ),
        cases=raw["cases"],
        variable=raw["variable"],
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Process and visualize SPH cases.")
    parser.add_argument(
        "--case",
        type=Path,
        default="case.json",
        help="Filename inside inputs/handle/, e.g. cases.json (default: %(default)s)",
    )
    return parser.parse_args()


def process_case(
    case: dict,
    config: CaseConfig,
    hydro_sphere,
    in_path: Path,
    out_path: Path,
) -> DataHandle:
    """Load, process, and save a single case. Returns it. Raises on failure (caught by caller)."""
    log.info(
        "Processing %s | T=%s H=%s | d=%s k=%s%s",
        config.wave_type,
        case["T"],
        case["H"],
        case["damping"],
        case["stiffness"],
        f" | tag={case['tag']}" if case.get("tag") else "",
    )

    data = DataHandle(
        case_path=in_path,
        wave_type=config.wave_type,
        T_case=case["T"],
        H_case=case["H"],
        damping=case["damping"],
        stiffness=case["stiffness"],
        tag=case.get("tag"),
        cut_time=config.cut_time,
        duration=config.duration,
    )
    data.processData(
        config.water_depth, r=hydro_sphere.r, hydro_sphere=hydro_sphere, freq="w"
    )
    if config.water_depth != hydro_sphere.water_depth:
        log.warning(
            "    water depth differs: CFD case %s vs BEM (HydroSphere) %s -- the "
            "models use the BEM depth",
            config.water_depth,
            hydro_sphere.water_depth,
        )

    if config.dt is not None:
        data.resample(new_dt=config.dt)

    # wave decomposition on the final time grid (components + eta_rec)
    err = data.decompose_wave(energy_fraction=config.wave_energy_fraction)
    log.info(
        "    wave decomposition: %d components in [%.2f, %.2f] rad/s, "
        "eta_rec NRMSE (true) %.2e",
        len(data.wave_comp),
        data.wave_comp["w"].min(),
        data.wave_comp["w"].max(),
        err,
    )

    # nonlinear FK / hydrostatic forces from the CFD motion (same names as models)
    if data.has_body:
        data.compute_nonlinear_forces(
            hydro_sphere, n_wave_components=config.n_wave_components
        )

    data.save(out_path)
    return data


def make_plots(data: list, plots_dir: Path, variable: list):
    """Every standard plot, then one time series per case and "variable"
    entry. Each plot function's figures are saved by it, then closed; a
    failing plot is logged and the others go on."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for plot_name, fn in STANDARD_PLOTS.items():
        objs = data
        if plot_name in BODY_PLOTS:
            objs = [o for o in data if o.has_body]
            if len(objs) < len(data):
                log.info(
                    "    '%s' needs body motion/forces: skipped for wave-only case(s) %s",
                    plot_name,
                    [o.label for o in data if not o.has_body],
                )
            if not objs:
                continue
        jobs.append((plot_name, lambda fn=fn, objs=objs: fn(objs, save_path=plots_dir, name=None)))
    # variable: one plot per case and entry, named {label}_{tag}; a sub-list
    # overlays its columns on one figure
    for obj in data:
        for cols, tag in DataHandle.variable_entries(variable):
            jobs.append((
                f"variable {obj.label} {tag}",
                lambda obj=obj, cols=cols, tag=tag: DataHandle.plot_line(
                    [obj],
                    y=cols[0] if len(cols) == 1 else cols,
                    ylabel=cols[0] if len(cols) == 1 else "Value",
                    title=f"{obj.label} — {' vs '.join(cols)}",
                    save_path=plots_dir,
                    name=obj.label,
                    suffix=tag,
                ),
            ))
    for what, job in jobs:
        log.info("  Plotting: %s", what)
        try:
            job()
        except Exception as e:
            log.error("  plot failed [%s]: %s", what, e)
        finally:
            plt.close("all")


def reopen_saved_figures(plots_dir: Path):
    """Load and display every figure previously pickled into plots_dir."""
    pkl_files = sorted(plots_dir.glob("*.pkl")) if plots_dir.is_dir() else []
    if not pkl_files:
        log.warning("No saved figures (.pkl) found in %s", plots_dir)
        return

    for pkl_path in pkl_files:
        log.info("Reopening %s", pkl_path.name)
        Plotter.load_figure(pkl_path)

    plt.show()


# %% MAIN


def main():

    # setting up
    args = parse_args()

    config_path = INPUT_DIR / "handle_case" / args.case
    if not config_path.exists():
        log.error("Could not find config file: %s", config_path)
        return

    config = load_config(config_path)
    log.info(
        "Loaded config from %s (%d cases, variable=%s)",
        config_path,
        len(config.cases),
        config.variable,
    )

    run_dir = DATA_DIR / "handled" / config_path.stem
    data_dir = run_dir / "data"
    plots_dir = run_dir / "plots"

    # set up log file BEFORE option menu so every path is captured
    is_new = not run_dir.exists()
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    # clear any FileHandlers left over from a previous run in the same session
    _root = logging.getLogger()
    for _h in _root.handlers[:]:
        if isinstance(_h, logging.FileHandler):
            _h.close()
            _root.removeHandler(_h)
    _fh = logging.FileHandler(log_path, mode="a")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _root.addHandler(_fh)
    log.info("=== run_handle_data ===")
    log.info(
        "Config: %s  (%d case(s))",
        config_path.stem,
        len(config.cases),
    )

    do_process = True
    if not is_new:
        answer = input(
            f"Output folder '{run_dir}' already exists. Choose an option:\n"
            "  [1] erase and redo all (reprocess + replot)\n"
            "  [2] stop, do nothing\n"
            "  [3] load saved figures\n"
            "  [4] remake figures only (reuse existing processed data)\n"
            "> "
        ).strip()
        log.info("User option: %s", answer)
        if answer == "1":
            # close the log FileHandler before deleting — it holds run.log open
            _fh.close()
            logging.getLogger().removeHandler(_fh)
            if not rmtree_retry(run_dir):
                return
            run_dir.mkdir(parents=True, exist_ok=True)
            # reopen log file in the fresh folder
            _fh = logging.FileHandler(log_path, mode="w")
            _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(_fh)
            log.info("=== run_handle_data ===")
            log.info(
                "Config: %s  (%d case(s))",
                config_path.stem,
                len(config.cases),
            )
        elif answer == "3":
            reopen_saved_figures(plots_dir)
            return
        elif answer == "4":
            do_process = False
        else:
            log.info("Stopped, nothing changed.")
            return

    # keep a copy of the exact config used
    shutil.copy2(config_path, run_dir / config_path.name)

    # process
    if do_process:
        data_dir.mkdir(parents=True, exist_ok=True)

        if config.hydro_sphere_pkl is None:
            log.error(
                "Config must have 'hydro_sphere_pkl' field pointing to a HydroSphere .pkl file."
            )
            return
        import pickle

        pkl_name = config.hydro_sphere_pkl
        pkl_path = MODEL_DIR / "bem" / pkl_name / f"{pkl_name}.pkl"
        if not pkl_path.exists():
            log.error("HydroSphere pkl not found: %s", pkl_path)
            return
        with open(pkl_path, "rb") as f:
            hydro_sphere = pickle.load(f)
        log.info("Loaded HydroSphere from %s (r=%.1f)", pkl_path.name, hydro_sphere.r)
        in_path = DATA_DIR / "cfd"

        data = []
        results = []
        for case in config.cases:
            try:
                log.info(
                    "  Processing T=%.1f H=%.1f d=%s k=%s%s",
                    case["T"],
                    case["H"],
                    case["damping"],
                    case["stiffness"],
                    f" tag={case['tag']}" if case.get("tag") else "",
                )
                obj = process_case(case, config, hydro_sphere, in_path, data_dir)
                log.info("    saved: %s", obj.label)
                data.append(obj)
                results.append((case, "ok"))
            except Exception as e:
                log.error("  FAILED T=%.1f H=%.1f: %s", case["T"], case["H"], e)
                results.append((case, f"failed: {e}"))

        n_ok = sum(status == "ok" for _, status in results)
        log.info("Processed: %d/%d cases succeeded", n_ok, len(results))
        for case, status in results:
            if status != "ok":
                log.warning("  %s -> %s", case, status)
    else:
        try:
            data = DataHandle.load_case_in(
                data_dir, json_path=run_dir / config_path.name
            )
        except (FileNotFoundError, ValueError) as e:
            log.error("Could not reuse existing data: %s", e)
            return
        log.info("Reusing %d already-processed case(s) from %s", len(data), data_dir)

    if not data:
        log.error("No cases available to plot.")
        return

    # plot (a new plot execution erases the previous one)
    log.info("Plotting %d case(s)", len(data))
    if not rmtree_retry(plots_dir):
        return
    make_plots(data, plots_dir, config.variable)
    log.info("Done.")


if __name__ == "__main__":
    main()
