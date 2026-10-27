import argparse
import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tqdm import tqdm

from source.config import DATA_DIR, INPUT_DIR, MODEL_DIR, OUT_DIR
from source.classes.DataHandle import DataHandle
from source.classes.Model import Model
from source.classes.SimRun import SimRun, get_solver
from source.classes.Wave import Wave

"""
# -------------------------------------------------------------------------
# Name:            run_validate.py
# Description:     Run models against CFD reference data or a synthetic
#                  wave and save the simulated timeseries.
#                  No metrics and no plots here -- both are done by
#                  run_metric.py on this script's output folder.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    06/2026
# Project:         wec_modeling_benchmark
#
# Inputs:
# - [run.json]: runs config solver, model and cases
#               (plot_options, if present, is ignored -- see run_metric.py)
#
# Outputs (in out/validated_case/<config_name>/):
# - [<config_name>.json]: copy of the config used, for traceability
#                         and read back by run_metric.py.
# - [run.log]: this run's log.
# - [models/<model_name>/model.json]: copy of each model definition used.
# - [data/<group>_<model>.csv]: simulation timeseries, incl. timing columns
#       sim_time   : wall-clock integration time [s] (constant column)
#       time_ratio : simulated physical time / sim_time (constant column)
# - [wave/<group>_wave_ts.csv, _wave_recon.csv, _wave_param.json]:
#       synthetic waves only -- t/eta/eta_rec, components A/w/k/phi and
#       generation parameters (CFD wave components live with the handled case)
#
# Dependencies:
# - [HydroSphere.pkl]: object mentionned in the config file
# - [Model.py]: Class
# - [DataHandle.py]: Class
# - [SimRun.py]: Class
# - [Wave.py]: Class
# -------------------------------------------------------------------------
"""

# %% PRELIMINARIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# %% FUNCTION AND CLASSES
# NOTE: run_metric.py rebuilds the CSV names with its own copy of safe_name /
# run_label and the group naming of resolve_wave_sources -- keep them in sync.


def safe_name(text: str) -> str:
    return re.sub(r"[^\w\-]+", "_", text).strip("_")


def run_label(model_entry: dict, solver_entry: dict) -> str:
    """'<model> | <method> dt=<dt>' + any interpolation flag set to false
    (e.g. ' fe=off'), so solvers differing only by interpolation get distinct
    labels and CSV names."""
    label = f"{model_entry['name']} | {solver_entry['method']} dt={solver_entry['dt']}"
    off = sorted(k for k, v in solver_entry.get("interpolation", {}).items() if v is False)
    if off:
        label += " " + " ".join(f"{k}=off" for k in off)
    return label


@dataclass
class ValidateConfig:
    models: list
    wave_sources: list
    solvers: list
    eta_inputs: list
    simulation: list
    plot_options: dict


def load_config(config_path: Path) -> ValidateConfig:
    with open(config_path) as f:
        raw = json.load(f)
    return ValidateConfig(
        models=raw["models"],
        wave_sources=raw["wave_sources"],
        solvers=raw["solvers"],
        eta_inputs=raw.get("eta_inputs", [{"type": "true"}]),
        simulation=raw.get("simulation", [{"type": "closed_loop"}]),
        plot_options=raw.get("plot_options", {}),
    )


def parse_args():
    p = argparse.ArgumentParser(description="Simulate models on validation cases.")
    p.add_argument(
        "--case",
        type=Path,
        default="run.json",
        help="Filename inside inputs/validate_case/ (default: %(default)s)",
    )
    return p.parse_args()


def check_v1_support(config: ValidateConfig) -> bool:
    ok_eta = [e for e in config.eta_inputs if e.get("type") == "true"]
    ok_sim = [s for s in config.simulation if s.get("type") == "closed_loop"]
    for e in config.eta_inputs:
        if e.get("type") != "true":
            log.warning("eta_input '%s' not implemented yet, skipping", e.get("type"))
    for s in config.simulation:
        if s.get("type") != "closed_loop":
            log.warning(
                "simulation type '%s' not implemented yet, skipping", s.get("type")
            )
    if not ok_eta or not ok_sim:
        log.error("No supported eta_input/simulation combination.")
        return False
    return True


def load_model_entry(name: str):
    """
    Load model definition and HydroSphere from models/<name>/model.json.
    HydroSphere pkl is looked up at models/<hydro_sphere_pkl>.pkl (shared,
    not duplicated into each model folder).
    """
    model_path = MODEL_DIR / name / "model.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model definition not found: {model_path}")
    with open(model_path) as f:
        model_def = json.load(f)

    hs = None
    pkl_name = model_def.get("body", {}).get("hydro_sphere_pkl")
    if pkl_name:
        import pickle

        pkl_path = MODEL_DIR / "bem" / pkl_name / f"{pkl_name}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"HydroSphere pkl not found: {pkl_path}")
        with open(pkl_path, "rb") as f:
            hs = pickle.load(f)

    return model_def, hs


def resolve_wave_sources(wave_sources: list) -> list:
    """Turn each wave_source entry into one or more run dicts:
    {group, eta_t, eta_values, pto, reference (DataHandle or None)}."""
    runs = []
    for ws in wave_sources:
        kind = ws.get("type")

        if kind == "cfd_case":
            case_name = ws["case_name"]
            for key in ("n_wave_components", "wave_energy_fraction"):
                if key in ws:
                    log.warning(
                        "cfd_case '%s': '%s' is ignored here -- the wave decomposition "
                        "is fixed when the case is handled, and the number of FK "
                        "components is force_terms.n_wave_components in model.json.",
                        case_name,
                        key,
                    )
            case_root = DATA_DIR / "handled" / case_name
            try:
                refs = DataHandle.load_case_in(
                    case_root / "data",
                    json_path=case_root / f"{case_name}.json",
                )
            except (FileNotFoundError, ValueError) as e:
                log.error("Could not load cfd_case '%s': %s", case_name, e)
                continue
            for ref in refs:
                eta_t = ref.dataset["t"].to_numpy()
                eta_values = ref.dataset["eta"].to_numpy()
                runs.append(
                    {
                        "group": ref.label,  # Hs2p0_Te5p0_d... — no case_name prefix
                        "eta_t": eta_t,
                        "eta_values": eta_values,
                        "wave_components": ref.wave_components(),
                        "pto": None,  # PTO is a model term ("pto")
                        "reference": ref,
                        "wave": None,
                    }
                )

        elif kind == "synthetic":
            if "pto" in ws:
                log.warning(
                    "Synthetic wave source 'pto' is ignored -- the PTO is now a model "
                    'term: "pto": {"stiffness": ..., "damping": ...} in model.json'
                )
            wave = Wave(
                type=ws["wave_type"],
                T=ws.get("T"),
                H=ws.get("H"),
                gamma=ws.get("gamma"),
                t_end=ws["duration"],
                dt=ws["dt"],
                dw=ws.get("dw", Wave.DEFAULT_DW),
                w_end=ws.get("w_end", Wave.DEFAULT_W_END),
                energy_fraction=ws.get(
                    "wave_energy_fraction", Wave.DEFAULT_ENERGY_FRACTION
                ),
            )
            runs.append(
                {
                    "group": f"synthetic {ws['wave_type']} T={ws.get('T')} H={ws.get('H')}",
                    "eta_t": wave.t,
                    "eta_values": np.asarray(wave.eta, dtype=float),
                    "wave_components": wave.component_tuples(),
                    "pto": None,
                    "reference": None,
                    "wave": wave,
                }
            )

        else:
            log.warning("Unknown wave_source type '%s', skipping", kind)

    return runs


def check_dt_mismatch(runs: list, solvers: list) -> bool:
    """Warn when a solver dt differs from the CFD reference dt.
    Ask to continue for each unique mismatched pair; return False to abort."""
    warned = set()
    for run in runs:
        if run["reference"] is None:
            continue
        t = run["reference"].dataset["t"].to_numpy()
        cfd_dt = float(np.round(np.median(np.diff(t)), 8))
        for s in solvers:
            solver_dt = s["dt"]
            pair = (round(cfd_dt, 8), round(solver_dt, 8))
            if pair not in warned and not np.isclose(cfd_dt, solver_dt, rtol=0.01):
                warned.add(pair)
                ans = (
                    input(
                        f"\nWarning: solver dt={solver_dt}s differs from CFD "
                        f"dt≈{cfd_dt}s. Metrics will need resampling. Continue? [y/N] "
                    )
                    .strip()
                    .lower()
                )
                if ans != "y":
                    return False
    return True


# %% MAIN


def main():
    args = parse_args()
    config_path = INPUT_DIR / "validate_case" / args.case
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        return

    config = load_config(config_path)
    if not check_v1_support(config):
        return

    log.info(
        "Loaded config from %s (%d model(s), %d wave source(s), %d solver(s))",
        config_path,
        len(config.models),
        len(config.wave_sources),
        len(config.solvers),
    )
    if config.plot_options:
        log.info("plot_options in the validate config are ignored -- use run_metric.py")

    run_dir = OUT_DIR / "validated_case" / config_path.stem
    data_dir = run_dir / "data"

    # existing output handling
    if run_dir.exists():
        answer = input(
            f"Output folder '{run_dir}' already exists. Choose an option:\n"
            "  [1] erase and redo all (also erases its metric results and plots)\n"
            "  [2] stop, do nothing\n"
            "> "
        ).strip()

        if answer == "1":
            for attempt in range(5):
                try:
                    shutil.rmtree(run_dir)
                    log.info("Erased %s", run_dir)
                    break
                except PermissionError as e:
                    if attempt < 4:
                        log.warning(
                            "Folder locked (OneDrive sync?), retrying in 2s... (%d/5)",
                            attempt + 1,
                        )
                        import time

                        time.sleep(2)
                    else:
                        log.error("Could not erase folder after 5 attempts: %s", e)
                        log.error("Try pausing OneDrive sync and re-running.")
                        return
        else:
            log.info("Stopped, nothing changed.")
            return

    run_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)

    log_path = run_dir / "run.log"
    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    log.info("Logging to %s", log_path)

    # resolve inputs
    runs = resolve_wave_sources(config.wave_sources)
    if not runs:
        log.error("No usable wave sources.")
        return

    if not check_dt_mismatch(runs, config.solvers):
        return

    # save synthetic waves (CFD wave data already lives with the handled case)
    for run in runs:
        if run.get("wave") is not None:
            run["wave"].save(run_dir / "wave", name=safe_name(run["group"]))
            log.info(
                "Saved synthetic wave '%s': %d components, eta_rec NRMSE (true) %.2e",
                run["group"],
                len(run["wave"].comp),
                run["wave"].reconstruction_nrmse(),
            )

    model_entries = {}  # name -> (model_def, hs)
    for m in config.models:
        name = m["name"]
        try:
            model_entries[name] = load_model_entry(name)
        except (FileNotFoundError, Exception) as e:
            log.error("Could not load model '%s': %s", name, e)

    if not model_entries:
        log.error("No usable model definitions.")
        return

    # trace: copy of each model definition used by this run
    for name in model_entries:
        dst = run_dir / "models" / name / "model.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(MODEL_DIR / name / "model.json", dst)
    log.info("Model definitions copied to %s", run_dir / "models")

    # compute conservative time margins across all models
    t_warmup, t_causal = 0.0, 0.0
    for name, (md, hs) in model_entries.items():
        if hs is not None:
            tw, tc = Model.compute_time_margins(md, hs)
            t_warmup = max(t_warmup, tw)
            t_causal = max(t_causal, tc)
    log.info("Time margins: t_warmup=%.1fs  t_causal=%.1fs", t_warmup, t_causal)
    combos = [
        (m, run, s)
        for m in config.models
        if m["name"] in model_entries
        for run in runs
        for s in config.solvers
    ]

    n_failed = 0

    pbar = tqdm(combos, unit="run", miniters=1, dynamic_ncols=True)
    for model_entry, run, solver_entry in pbar:
        label = run_label(model_entry, solver_entry)
        pbar.set_description(
            f"{model_entry['name'][:20]} | {solver_entry['method']} dt={solver_entry['dt']}"
        )

        model_def, hs = model_entries[model_entry["name"]]
        try:
            model = Model.from_config(
                model_def,
                hs,
                run["eta_t"],
                run["eta_values"],
                wave_components=run.get("wave_components"),
                pto=run["pto"],
                interpolation=solver_entry.get("interpolation", {}),
                reference=run["reference"],
            )
            # initial state: CFD state at t0 for CFD cases (mitigates the start
            # transient), at rest for synthetic waves (radiation states at 0)
            x0 = xdot0 = 0.0
            if run["reference"] is not None:
                x0 = float(run["reference"].dataset["x"].iloc[0])
                xdot0 = float(run["reference"].dataset["xdot"].iloc[0])
            result = SimRun.simulate(
                model,
                get_solver(solver_entry["method"]),
                t0=float(run["eta_t"][0]),
                t_end=float(run["eta_t"][-1]),
                dt=solver_entry["dt"],
                eta_t=run["eta_t"],
                eta_values=run["eta_values"],
                x0=x0,
                xdot0=xdot0,
                label=label,
            )
            # clip to physically valid window (excitation + radiation margins)
            if t_warmup > 0 or t_causal > 0:
                result = result.clip(t_warmup=t_warmup, t_causal=t_causal)

            # timing metric -- computed here, stored as constant CSV columns
            phys_s = float(run["eta_t"][-1]) - float(run["eta_t"][0])
            result.dataset["sim_time"] = result.sim_time
            result.dataset["time_ratio"] = phys_s / result.sim_time

            tqdm.write(
                f"  {label[:50]} | {run['group'][:40]}"
                f"  [{result.sim_time:.2f}s wall, {phys_s / result.sim_time:.0f}x real-time]"
            )
            result.save(data_dir, name=safe_name(run["group"]), suffix=safe_name(label))

        except Exception as e:
            n_failed += 1
            tqdm.write(f"  FAILED: {label} -- {e}")
            log.error("Run failed [%s]: %s", label, e)

    log.info("Simulated: %d/%d succeeded", len(combos) - n_failed, len(combos))

    if n_failed == len(combos):
        log.error("No successful simulations.")
        return

    log.info(
        'Done. For metrics and plots: run_metric.py with "validated_case": "%s"',
        config_path.stem,
    )


if __name__ == "__main__":
    main()
