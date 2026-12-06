import argparse
import json
import logging
import pickle
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt

# all figures are kept open on purpose (shown together at the end)
plt.rcParams["figure.max_open_warning"] = 0
import pandas as pd

from source.config import DATA_DIR, INPUT_DIR, MODEL_DIR, OUT_DIR
from source.classes.DataHandle import DataHandle
from source.classes.Metric import Metric
from source.classes.Model import Model
from source.classes.Plotter import Plotter
from source.classes.SimRun import SimRun
from source.function.fs_utils import rmtree_writable
from source.function.name_utils import check_unique, legacy_safe_name, safe_name
from source.function.sea_state_utils import waveJ

"""
# -------------------------------------------------------------------------
# Name:            run_metric.py
# Description:     Compute metrics and make all plots (timeseries + metric)
#                  from a finished run_validate.py output folder.
#                  No simulation is run here: the SimRun CSVs are reloaded
#                  and all metrics are always computed.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    10/2026
# Project:         wec_modeling_benchmark
#
# Inputs:
# - [inputs/metric_case/<name>.json]:
#       validated_case : name of the run_validate config (= output folder)
#       reference      : "cfd" (default) -- the CFD case is the reference, or
#                        {"model": "<model name>", "solver": "<method> <dt> <interp>"}
#                        (solver as in the run label, e.g. "RK4 0.05 linlinlin";
#                        interp = restoring, excitation, cfd as lin/cub/nul)
#                        -- that model's simulation is the reference (the
#                        solver is needed only if the case has several).
#                        Metrics only; plots always show CFD + all models.
#       plot_options   : timeseries plots ("states", "forces", "variable")
#                        and metric plots ("metrics")
# - [out/validated_case/<validated_case>/<validated_case>.json]:
#       copy of the run_validate config (models, wave sources, solvers)
# - [out/validated_case/<validated_case>/data/*.csv]: SimRun timeseries
#
# Outputs (in out/validated_case/<validated_case>/):
# - [<name>.json]: copy of the metric config used.
# - [metric.log]: this script's log (appended).
# - [metric/]: scalar_*, cross_corr_*, inst_phase_* and model_stats CSVs.
# - [plots/]: plot images (.png) and pickles for active reload (.pkl).
#
# Dependencies:
# - [Metric.py], [SimRun.py], [DataHandle.py], [Plotter.py]: Classes
# -------------------------------------------------------------------------
"""

# %% PRELIMINARIES

from source.function.log_utils import setup_logging  # noqa: E402

setup_logging()  # before any capytaine import, see log_utils
log = logging.getLogger(__name__)

PLOT_DISPATCH = {
    "states": SimRun.plot_states,
    "forces": SimRun.plot_forces,
    "variable": DataHandle.plot_variable,
}
METRIC_PLOT_DISPATCH = Metric.PLOT_DISPATCH

# %% FUNCTION AND CLASSES


# %% VALIDATED CASE (read back what run_validate produced)
# group names and run labels must match the ones run_validate used to name
# its CSVs: <safe_name(csv_prefix)>_<safe_name(run_label)>.csv


def synthetic_group(ws: dict) -> str:
    """Group name of a synthetic wave: synthetic_<wave_type>_Hs<H>_Te<T>,
    e.g. synthetic_irr_Hs2p0_Te7p0 (for a regular wave Hs/Te are its H/T)."""

    def _f(v):
        return f"{float(v):.1f}".replace(".", "p")

    return f"synthetic_{ws['wave_type']}_Hs{_f(ws['H'])}_Te{_f(ws['T'])}"


def csv_prefix(group: str, synthetic: bool, model_def: dict) -> str:
    """File name prefix of a simulation CSV: the group name, plus for a
    synthetic wave the model's PTO gains (_d<damping>_k<stiffness>), as in
    the CFD case labels; "pto": null (no PTO) gives _d0_k0. A CFD group name
    already holds the case gains."""
    if not synthetic:
        return group
    pto = model_def["force_terms"]["pto"]
    d, k = (0, 0) if pto is None else (pto["damping"], pto["stiffness"])
    return f"{group}_d{int(d)}_k{int(k)}"


INTERP_CODE = {"linear": "lin", "cubic": "cub", None: "nul"}


def run_label(model_entry: dict, solver_entry: dict) -> str:
    """'<model> | <method> <dt> <interp>', interp = the three interpolation
    options in the order restoring, excitation, cfd, as lin/cub/nul
    (e.g. 'lin | RK4 0.05 linlinlin', 'nlfk | RK4 0.1 lincubnul'), so solvers
    differing only by interpolation get distinct labels and CSV names."""
    it = solver_entry["interpolation"]
    code = "".join(INTERP_CODE[it[k]] for k in ("restoring", "excitation", "cfd"))
    return (
        f"{model_entry['name']} | {solver_entry['method']} {solver_entry['dt']} {code}"
    )


@dataclass
class ValidatedCase:
    """The parts of the run_validate config copy that run_metric needs."""

    models: list
    wave_sources: list
    solvers: list


def load_validated_case(config_path: Path) -> ValidatedCase:
    with open(config_path) as f:
        raw = json.load(f)
    return ValidatedCase(
        models=raw["models"],
        wave_sources=raw["wave_sources"],
        solvers=raw["solvers"],
    )


def load_model_entry(name: str, run_dir: Path):
    """Load model definition and HydroSphere (models/bem/<pkl>/<pkl>.pkl).
    The definition is the copy saved by run_validate (<run_dir>/models/<name>/
    model.json), i.e. the one actually simulated, even if source/models/ was
    edited since. Falls back to source/models/ for outputs without that copy."""
    model_path = run_dir / "models" / name / "model.json"
    if not model_path.is_file():
        model_path = MODEL_DIR / name / "model.json"
        log.warning(
            "No saved copy of model '%s' in %s, using %s", name, run_dir, model_path
        )
    if not model_path.is_file():
        raise FileNotFoundError(f"Model definition not found: {model_path}")
    with open(model_path) as f:
        model_def = json.load(f)

    hs = None
    pkl_name = model_def.get("body", {}).get("hydro_sphere_pkl")
    if pkl_name:
        pkl_path = MODEL_DIR / "bem" / pkl_name / f"{pkl_name}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"HydroSphere pkl not found: {pkl_path}")
        with open(pkl_path, "rb") as f:
            hs = pickle.load(f)

    return model_def, hs


def resolve_groups(wave_sources: list) -> list:
    """
    One {group, reference} dict per wave case, named as in run_validate.
    Only the CFD reference is needed here -- synthetic waves are not
    regenerated (their simulated eta is already in the CSV).
    """
    runs = []
    for ws in wave_sources:
        kind = ws.get("type")

        if kind == "cfd_case":
            case_name = ws["case_name"]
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
                runs.append({"group": ref.label, "reference": ref})

        elif kind == "synthetic":
            T, H = ws.get("T"), ws.get("H")
            runs.append(
                {
                    "group": synthetic_group(ws),
                    "reference": None,
                    # needed when a model is used as the metric reference
                    "pto": ws.get("pto"),
                    "wave_info": {
                        "Te": T,
                        "Hs": H,
                        "J": waveJ(T, H, ws["wave_type"]) if T and H else None,
                    },
                }
            )

        else:
            log.warning("Unknown wave_source type '%s', skipping", kind)

    check_unique([r["group"] for r in runs], "wave case name")
    return runs


# %% METRIC CONFIG


@dataclass
class MetricConfig:
    validated_case: str
    plot_options: dict
    reference: object = "cfd"


def load_config(config_path: Path) -> MetricConfig:
    """Read and check the metric config: every key required, no unknown key."""
    with open(config_path) as f:
        raw = json.load(f)
    expected = {"validated_case", "plot_options", "reference"}
    plots = set(PLOT_DISPATCH) | set(METRIC_PLOT_DISPATCH)
    for entry, keys, where in (
        (raw, expected, "metric config"),
        (raw.get("plot_options", {}), plots, "plot_options"),
    ):
        unknown, missing = set(entry) - keys, keys - set(entry)
        if unknown or missing:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown) or 'none'}, missing "
                f"key(s) {sorted(missing) or 'none'}. Expected: {sorted(keys)}"
            )
    return MetricConfig(
        validated_case=raw["validated_case"],
        plot_options=raw["plot_options"],
        reference=raw["reference"],
    )


# %% METRIC REFERENCE


class ModelReference:
    """
    A model simulation used as the metric reference. Provides what Metric
    reads from a reference: dataset, label, damping, stiffness, wave_params.
    """

    def __init__(self, simrun, damping, stiffness, wave_info):
        self.dataset = simrun.dataset
        self.label = simrun.label
        self.damping = damping
        self.stiffness = stiffness
        wi = wave_info or {}
        self.wave_params = pd.DataFrame(
            {"Te": [wi.get("Te")], "Hs": [wi.get("Hs")], "J": [wi.get("J")]}
        )


def reference_groups(groups: dict, runs: list, ref_spec, vconfig) -> tuple:
    """
    Groups used for the metrics. ref_spec "cfd": groups unchanged (CFD
    reference, groups without CFD are skipped by Metric). ref_spec
    {"model": ..., "solver": ...}: in every group, that model's simulation
    becomes the reference and is removed from the compared models.
    Returns (metric_groups, reference_label).
    """
    if ref_spec == "cfd":
        wave_only = sorted(
            r["group"]
            for r in runs
            if r["reference"] is not None and not r["reference"].has_body
        )
        if wave_only:
            raise ValueError(
                f'reference "cfd" needs body motion: wave-only case(s) {wave_only} '
                '-- use a model reference {"model": ..., "solver": ...}'
            )
        return groups, "cfd"
    if not isinstance(ref_spec, dict) or set(ref_spec) != {"model", "solver"}:
        raise ValueError(
            'reference must be "cfd" or {"model": "<name>", "solver": '
            '"<method> <dt> <interp>"}'
        )

    name = ref_spec["model"]
    entries = [m for m in vconfig.models if m["name"] == name]
    if not entries:
        raise ValueError(f"Reference model '{name}' is not in the validated case")
    labels = [run_label(entries[0], s) for s in vconfig.solvers]
    ref_label = f"{name} | {ref_spec['solver']}"
    if ref_label not in labels:
        raise ValueError(
            f"Reference '{ref_label}' not found. Available solvers: "
            f"{[l.split(' | ', 1)[1] for l in labels]}"
        )

    info = {r["group"]: r for r in runs}
    metric_groups = {}
    for group, g in groups.items():
        sr = next((m for m in g["models"] if m.label == ref_label), None)
        if sr is None:
            log.warning(
                "Reference '%s' not simulated for '%s' -- skipped", ref_label, group
            )
            continue
        cfd = g["reference"]
        if cfd is not None:  # CFD case: PTO and wave parameters from the case
            damping, stiffness = cfd.damping, cfd.stiffness
            wp = cfd.wave_params
            wave_info = {
                "Te": float(wp.Te.iloc[0]),
                "Hs": float(wp.Hs.iloc[0]),
                "J": float(wp.J.iloc[0]) if "J" in wp.columns else None,
            }
        else:  # synthetic: from the wave source
            pto = info.get(group, {}).get("pto") or {}
            damping, stiffness = pto.get("damping", 0.0), pto.get("stiffness", 0.0)
            wave_info = info.get(group, {}).get("wave_info")
        metric_groups[group] = {
            "reference": ModelReference(sr, damping, stiffness, wave_info),
            "models": [m for m in g["models"] if m.label != ref_label],
        }
    return metric_groups, ref_label


def parse_args():
    p = argparse.ArgumentParser(description="Metrics and plots of a validated case.")
    p.add_argument(
        "--case",
        type=Path,
        default="metric.json",
        help="Filename inside inputs/metric_case/ (default: %(default)s)",
    )
    return p.parse_args()


def rmtree_retry(path: Path) -> bool:
    """Erase a folder, retrying when it is locked (OneDrive sync)."""
    if not path.exists():
        return True
    for attempt in range(5):
        try:
            rmtree_writable(path)
            log.info("Erased %s", path)
            return True
        except PermissionError as e:
            if attempt < 4:
                log.warning(
                    "Folder locked (OneDrive sync?), retrying in 2s... (%d/5)",
                    attempt + 1,
                )
                time.sleep(2)
            else:
                log.error("Could not erase %s after 5 attempts: %s", path, e)
                log.error("Try pausing OneDrive sync and re-running.")
    return False


def reopen_saved_figures(plots_dir: Path) -> list:
    """Reload all saved figure PKLs. Caller is responsible for plt.show()."""
    pkls = sorted(plots_dir.glob("*.pkl")) if plots_dir.is_dir() else []
    if not pkls:
        log.warning("No saved figures found in %s", plots_dir)
        return []
    figs = []
    for p in pkls:
        log.info("Reopening %s", p.name)
        figs.append(Plotter.load_figure(p))
    return figs


def load_existing_simruns(
    data_dir: Path, run_dir: Path, config: ValidatedCase, runs: list
) -> dict:
    """Reload the SimRun CSVs saved by run_validate.
    Returns {group: {"reference": DataHandle | None, "models": [SimRun]}}."""
    groups = {}
    for m in config.models:
        try:
            model_def, _ = load_model_entry(m["name"], run_dir)
        except Exception as e:
            log.error("Could not load model '%s': %s", m["name"], e)
            continue
        for run in runs:
            prefix = csv_prefix(run["group"], run["reference"] is None, model_def)
            for s in config.solvers:
                label = run_label(m, s)
                csv = data_dir / f"{safe_name(prefix)}_{safe_name(label)}.csv"
                # outputs saved before 12/2026: "." -> "_" rule, and CFD
                # group names with Hs and Te at 1 decimal
                prefixes = [prefix]
                if run["reference"] is not None:
                    prefixes.append(run["reference"].legacy_label)
                candidates = [csv] + [
                    data_dir / f"{rule(p)}_{rule(label)}.csv"
                    for p in prefixes
                    for rule in (safe_name, legacy_safe_name)
                ]
                csv = next((c for c in candidates if c.exists()), csv)
                if csv.exists():
                    result = SimRun.load(csv, label=label)
                    g = groups.setdefault(
                        run["group"], {"reference": run["reference"], "models": []}
                    )
                    g["models"].append(result)
                else:
                    log.warning("CSV not found, skipping: %s", csv.name)
    return groups


def compute_time_margins(config: ValidatedCase, run_dir: Path) -> tuple:
    """Same conservative margins as run_validate (max across all models)."""
    t_warmup, t_causal = 0.0, 0.0
    for m in config.models:
        try:
            md, hs = load_model_entry(m["name"], run_dir)
        except Exception as e:
            log.error("Could not load model '%s': %s", m["name"], e)
            continue
        if hs is not None:
            tw, tc = Model.compute_time_margins(md, hs)
            t_warmup = max(t_warmup, tw)
            t_causal = max(t_causal, tc)
    return t_warmup, t_causal


# %% PLOTTING


class _Labelled:
    """Display wrapper: same dataset, different legend label (CFD reference)."""

    def __init__(self, obj, label):
        self.dataset = obj.dataset
        self.label = label


def _plot_objects(info: dict, ref_label: str) -> list:
    """
    Objects for the timeseries plots with legend labels showing the metric
    reference: 'ref - cfd' (CFD reference) or 'ref - <model label>' (model
    reference, the CFD then shown as 'cfd').
    """
    objs = []
    # CFD shown when it has body motion (not for wave-only cases, e.g. empty basin)
    if info["reference"] is not None and info["reference"].has_body:
        objs.append(
            _Labelled(info["reference"], "ref - cfd" if ref_label == "cfd" else "cfd")
        )
    for m in info["models"]:
        if ref_label != "cfd" and m.label == ref_label:
            objs.insert(
                1 if objs else 0, SimRun(m.dataset, f"ref - {m.label}", m.sim_time)
            )
        else:
            objs.append(m)
    return objs


def run_plots(
    groups: dict,
    plots_dir: Path,
    plot_options: dict,
    metric_results: dict,
    ref_label: str = "cfd",
):
    plots_dir.mkdir(parents=True, exist_ok=True)

    # build unique short save names per group
    used, group_names = {}, {}
    for group in groups:
        base = safe_name(group)[:50]
        n = used.get(base, 0)
        used[base] = n + 1
        group_names[group] = base if n == 0 else f"{base}_{n}"

    # per-group timeseries plots (states, forces, variable)
    for group, info in groups.items():
        objs = _plot_objects(info, ref_label)
        sname = group_names[group]
        for plot_name, active in plot_options.items():
            if isinstance(active, bool) and not active:
                continue
            if plot_name in METRIC_PLOT_DISPATCH:
                continue
            if plot_name not in PLOT_DISPATCH:
                log.warning(
                    "plot_option '%s' not in PLOT_DISPATCH, skipping", plot_name
                )
                continue
            log.info("  plot [%s]: %s", sname, plot_name)
            try:
                fn = PLOT_DISPATCH[plot_name]
                if plot_name == "states":
                    # x figure with the identified peaks of the metric
                    peaks = metric_results.get(group, {}).get("peaks")
                    fn(objs, save_path=plots_dir, name=sname, peaks=peaks)
                elif isinstance(active, bool):
                    fn(objs, save_path=plots_dir, name=sname)
                else:
                    fn(objs, active, save_path=plots_dir, name=sname)
            except Exception as e:
                log.error("  plot failed [%s / %s]: %s", sname, plot_name, e)

    # metric plots (once, after all groups)
    for plot_name, active in plot_options.items():
        if isinstance(active, bool) and not active:
            continue
        if plot_name not in METRIC_PLOT_DISPATCH:
            continue
        log.info("  metric plot: %s", plot_name)
        try:
            METRIC_PLOT_DISPATCH[plot_name](metric_results, plots_dir, active)
        except Exception as e:
            log.error("  metric plot failed [%s]: %s", plot_name, e)


# %% MAIN


def main():
    args = parse_args()
    config_path = INPUT_DIR / "metric_case" / args.case
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        return
    config = load_config(config_path)

    run_dir = OUT_DIR / "validated_case" / config.validated_case
    validate_cfg_path = run_dir / f"{config.validated_case}.json"
    data_dir = run_dir / "data"
    metric_dir = run_dir / "metric"
    plots_dir = run_dir / "plots"

    if not validate_cfg_path.is_file():
        log.error(
            "No validated case at %s -- run run_validate.py first.", validate_cfg_path
        )
        return
    if config_path.name == validate_cfg_path.name:
        log.error(
            "Metric config '%s' has the same name as the validate config it would be "
            "copied next to. Rename the metric config.",
            config_path.name,
        )
        return

    fh = logging.FileHandler(run_dir / "metric.log", mode="a")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    log.info(
        "=== run_metric ===  config='%s'  validated_case='%s'",
        config_path.name,
        config.validated_case,
    )

    # existing output handling
    if metric_dir.exists() or plots_dir.exists():
        answer = input(
            f"Metric output already exists in '{run_dir}'. Choose an option:\n"
            "  [1] erase and rerun (metrics + plots)\n"
            "  [2] load existing plots\n"
            "  [3] stop, do nothing\n"
            "> "
        ).strip()
        log.info("User option: %s", answer)
        if answer == "1":
            if not (rmtree_retry(metric_dir) and rmtree_retry(plots_dir)):
                return
        elif answer == "2":
            figs = reopen_saved_figures(plots_dir)
            if figs:
                plt.show()
            return
        elif answer == "3":
            log.info("Stopped, nothing changed.")
            return
        else:
            log.info("Unrecognised option '%s' -- stopped, nothing changed.", answer)
            return

    # keep a copy of the metric config with the validated case
    shutil.copy2(config_path, run_dir / config_path.name)

    # rebuild groups from the validate config copy + saved CSVs
    vconfig = load_validated_case(validate_cfg_path)
    runs = resolve_groups(vconfig.wave_sources)
    groups = load_existing_simruns(data_dir, run_dir, vconfig, runs)
    if not groups:
        log.error("No SimRun CSVs found in %s", data_dir)
        return
    log.info(
        "Loaded %d group(s), %d simrun(s)",
        len(groups),
        sum(len(g["models"]) for g in groups.values()),
    )

    # metric reference: CFD (default) or a model simulation
    try:
        metric_groups, ref_label = reference_groups(
            groups, runs, config.reference, vconfig
        )
    except ValueError as e:
        log.error("%s", e)
        return
    log.info("Metric reference: %s", ref_label)

    # metrics (always all of them)
    if ref_label == "cfd":
        t_warmup, t_causal = compute_time_margins(vconfig, run_dir)
    else:
        t_warmup, t_causal = 0.0, 0.0  # model simulations are already clipped
    log.info("Time margins: t_warmup=%.1fs  t_causal=%.1fs", t_warmup, t_causal)
    log.info("Computing metrics...")
    metric_results = Metric.compute_all(
        metric_groups, t_warmup=t_warmup, t_causal=t_causal
    )
    Metric.save(metric_results, metric_dir)

    # plots — all shown at once after everything is created
    log.info("Generating plots: %s", [k for k, v in config.plot_options.items() if v])
    run_plots(groups, plots_dir, config.plot_options, metric_results, ref_label)
    log.info("Done.")
    plt.show()


if __name__ == "__main__":
    main()
