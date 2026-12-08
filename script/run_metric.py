import argparse
import json
import logging
import pickle
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from source.config import DATA_DIR, INPUT_DIR, MODEL_DIR, OUT_DIR
from source.classes.DataHandle import DataHandle
from source.classes.Metric import Metric
from source.classes.MetricReport import build_report
from source.classes.Model import Model
from source.classes.Plotter import Plotter
from source.classes.SimRun import SimRun
from source.function.fs_utils import rmtree_retry
from source.function.name_utils import check_unique, legacy_safe_name, safe_name
from source.function.run_naming import csv_prefix, run_label, synthetic_group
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
#       variable       : extra time series plots of named columns ([] = none;
#                        a sub-list overlays its columns on one figure). The
#                        standard plots (states, forces, metrics) are always made.
# - [out/validated_case/<validated_case>/<validated_case>.json]:
#       copy of the run_validate config (models, wave sources, solvers)
# - [out/validated_case/<validated_case>/data/*.csv]: SimRun timeseries
#
# Outputs (in out/validated_case/<validated_case>/):
# - [<name>.json]: copy of the metric config used.
# - [metric.log]: this script's log (appended).
# - [metric/]: scalar_*, cross_corr_*, inst_phase_*, peaks_*, spectrum_*,
#   model_stats and case_stats CSVs, and report.pdf (MetricReport).
# - [plots/]: plot images (.png) and pickles for active reload (.pkl), saved
#   and closed (nothing shown; rerun option [2] reopens them).
#
# Dependencies:
# - [Metric.py], [SimRun.py], [DataHandle.py], [Plotter.py]: Classes
# -------------------------------------------------------------------------
"""

# %% PRELIMINARIES

from source.function.log_utils import setup_logging  # noqa: E402

setup_logging()  # before any capytaine import, see log_utils
log = logging.getLogger(__name__)

# %% FUNCTION AND CLASSES


# %% VALIDATED CASE (read back what run_validate produced)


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
    variable: list
    reference: object = "cfd"


def load_config(config_path: Path) -> MetricConfig:
    """Read and check the metric config: every key required, no unknown key."""
    with open(config_path) as f:
        raw = json.load(f)
    expected = {"validated_case", "variable", "reference"}
    unknown, missing = set(raw) - expected, expected - set(raw)
    if unknown or missing:
        raise ValueError(
            f"metric config: unknown key(s) {sorted(unknown) or 'none'}, missing "
            f"key(s) {sorted(missing) or 'none'}. Expected: {sorted(expected)}"
        )
    if not isinstance(raw["variable"], list):
        raise ValueError('metric config: "variable" must be a list ([] for none)')
    return MetricConfig(
        validated_case=raw["validated_case"],
        variable=raw["variable"],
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


def _plot(what: str, fn, *args, **kwargs):
    """Run one plot function; its figures are saved by it, then closed here.
    A failing plot is logged, the others go on."""
    log.info("  plot: %s", what)
    try:
        fn(*args, **kwargs)
    except Exception as e:
        log.error("  plot failed [%s]: %s", what, e)
    finally:
        plt.close("all")


def run_plots(
    groups: dict,
    plots_dir: Path,
    variable: list,
    metric_results: dict,
    ref_label: str = "cfd",
):
    """Every standard plot (states with the metric peaks, forces, metric
    plots) and the time series of the requested variables. Saved, not shown."""
    plots_dir.mkdir(parents=True, exist_ok=True)

    # build unique short save names per group
    used, group_names = {}, {}
    for group in groups:
        base = safe_name(group)[:50]
        n = used.get(base, 0)
        used[base] = n + 1
        group_names[group] = base if n == 0 else f"{base}_{n}"

    # per-group time series
    for group, info in groups.items():
        objs = _plot_objects(info, ref_label)
        sname = group_names[group]
        # x figure with the identified peaks of the metric
        peaks = metric_results.get(group, {}).get("peaks")
        _plot(f"{sname} states", SimRun.plot_states, objs,
              save_path=plots_dir, name=sname, peaks=peaks)
        _plot(f"{sname} forces", SimRun.plot_forces, objs,
              save_path=plots_dir, name=sname)
        if variable:
            _plot(f"{sname} variable", DataHandle.plot_variable, objs, variable,
                  save_path=plots_dir, name=sname)

    # metric plots (once, after all groups)
    _plot("metrics", Metric.plot_all, metric_results, plots_dir)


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

    # plots: saved and closed (rerun option [2] reopens them)
    log.info("Generating plots (variable: %s)", config.variable or "none")
    run_plots(groups, plots_dir, config.variable, metric_results, ref_label)

    # PDF report (metric/report.pdf)
    _plot("report", build_report, metric_results, metric_groups,
          metric_dir / "report.pdf",
          {"validated_case": config.validated_case, "config": config_path.name,
           "reference": ref_label, "t_warmup": t_warmup, "t_causal": t_causal,
           "run_dir": run_dir})
    log.info("Done.")


if __name__ == "__main__":
    main()
