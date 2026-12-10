import argparse
import json
import logging
import shutil
from dataclasses import dataclass
from datetime import date
from pathlib import Path


from source.config import INPUT_DIR, MODEL_DIR, OUT_DIR
from source.classes.DDFeed import DDFeed
from source.classes.Optimizer import Optimizer
from source.classes.Model import Model
from source.function.fs_utils import rmtree_retry
import source.classes.Viscous_drag as _viscous_drag
import source.classes.Pi_gain as _pi_gain
import source.classes.Linear_si as _linear_si
import source.classes.Surrogate as _surrogate

SCHEME_MODULES = {
    "viscous_drag": _viscous_drag,
    "pi_gain": _pi_gain,
    "linear_si": _linear_si,
    "surrogate": _surrogate,
}

"""
# -------------------------------------------------------------------------
# Name:            run_identify.py
# Description:     Identify models and models parameters from CFD reference data.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    06/2026
# Data:            CFD runs
# Project:         wec_modeling_benchmark
#
# Inputs:  [inputs/identify_case/<name>.json]
#            The config filename (without extension) becomes the output
#            folder name. No output_name field needed.
#            e.g. inputs/identify_case/test_9_viscous_lin.json
#                 → out/identified_case/test_9_viscous_lin/
#
# Outputs (out/identified_case/<config_stem>/):
# - [model.json]: identified model (viscous drag). To use it in run_validate
#   or as a base_model, copy it to models/<name>/model.json
#   (surrogate: model.json + learned/, copy both)
# - [<config_stem>.json]: copy of the config, [run.log]: this run's log
# - [identification/result.json, data/, plots/]: identification results
# -------------------------------------------------------------------------
"""

from source.function.log_utils import setup_logging  # noqa: E402

setup_logging()  # before any capytaine import, see log_utils
log = logging.getLogger(__name__)


# %% CONFIG


@dataclass
class IdentifyConfig:
    scheme: str
    waves_train: list
    base_model: object  # model folder name, or a model definition (surrogate: body only)
    scheme_params: dict
    solver: dict


CONFIG_KEYS = {
    "scheme",
    "waves_train",
    "base_model",
    "scheme_params",
    "solver",
}
SOLVER_KEYS = {"method", "dt", "interpolation"}

# scheme "surrogate": its own top-level keys (same layout for every learner;
# only hyperparameter.specific depends on the model)
SURROGATE_KEYS = {
    "scheme",
    "model",
    "structure",
    "data",
    "target",
    "inputs",
    "hyperparameter",
    "training",
    "tracking",
}
SURROGATE_SUBKEYS = {
    "structure": {"type", "body", "force_terms", "solver"},
    "data": {"train", "validation", "test"},
    "hyperparameter": {
        "search",
        "n_trials",
        "cost",
        "t_past",
        "t_future",
        "normalization",
        "specific",
    },
    "training": {"mode", "horizon"},
    "tracking": {"mlflow", "experiment"},
}


def _check_keys(entry: dict, expected: set, where: str):
    """Exactly the expected keys: an unknown or missing key is an error."""
    unknown, missing = set(entry) - expected, expected - set(entry)
    if unknown or missing:
        raise ValueError(
            f"{where}: unknown key(s) {sorted(unknown) or 'none'}, "
            f"missing key(s) {sorted(missing) or 'none'}. Expected: {sorted(expected)}"
        )


def _check_base_model(name):
    """Every scheme needs a base model: models/<name>/model.json with a hydro_sphere_pkl."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            f"base_model {name!r}: run_identify needs a base model "
            "(a folder in source/models/ containing model.json)"
        )
    path = MODEL_DIR / name / "model.json"
    if not path.exists():
        raise ValueError(f"base_model '{name}': model definition not found: {path}")
    with open(path) as f:
        pkl = json.load(f).get("body", {}).get("hydro_sphere_pkl")
    if not pkl:
        raise ValueError(
            f"base_model '{name}': {path} has no body.hydro_sphere_pkl (BEM data required)"
        )


def _load_surrogate(raw: dict) -> IdentifyConfig:
    """Surrogate config -> IdentifyConfig: base_model = a body-only model
    definition from structure.body (HydroSphere pkl name, all force terms
    null), waves_train = data.train, solver = structure.solver (grey),
    scheme_params = the whole config. Grey structure.force_terms lists the
    physics terms of the solver only; it is completed with null for the
    other categories."""
    from source.classes.Model import FORCE_TERM_KEYS

    _check_keys(raw, SURROGATE_KEYS, "identify config (surrogate)")
    for key, sub in SURROGATE_SUBKEYS.items():
        _check_keys(raw[key], sub, key)
    _check_keys(raw["data"]["validation"], {"cases", "fraction"}, "data.validation")
    st = raw["structure"]
    if st["type"] == "grey":
        physics_keys = [k for k in FORCE_TERM_KEYS if k not in ("pto", "learned")]
        ft = st["force_terms"]
        unknown = set(ft or {}) - set(physics_keys) if isinstance(ft, dict) else None
        if unknown is None or unknown:
            raise ValueError(
                f"structure.force_terms: a dict of the physics terms in the solver, keys among "
                f"{physics_keys} (missing = not included); got {ft!r}"
            )
        st["force_terms"] = {k: ft.get(k) for k in physics_keys}
        _check_keys(st["solver"], SOLVER_KEYS, "structure.solver")
    elif st["type"] == "black":
        if st["force_terms"] is not None or st["solver"] is not None:
            raise ValueError("structure black: force_terms and solver must be null")
    else:
        raise ValueError(f"structure.type must be 'grey' or 'black', got {st['type']!r}")
    pkl = st["body"]
    if not isinstance(pkl, str) or not (MODEL_DIR / "bem" / pkl / f"{pkl}.pkl").is_file():
        raise ValueError(
            f"structure.body {pkl!r}: name of a HydroSphere pickle, "
            f"source/models/bem/<name>/<name>.pkl (body geometry, mass, BEM data)"
        )
    return IdentifyConfig(
        scheme=raw["scheme"],
        waves_train=raw["data"]["train"],
        base_model={
            "name": f"body_{pkl}",
            "type": "physics",
            "body": {"hydro_sphere_pkl": pkl},
            "force_terms": {k: None for k in FORCE_TERM_KEYS},
        },
        scheme_params=raw,
        solver=st["solver"],
    )


def _base_name(base) -> str:
    return base["name"] if isinstance(base, dict) else base


def load_config(path: Path) -> IdentifyConfig:
    with open(path) as f:
        raw = json.load(f)
    if raw.get("scheme") == "surrogate":
        return _load_surrogate(raw)
    _check_keys(raw, CONFIG_KEYS, "identify config")
    _check_keys(raw["solver"], SOLVER_KEYS, "solver")
    _check_base_model(raw["base_model"])
    return IdentifyConfig(
        scheme=raw["scheme"],
        waves_train=raw["waves_train"],
        base_model=raw["base_model"],
        scheme_params=raw["scheme_params"],
        solver=raw["solver"],
    )


def parse_args():
    p = argparse.ArgumentParser(description="Model identification pipeline.")
    p.add_argument(
        "--case",
        type=Path,
        default="linear_sphere_viscous.json",
        help="Filename inside inputs/identify_case/ — stem becomes the folder name in out/identified_case/",
    )
    return p.parse_args()


# %% MAIN


def main():
    args = parse_args()
    config_path = INPUT_DIR / "identify_case" / args.case
    if not config_path.exists():
        log.error("Config not found: %s", config_path)
        return

    config = load_config(config_path)
    output_name = config_path.stem  # filename stem IS the output name

    log.info(
        "scheme='%s'  base='%s'  output='%s'",
        config.scheme,
        _base_name(config.base_model),
        output_name,
    )

    if config.scheme not in SCHEME_MODULES:
        log.error(
            "Unknown scheme '%s'. Available: %s", config.scheme, list(SCHEME_MODULES)
        )
        return

    scheme_module = SCHEME_MODULES[config.scheme]
    out_dir = OUT_DIR / "identified_case" / output_name
    id_dir = out_dir / "identification"
    plots_dir = id_dir / "plots"

    # set up log file BEFORE option menu so every path is captured
    is_new = not out_dir.exists()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    # clear any FileHandlers left over from a previous run in the same session
    _root = logging.getLogger()
    for _h in _root.handlers[:]:
        if isinstance(_h, logging.FileHandler):
            _h.close()
            _root.removeHandler(_h)
    _fh = logging.FileHandler(log_path, mode="a")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    _root.addHandler(_fh)
    log.info("=== run_identify ===")
    log.info(
        "scheme='%s'  base='%s'  output='%s'",
        config.scheme,
        _base_name(config.base_model),
        output_name,
    )

    if not is_new:
        answer = input(
            f"Output folder '{out_dir.name}' already exists.\n"
            "  [1] erase and redo\n"
            "  [2] stop\n"
            "  [3] run and save with date suffix  (keeps existing folder)\n"
            "> "
        ).strip()
        log.info("User option: %s", answer)
        if answer == "1":
            # close log FileHandler before deleting — it holds run.log open
            _fh.close()
            logging.getLogger().removeHandler(_fh)
            if not rmtree_retry(out_dir):
                return
            out_dir.mkdir(parents=True, exist_ok=True)
            # reopen log in fresh folder
            _fh = logging.FileHandler(log_path, mode="w")
            _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(_fh)
            log.info("=== run_identify ===")
            log.info(
                "scheme='%s'  base='%s'  output='%s'",
                config.scheme,
                _base_name(config.base_model),
                output_name,
            )
        elif answer == "2":
            log.info("Stopped.")
            return
        elif answer == "3":
            output_name = f"{output_name}_{date.today().strftime('%Y%m%d')}"
            out_dir = OUT_DIR / "identified_case" / output_name
            id_dir = out_dir / "identification"
            plots_dir = id_dir / "plots"
            out_dir.mkdir(parents=True, exist_ok=True)
            # re-setup log in the new folder
            _fh.close()
            logging.getLogger().removeHandler(_fh)
            log_path = out_dir / "run.log"
            _fh = logging.FileHandler(log_path, mode="w")
            _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            logging.getLogger().addHandler(_fh)
            log.info("=== run_identify ===")
            log.info(
                "scheme='%s'  base='%s'  output='%s'",
                config.scheme,
                _base_name(config.base_model),
                output_name,
            )
            log.info("New output folder: %s", output_name)
        else:
            log.info("Stopped.")
            return

    shutil.copy2(config_path, out_dir / config_path.name)

    opt = Optimizer(scheme_module, config.base_model, config.solver)
    log.info("Optimizer ready: base_model='%s'", config.base_model)
    feed = DDFeed(
        scheme_module,
        config.waves_train,
        config.scheme_params,
        solver_cfg=config.solver,
        water_depth=opt.hydro_sphere.water_depth,
        body=(opt.model_def, opt.hydro_sphere),
    )
    log.info("DDFeed ready: %d case(s) loaded", len(feed.data))

    log.info(
        "Starting identification: scheme='%s'  output='%s'", config.scheme, output_name
    )
    log.info("Wave cases: %d", len(getattr(feed, "cases", feed.data)))
    result, grids_by_method, simruns_by_method = opt.run(feed, config)
    log.info("Identification complete: %d method(s)", len(result.get("results", {})))

    # compute time margins from base model for metric trimming (unless the
    # scheme gives its own: surrogate)
    t_warmup, t_causal = 0.0, 0.0
    if opt.hydro_sphere is not None and "t_warmup" not in result:
        t_warmup, t_causal = Model.compute_time_margins(opt.model_def, opt.hydro_sphere)
        log.info("Time margins: t_warmup=%.1fs  t_causal=%.1fs", t_warmup, t_causal)
        result["t_warmup"] = t_warmup
        result["t_causal"] = t_causal

    log.info("Saving results...")
    opt.save(result, out_dir)
    opt.save_result(result, id_dir)
    opt.save_data(result, simruns_by_method, grids_by_method, feed, id_dir)
    log.info("Data saved to %s/data/", output_name)
    log.info("Generating plots...")
    log.info("Generating plots in %s", plots_dir)
    opt.run_plots(config, feed, simruns_by_method, result, grids_by_method, plots_dir)
    # optional scheme hook after the outputs (surrogate: MLflow run closed)
    if hasattr(scheme_module, "finish"):
        scheme_module.finish(opt, out_dir)

    log.info("Done.")


if __name__ == "__main__":
    main()
