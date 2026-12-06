import logging

from source.config import DATA_DIR
from source.classes.DataHandle import DataHandle
from source.function.name_utils import check_unique

"""
# -------------------------------------------------------------------------
# Name:            DDFeed.py
# Description:     Data loading and preparation dispatcher.
#                   Loads training data then dispatches to the scheme module's
#                   prep() function for scheme-specific preparation.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    06/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)


def load_training_data(waves_train: list) -> list:
    """Load every handled case of waves_train. A case that cannot be loaded
    stops the run (error listing all failures): training silently on a
    subset of the requested waves would change the result unnoticed."""
    data, failed = [], []
    for case_name in waves_train:
        root = DATA_DIR / "handled" / case_name
        try:
            objs = DataHandle.load_case_in(
                root / "data", json_path=root / f"{case_name}.json"
            )
            data.extend(objs)
            log.info("Loaded %d case(s) from '%s'", len(objs), case_name)
        except (FileNotFoundError, ValueError) as e:
            failed.append(f"'{case_name}': {e}")
    if failed:
        raise RuntimeError(
            "Could not load training data:\n  " + "\n  ".join(failed)
        )
    check_unique([obj.label for obj in data])
    return data


class DDFeed:
    """
    Generic data loading and preparation framework.
    Receives the scheme module from run_identify and calls its prep() function.

    Attributes populated by prep() are scheme-dependent.
    For Viscous_drag: per_case, global_regressor, global_residual.
    For Pi_gain: cases
    """

    def __init__(
        self,
        scheme_module,
        waves_train: list,
        scheme_params: dict,
        solver_cfg: dict,
        water_depth,
    ):
        self._mod = scheme_module
        self.scheme = scheme_module.__name__.split(".")[-1]
        # BEM water depth of the base model (synthetic waves: dispersion, J)
        self.water_depth = water_depth
        self.params = {
            **scheme_params,
            "waves_train": waves_train,
            "solver": solver_cfg,
        }

        if not hasattr(scheme_module, "prep"):
            raise ValueError(f"Scheme module '{self.scheme}' has no prep() function.")

        if getattr(scheme_module, "SELF_LOADING", False):
            self.data = []
        else:
            self.data = load_training_data(waves_train)

        scheme_module.prep(self)
