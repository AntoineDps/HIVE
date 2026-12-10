import copy
import json
import logging

import numpy as np

from source.config import DATA_DIR
from source.classes.DataHandle import DataHandle
from source.function.name_utils import check_unique

"""
# -------------------------------------------------------------------------
# Name:            DDFeed.py
# Description:     Data loading and preparation dispatcher.
#                   Loads training data then dispatches to the scheme module's
#                   prep() function for scheme-specific preparation.
#                   Surrogate scheme: all its data preparation is here
#                   (prep_surrogate, regression_data): train / validation /
#                   test segments, grey or black target, regressor arrays.
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    06/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

# surrogate data splits and allowed input signals per structure
SPLITS = ("train", "validation", "test")
SURROGATE_INPUTS = {
    # grey: the learned force G at step k, from the state and the wave; xddot
    # enters without its current sample (implicit at step k)
    "grey": ("eta", "x", "xdot", "xddot"),
    # black: x(k+1) from the wave, the PTO force and the past positions; xdot
    # is the backward difference of x (what the discrete model can rebuild)
    "black": ("eta", "x", "xdot", "fpto"),
}


def load_cases(entries: list, what: str = "training") -> list:
    """
    Load handled CFD cases. Each entry is a handled folder name (every wave
    of data/handled/<folder>/) or "<folder>/<case>" for one wave of it
    (<case> = the file stem, e.g. Hs2p0_Te6p5_d120000_k-430000). A case that
    cannot be loaded stops the run (error listing all failures): training
    silently on a subset of the requested waves would change the result
    unnoticed.
    """
    data, failed = [], []
    for entry in entries:
        folder, _, case = entry.partition("/")
        root = DATA_DIR / "handled" / folder
        try:
            objs = DataHandle.load_case_in(
                root / "data", json_path=root / f"{folder}.json"
            )
            if case:
                objs = [o for o in objs if o.save_name == case]
                if not objs:
                    raise ValueError(f"no case '{case}' in data/handled/{folder}")
            data.extend(objs)
            log.info("Loaded %d %s case(s) from '%s'", len(objs), what, entry)
        except (FileNotFoundError, ValueError) as e:
            failed.append(f"'{entry}': {e}")
    if failed:
        raise RuntimeError(f"Could not load {what} data:\n  " + "\n  ".join(failed))
    check_unique([obj.label for obj in data])
    return data


def load_training_data(waves_train: list) -> list:
    return load_cases(waves_train, "training")


class DDFeed:
    """
    Generic data loading and preparation framework.
    Receives the scheme module from run_identify and calls its prep() function.

    Attributes populated by prep() are scheme-dependent.
    For Viscous_drag: per_case, global_regressor, global_residual.
    For Pi_gain: cases
    For Surrogate: segments, structure, target, m, ma_inf (prep_surrogate)
    """

    def __init__(
        self,
        scheme_module,
        waves_train: list,
        scheme_params: dict,
        solver_cfg: dict,
        water_depth,
        body=None,
    ):
        self._mod = scheme_module
        self.scheme = scheme_module.__name__.split(".")[-1]
        # BEM water depth of the base model (synthetic waves: dispersion, J)
        self.water_depth = water_depth
        # (model_def, hydro_sphere) of the base / body model, for schemes that
        # evaluate physics terms on the CFD motion (surrogate grey)
        self.body = body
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

    # %% SURROGATE

    def prep_surrogate(self, structure: dict, data_cfg: dict, target: str, inputs: list):
        """
        Data of a surrogate identification.

        structure : {"type": "grey" | "black", "body", "force_terms", "solver"}
        data_cfg  : {"train": [...], "validation": {"cases": [...] | null,
                     "fraction": f | null}, "test": [...]} (load_cases entries).
                     Validation by cases, or the last fraction f of every
                     training record (in time: the lag windows never mix the
                     two parts).
        target    : grey: CFD force column the model's F_hyd must match (total
                    fluid force, no gravity, e.g. fhyd_cfd); black: "x".
        inputs    : signals of the regressor (SURROGATE_INPUTS of the type).

        Builds self.segments = {split: [segment]}, a segment being one
        continuous record: {"label", "obj", "t", "series": {signal: array},
        "y": learned output at k (nan where undefined), "valid": bool mask
        (rows used)}. series holds the inputs and the target signal (name =
        target) for output feedback.

        Grey (M xddot = sum physics(x, xdot, t) + G + F_pto, solved by RK):
            G = target - m g + ma_inf xddot - sum physics
        physics = the structure's force terms (PTO excluded) evaluated on the
        CFD motion, ma_inf = BEM added mass at infinite frequency if radiation
        is a physics term (on the LHS), else 0. xddot = handled xddot (gradient
        of the CFD velocity). Rows outside the physics time margins are not used.
        Black: y(k) = x(k+1); xdot = backward difference of x (CFD velocity
        at the first sample, as the initial state of a simulation).
        """
        kind = structure["type"]
        if kind not in SURROGATE_INPUTS:
            raise ValueError(f"structure.type must be 'grey' or 'black', got {kind!r}")
        bad = [s for s in inputs if s not in SURROGATE_INPUTS[kind]]
        if bad or not inputs:
            raise ValueError(
                f"inputs {inputs}: allowed for {kind}: {list(SURROGATE_INPUTS[kind])}"
            )
        if kind == "black" and target != "x":
            raise ValueError(f"black structure: target must be 'x', got {target!r}")
        if kind == "grey" and target in SURROGATE_INPUTS["grey"] + ("fpto",):
            raise ValueError(f"grey structure: target must be a CFD force column, got {target!r}")
        self.structure, self.target, self.inputs = structure, target, list(inputs)

        val = data_cfg["validation"]
        by_cases, fraction = val["cases"], val["fraction"]
        if (by_cases is None) == (fraction is None):
            raise ValueError("data.validation: give exactly one of 'cases' and 'fraction'")
        if fraction is not None and not 0 < fraction < 1:
            raise ValueError(f"data.validation.fraction must be in (0, 1), got {fraction}")

        loaded = {"train": load_cases(data_cfg["train"], "train")}
        if by_cases is not None:
            loaded["validation"] = load_cases(by_cases, "validation")
        loaded["test"] = load_cases(data_cfg["test"], "test")
        labels = [o.label for objs in loaded.values() for o in objs]
        check_unique(labels)  # one wave in one split only
        dts = {round(o.dt, 9) for objs in loaded.values() for o in objs}
        if len(dts) != 1:
            raise ValueError(f"surrogate data: cases with different dt {sorted(dts)}")
        self.dt = dts.pop()
        self.data = loaded["train"]

        if kind == "grey":
            self._grey_setup()
        self.segments = {s: [] for s in SPLITS}
        for split, objs in loaded.items():
            for obj in objs:
                seg = self._segment(obj)
                if split == "train" and fraction is not None:
                    cut = int(round(len(seg["t"]) * (1 - fraction)))
                    self.segments["train"].append(_cut(seg, 0, cut, "train", kind))
                    self.segments["validation"].append(_cut(seg, cut, None, "val", kind))
                else:
                    self.segments[split].append(seg)
        for split in SPLITS:
            n = sum(int(s["valid"].sum()) for s in self.segments[split])
            log.info("surrogate %s: %d segment(s), %d samples", split, len(self.segments[split]), n)
        self._cache = {}

    def _grey_setup(self):
        """Physics model of the grey structure (PTO and learned term excluded)."""
        from source.classes.Model import Model, term_spec

        if self.body is None:
            raise ValueError("grey surrogate: DDFeed needs body=(model_def, hydro_sphere)")
        model_def, hs = self.body
        self.physics_def = copy.deepcopy(model_def)
        self.physics_def["force_terms"] = {**self.structure["force_terms"], "pto": None, "learned": None}
        self.m = float(hs.mass)
        self.g = float(model_def["body"].get("g", 9.81))
        rad = term_spec(self.structure["force_terms"].get("radiation"))[0]
        self.ma_inf = float(np.squeeze(hs.ma_inf)) if rad == "state_space" else 0.0
        self.t_warmup, self.t_causal = Model.compute_time_margins(self.physics_def, hs)

    def _segment(self, obj) -> dict:
        """Whole-record segment of one handled case."""
        ds = obj.dataset
        t = ds["t"].to_numpy()
        x = ds["x"].to_numpy()
        series = {"eta": ds["eta"].to_numpy(), "x": x}
        valid = np.ones(len(t), dtype=bool)
        if self.structure["type"] == "grey":
            from source.classes.Model import Model

            model_def, hs = self.body
            series["xdot"] = ds["xdot"].to_numpy()
            series["xddot"] = ds["xddot"].to_numpy()
            if self.target not in ds.columns:
                raise ValueError(f"grey target '{self.target}' not in case {obj.label}")
            model = Model.from_config(
                self.physics_def,
                hs,
                t,
                series["eta"],
                wave_components=obj.wave_components() if Model.needs_wave_components(self.physics_def) else None,
                interpolation=self.structure["solver"]["interpolation"],
                reference=obj,
            )
            physics = model.forces_on_motion(t, x, series["xdot"])
            y = (
                ds[self.target].to_numpy()
                - self.m * self.g
                + self.ma_inf * series["xddot"]
                - physics
            )
            series[self.target] = y
            valid = (t >= t[0] + self.t_warmup) & (t <= t[-1] - self.t_causal)
        else:
            # first sample: the CFD velocity (the initial state of a simulation)
            series["xdot"] = np.concatenate(([ds["xdot"].iloc[0] * self.dt], np.diff(x))) / self.dt
            # PTO force from the gains and this xdot: what the discrete model
            # computes in simulation
            series["fpto"] = -obj.stiffness * x - obj.damping * series["xdot"]
            y = np.append(x[1:], np.nan)
        return {"label": obj.label, "obj": obj, "t": t, "series": series, "y": y, "valid": valid}

    def regression_data(self, reg, split: str) -> dict:
        """
        Regression arrays of a split for a Regressor layout (cached per layout):
          Phi (n, n_features), y (n,), seg (n,) segment index, k (n,) sample
        index in the segment. Rows: whole window inside the segment, valid
        sample, finite values.
        """
        key = (split, json.dumps(reg.to_dict(), sort_keys=True))
        if key in self._cache:
            return self._cache[key]
        Phis, ys, segs, ks = [], [], [], []
        for i, seg in enumerate(self.segments[split]):
            Phi, k = reg.matrix(seg["series"])
            y = seg["y"][k]
            ok = seg["valid"][k] & np.isfinite(y) & np.all(np.isfinite(Phi), axis=1)
            Phis.append(Phi[ok]); ys.append(y[ok]); ks.append(k[ok])
            segs.append(np.full(int(ok.sum()), i))
        out = {
            "Phi": np.vstack(Phis),
            "y": np.concatenate(ys),
            "seg": np.concatenate(segs),
            "k": np.concatenate(ks),
        }
        if len(out["y"]) == 0:
            raise ValueError(f"surrogate {split}: no sample left for this window")
        self._cache[key] = out
        return out


def _cut(seg: dict, i0: int, i1, suffix: str, kind: str) -> dict:
    """Time slice [i0, i1) of a segment (train / validation by fraction).
    Black: the last y of the first part, x(k+1), lies in the second part:
    dropped."""
    sl = slice(i0, i1)
    y = seg["y"][sl].copy()
    if kind == "black" and i1 is not None:
        y[-1] = np.nan
    return {
        "label": f"{seg['label']}_{suffix}",
        "obj": seg["obj"],
        "t": seg["t"][sl],
        "series": {s: v[sl] for s, v in seg["series"].items()},
        "y": y,
        "valid": seg["valid"][sl],
    }
