import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.signal import welch

from source.function.name_utils import safe_name
from source.function.error_utils import (
    metricError,
    cross_correlation,
    inst_phase_diff,
    circular_stats_deg,
)
from source.classes.Plotter import Plotter

"""
# -------------------------------------------------------------------------
# Name:            Metric.py
# Description:     Hardcoded metric set for WEC model validation.
#
# Scalar metrics (per case: scalar_{group}.csv, rows = reference + models,
# cols = metrics), signals x and xdot unless stated:
#   rmse / nrmse_rge / nrmse_true
#   offset: mean of the point error y_sim - y_ref
#   peak_{side}_error_{mean|std|min|max}: per-peak error e_i = p_sim,i - p_ref,i
#   peak_{side}_rel_error_{mean|std|min|max}: the same divided by the mean
#   reference peak of the case (side crest / trough, paired peaks per
#   reference cycle, _paired_peaks)
#   phase_mean_deg / phase_std_deg (Hilbert, circular statistics)
#   phase_lag_s / corr_peak (cross-correlation)
#   rel_error_mean_Pabs (signed, + = over-prediction)
#   {Pabs|fpto}_{mean|std|min|max}: statistics of the signal itself, for each
#   model and for the reference (row "reference", its only values)
#   time_ratio
#
# 1D CSVs per case:
#   cross_corr_{group}.csv  — lag_s, ref_x, ref_xdot + {model}_x + {model}_xdot cols
#   inst_phase_{group}.csv  — t + {model}_x_deg + {model}_xdot_deg
#   spectrum_{group}.csv    — w, ref_x, ref_xdot + {model}_x + {model}_xdot
#                             (Welch PSD [unit^2 s/rad], see _welch)
#   peaks_{group}.csv       — t, signal, side, ref_t, ref + {model}_t + {model}
#                             + {model}_error (one row per reference cycle peak;
#                             t = cycle start, *_t = peak time)
#
# Summary CSVs: model_stats.csv (rows=models and reference, statistics over the
# cases) and case_stats.csv (rows=cases, statistics over the models),
# cols={metric}_{mean|std}
#
# Plots (plot_all, always all): cross-correlation, phase rose, spectra,
# scalar / stat plots of _DEFAULT_METRICS, Te x Hs grid maps (2+ cases), and
# stat_case: the statistics of the error vectors within each case
#
# Author:          Antoine
# Collaborator:    Bona, Bruno, Edoardo
# Date created:    07/2026
# -------------------------------------------------------------------------
"""

log = logging.getLogger(__name__)

# plotted metric groups (fixed): one scalar_<group> and one stat_<group> figure
# per group, one grid_<metric> figure per metric
PEAK_SIGNALS = ("x", "xdot")
PEAK_SIDES = ("crest", "trough")

# Welch spectra of x and xdot: segment length [s] (Hann window, 50 % overlap);
# the whole record when shorter. Frequency resolution 2*pi / WELCH_SEGMENT_S.
WELCH_SEGMENT_S = 200.0

# instantaneous (Hilbert) phase: discarded within this many reference periods
# (mean zero up-crossing period) of each end of the record, where the Hilbert
# phase is unreliable (error ~3 deg one period in, ~1 deg two periods in)
PHASE_EDGE_PERIODS = 2


# plotted scalar metrics (scalar, stat and grid plots)
_DEFAULT_METRICS = [
    "nrmse_true_x",
    "nrmse_true_xdot",
    "rel_error_mean_Pabs",
    *[f"peak_{side}_rel_error_mean_{tag}" for tag in PEAK_SIGNALS for side in PEAK_SIDES],
    "phase_mean_deg_x",
    "phase_mean_deg_xdot",
    "time_ratio",
]

# statistics of the error vectors within a case (absolute and relative peaks)
_STATS = ("mean", "std", "min", "max")

# PTO signals described by their own statistics (model and reference)
SIGNAL_STATS = ("Pabs", "fpto")


# %% HELPERS


_safe = safe_name


def _trim(arr: np.ndarray, t: np.ndarray, t_s: float, t_e: float) -> tuple:
    mask = (t >= t_s) & (t <= t_e)
    return arr[mask], t[mask]


def _common_grid(simrun, ref, t_s: float, t_e: float) -> np.ndarray:
    """Comparison times: the coarser of the model and reference time grids,
    within [t_s, t_e] and the span of both. On nested grids (e.g. dt 0.2 vs
    0.01) the finer run is then sampled exactly, without interpolation error."""
    t_sim = simrun.dataset["t"].to_numpy()
    t_ref = ref.dataset["t"].to_numpy()
    dt_sim = float(np.median(np.diff(t_sim)))
    dt_ref = float(np.median(np.diff(t_ref)))
    base = t_sim if dt_sim > dt_ref * (1 + 1e-9) else t_ref
    lo = max(t_s, t_sim[0], t_ref[0])
    hi = min(t_e, t_sim[-1], t_ref[-1])
    return base[(base >= lo - 1e-9) & (base <= hi + 1e-9)]


def _on(obj, arr: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Values of a run's column at times t (exact on its own nodes)."""
    return np.interp(t, obj.dataset["t"].to_numpy(), arr)


def _column(dataset: pd.DataFrame, col: str) -> np.ndarray:
    """A required column of a run (reference or model): error if missing."""
    if col not in dataset.columns:
        raise KeyError(f"required column '{col}' not found")
    return dataset[col].to_numpy()


def _pto_signal(obj, col: str, t: np.ndarray) -> np.ndarray:
    """A PTO column (fpto, Pabs) at times t; NaN when the run has no PTO
    (model "pto": null), so only the metrics of that signal are NaN."""
    if col not in obj.dataset.columns:
        log.warning("[%s] no '%s' column (no PTO): its metrics are NaN",
                    getattr(obj, "label", "reference"), col)
        return np.full(len(t), np.nan)
    return _on(obj, obj.dataset[col].to_numpy(), t)


def _nrmse(ys: np.ndarray, yr: np.ndarray, kind: str, tag: str) -> float:
    """NRMSE, NaN (with a warning) when the reference range / RMS is zero,
    e.g. a flat fpto: only this metric is lost, not the model's others."""
    try:
        return metricError(ys, yr, kind)
    except ValueError as e:
        log.warning("%s_%s set to NaN: %s", kind, tag, e)
        return np.nan


def _paired_peaks(y_sim: np.ndarray, y_ref: np.ndarray, t: np.ndarray) -> dict:
    """
    Paired peaks per reference cycle. Cycles run between consecutive zero
    up-crossings of the reference y_ref - mean(y_ref); in each cycle window:
    crest = max(y - mean(y)), trough = -min(y - mean(y)) (positive magnitude),
    for the reference and for the model (each about its own mean), so the
    pairs compare peak heights, not offsets. Assumes a phase lag small
    against the period (the model peak stays in the reference cycle).
    Returns {side: {"t0": cycle start, "ref"/"sim": peak heights,
    "t_ref"/"t_sim": peak times, "y_ref"/"y_sim": signal values at the peaks}}.
    """
    rc = y_ref - np.mean(y_ref)
    sc = y_sim - np.mean(y_sim)
    up = np.flatnonzero((rc[:-1] < 0) & (rc[1:] >= 0)) + 1
    segs = [slice(a, b) for a, b in zip(up[:-1], up[1:])]
    t0 = np.array([t[sl.start] for sl in segs])
    out = {}
    for side, pick, sign in (("crest", np.argmax, 1.0), ("trough", np.argmin, -1.0)):
        i_ref = np.array([sl.start + pick(rc[sl]) for sl in segs], dtype=int)
        i_sim = np.array([sl.start + pick(sc[sl]) for sl in segs], dtype=int)
        out[side] = {
            "t0": t0,
            "ref": sign * rc[i_ref],
            "sim": sign * sc[i_sim],
            "t_ref": t[i_ref],
            "t_sim": t[i_sim],
            "y_ref": y_ref[i_ref],
            "y_sim": y_sim[i_sim],
        }
    return out


def _vec_stats(v: np.ndarray) -> dict:
    """mean, std (population), min, max of a vector; NaN when empty."""
    if v.size == 0:
        return {k: np.nan for k in _STATS}
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }


def _peak_scalars(pairs: dict, tag: str) -> dict:
    """Statistics (mean, std, min, max) of the per-peak errors
    e_i = p_sim,i - p_ref,i, absolute and relative: divided by the mean
    reference peak of the case (one scale per record, as NRMSE, so small
    ripples do not blow up the relative values). NaN when there is no
    complete reference cycle."""
    m = {}
    for side, pk in pairs.items():
        p_ref, p_sim = pk["ref"], pk["sim"]
        e = p_sim - p_ref
        scale = float(np.mean(p_ref)) if p_ref.size else np.nan
        for st, val in _vec_stats(e).items():
            m[f"peak_{side}_error_{st}_{tag}"] = val
            m[f"peak_{side}_rel_error_{st}_{tag}"] = val / scale if scale > 0 else np.nan
    return m


def _signal_stats(obj, t_s: float, t_e: float) -> dict:
    """mean, std (population), min, max of the PTO signals (SIGNAL_STATS) of
    one run over the valid window, on its own samples. NaN without PTO
    column; NaN when the run has NaN in the window (diverged)."""
    t = obj.dataset["t"].to_numpy()
    k = (t >= t_s) & (t <= t_e)
    m = {}
    for col in SIGNAL_STATS:
        v = obj.dataset[col].to_numpy()[k] if col in obj.dataset.columns else np.array([])
        for st, val in _vec_stats(v).items():
            m[f"{col}_{st}"] = val
    return m


def _welch(y: np.ndarray, t: np.ndarray) -> tuple:
    """One-sided Welch PSD on angular frequency: (w [rad/s], S [unit^2 s/rad])."""
    dt = float(np.mean(np.diff(t)))
    nper = min(len(y), int(round(WELCH_SEGMENT_S / dt)))
    f, S = welch(y, fs=1.0 / dt, nperseg=nper)
    return 2 * np.pi * f, S / (2 * np.pi)


def _corr_arrays(y_sim: np.ndarray, y_ref: np.ndarray, t_ref: np.ndarray) -> tuple:
    dt = float(np.mean(np.diff(t_ref)))
    return cross_correlation(y_sim, y_ref, dt)


def _mean_period(y: np.ndarray, t: np.ndarray) -> float:
    """Mean zero up-crossing period of y - mean(y) (NaN if < 2 crossings)."""
    yc = y - np.mean(y)
    up = np.flatnonzero((yc[:-1] < 0) & (yc[1:] >= 0)) + 1
    return float((t[up[-1]] - t[up[0]]) / (len(up) - 1)) if len(up) > 1 else np.nan


def _inst_phase_array(y_sim: np.ndarray, y_ref: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Instantaneous phase difference [deg], wrapped, positive = model lags.
    NaN within PHASE_EDGE_PERIODS reference periods of each end of the record,
    where the Hilbert phase is unreliable (it uses the whole record and the
    FFT joins the two ends)."""
    deg = inst_phase_diff(y_sim, y_ref)
    T = _mean_period(y_ref, t)
    if np.isfinite(T):
        edge = PHASE_EDGE_PERIODS * T
        deg[(t < t[0] + edge) | (t > t[-1] - edge)] = np.nan
    return deg


# %% SCALAR COMPUTATION


def _compute_scalars(simrun, ref, t_s: float, t_e: float) -> dict:
    """Scalar metrics on the coarser of the model and reference grids."""
    t_ref = _common_grid(simrun, ref, t_s, t_e)

    x_ref = _on(ref, ref.dataset["x"].to_numpy(), t_ref)
    xdot_ref = _on(ref, ref.dataset["xdot"].to_numpy(), t_ref)
    P_ref = _pto_signal(ref, "Pabs", t_ref)

    x_sim = _on(simrun, simrun.dataset["x"].to_numpy(), t_ref)
    xdot_sim = _on(simrun, simrun.dataset["xdot"].to_numpy(), t_ref)
    P_sim = _pto_signal(simrun, "Pabs", t_ref)

    m = {}

    # RMSE [signal unit] and NRMSE
    for tag, ys, yr in [("x", x_sim, x_ref), ("xdot", xdot_sim, xdot_ref)]:
        m[f"rmse_{tag}"] = float(np.sqrt(np.mean((ys - yr) ** 2)))
        m[f"nrmse_rge_{tag}"] = _nrmse(ys, yr, "nrmse_range", tag)
        m[f"nrmse_true_{tag}"] = _nrmse(ys, yr, "nrmse_true", tag)

    # relative error on mean absorbed power (signed mean: Pabs = Pd + Ps can be
    # negative, its mean is the absorbed power)
    mean_P_ref = float(np.mean(P_ref))
    m["rel_error_mean_Pabs"] = (
        (float(np.mean(P_sim)) - mean_P_ref) / abs(mean_P_ref)
        if mean_P_ref != 0
        else np.nan
    )

    # computational time ratio (physical time / wall-clock time), computed by
    # run_validate and stored in the simrun CSV
    m["time_ratio"] = float(_column(simrun.dataset, "time_ratio")[0])

    # offset: mean point error (bias)
    for tag, ys, yr in [("x", x_sim, x_ref), ("xdot", xdot_sim, xdot_ref)]:
        m[f"offset_{tag}"] = float(np.mean(ys - yr))

    # statistics of the PTO signals themselves (own samples, valid window)
    m.update(_signal_stats(simrun, t_s, t_e))

    # cross-correlation scalars
    for tag, ys, yr in [("x", x_sim, x_ref), ("xdot", xdot_sim, xdot_ref)]:
        lag_s, corr = _corr_arrays(ys, yr, t_ref)
        pk = int(np.argmax(corr))
        m[f"phase_lag_s_{tag}"] = float(lag_s[pk])
        m[f"corr_peak_{tag}"] = float(corr[pk])

    # instantaneous phase scalars
    for tag, ys, yr in [("x", x_sim, x_ref), ("xdot", xdot_sim, xdot_ref)]:
        deg = _inst_phase_array(ys, yr, t_ref)
        m[f"phase_mean_deg_{tag}"], m[f"phase_std_deg_{tag}"] = circular_stats_deg(deg)

    return m


def _mean_std(df: pd.DataFrame) -> dict:
    """{metric}_mean / {metric}_std (sample std, NaN for a single value) of
    each column of df (rows = cases or models), NaN values left out."""
    row = {}
    for metric in df.columns:
        col = pd.to_numeric(df[metric], errors="coerce").dropna()
        if col.empty:
            continue
        row[f"{metric}_mean"] = col.mean()
        row[f"{metric}_std"] = col.std()
    return row


# %% MAIN CLASS


class Metric:
    @staticmethod
    def compute_all(groups: dict, t_warmup: float = 0.0, t_causal: float = 0.0) -> dict:
        results = {}
        for group, info in groups.items():
            ref = info.get("reference")
            if ref is None:
                log.warning("'%s' has no CFD reference — skipping", group)
                continue

            t_full = ref.dataset["t"].to_numpy()
            t_s = t_full[0] + t_warmup
            t_e = t_full[-1] - t_causal

            x_ref, t_ref = _trim(ref.dataset["x"].to_numpy(), t_full, t_s, t_e)
            xdot_ref, _ = _trim(ref.dataset["xdot"].to_numpy(), t_full, t_s, t_e)

            # reference autocorrelations
            lag_x, ac_x = _corr_arrays(x_ref, x_ref, t_ref)
            lag_xd, ac_xd = _corr_arrays(xdot_ref, xdot_ref, t_ref)
            corr_ref = {
                "lag_s": lag_x,
                "x": ac_x,
                "xdot": ac_xd,
            }  # single lag_s for both

            # reference spectra (same w axis for the models: same grid)
            w_ref, Sx_ref = _welch(x_ref, t_ref)
            _, Sxd_ref = _welch(xdot_ref, t_ref)
            spec_ref = {"w": w_ref, "x": Sx_ref, "xdot": Sxd_ref}

            # reference signals for the paired peaks (reference grid)
            ref_sig = {"x": x_ref, "xdot": xdot_ref}

            scalars, corr_data, phase_data, spec_data, peak_data = {}, {}, {}, {}, {}

            for simrun in info["models"]:
                label = simrun.label
                # diverged run (run_validate): no metric, only the flag and the
                # divergence time; left out of the curves (corr, phase, spectra, peaks)
                if "t_diverged" in simrun.dataset.columns:
                    t_div = float(simrun.dataset["t_diverged"].iloc[0])
                    scalars[label] = {"diverged": 1.0, "t_diverged": t_div}
                    log.warning("Metrics [%s / %s]: diverged at t = %.2f s, no metric",
                                group, label, t_div)
                    continue
                try:
                    scalars[label] = _compute_scalars(simrun, ref, t_s, t_e)
                except Exception as e:
                    log.error("Metrics failed [%s / %s]: %s", group, label, e)
                    continue

                # cross-correlation and phase curves: on the reference grid,
                # so all models share one time/lag axis in the CSVs and plots
                x_sim = _on(simrun, simrun.dataset["x"].to_numpy(), t_ref)
                xdot_sim = _on(simrun, simrun.dataset["xdot"].to_numpy(), t_ref)

                lag_x, cc_x = _corr_arrays(x_sim, x_ref, t_ref)
                lag_xd, cc_xd = _corr_arrays(xdot_sim, xdot_ref, t_ref)
                corr_data[label] = {
                    "lag_s": lag_x,
                    "x": cc_x,
                    "xdot": cc_xd,
                }

                phase_data[label] = {
                    "t": t_ref,
                    "x_deg": _inst_phase_array(x_sim, x_ref, t_ref),
                    "xdot_deg": _inst_phase_array(xdot_sim, xdot_ref, t_ref),
                }

                spec_data[label] = {
                    "w": w_ref,
                    "x": _welch(x_sim, t_ref)[1],
                    "xdot": _welch(xdot_sim, t_ref)[1],
                }

                # paired peaks per reference cycle, on the reference grid, so
                # every model uses the same cycles (vectors in peaks_<group>.csv)
                sim_sig = {"x": x_sim, "xdot": xdot_sim}
                peak_data[label] = {}
                for tag in PEAK_SIGNALS:
                    try:
                        pairs = _paired_peaks(sim_sig[tag], ref_sig[tag], t_ref)
                        if pairs["crest"]["ref"].size == 0:
                            log.warning(
                                "Peaks [%s / %s / %s]: no complete reference cycle, peak metrics set to NaN",
                                group, label, tag,
                            )
                        peak_data[label][tag] = pairs
                        scalars[label].update(_peak_scalars(pairs, tag))
                    except Exception as e:
                        log.error("Peak metrics failed [%s / %s / %s]: %s", group, label, tag, e)

            # extract wave params from the reference DataHandle
            wp = None
            if (
                ref is not None
                and hasattr(ref, "wave_params")
                and ref.wave_params is not None
            ):
                try:
                    wp = {
                        "Te": float(ref.wave_params.Te.iloc[0]),
                        "Hs": float(ref.wave_params.Hs.iloc[0]),
                        "J": float(ref.wave_params.J.iloc[0])
                        if "J" in ref.wave_params.columns
                        else None,
                        # m, or "deep" (sea state plots of the report)
                        "water_depth": ref.wave_params.water_depth.iloc[0]
                        if "water_depth" in ref.wave_params.columns
                        else None,
                    }
                except Exception as e:
                    log.warning(
                        "[%s] wave parameters unreadable (%s): case left out of the Te x Hs grid plots",
                        group,
                        e,
                    )

            results[group] = {
                "scalars": scalars,
                # statistics of the reference PTO signals (row "reference")
                "ref_scalars": _signal_stats(ref, t_s, t_e),
                "corr": corr_data,
                "corr_ref": corr_ref,
                "phase": phase_data,
                "spec": spec_data,
                "spec_ref": spec_ref,
                "peaks": peak_data,
                "wave_params": wp,
            }
            log.info("Metrics computed: %s  (%d model(s))", group, len(scalars))

        return results

    @staticmethod
    def save(metric_results: dict, metric_dir: Path):
        metric_dir.mkdir(parents=True, exist_ok=True)
        all_scalars = {}
        case_rows = []

        used_names = {}
        for group, data in metric_results.items():
            # labels are now already compact (Hs2p0_Te5p0_d...) — just safe-truncate
            sea_state = group.split(" - ", 1)[-1] if " - " in group else group
            base = _safe(sea_state)[:50]
            # ensure unique filename even if two groups map to the same safe name
            count = used_names.get(base, 0)
            used_names[base] = count + 1
            sg = base if count == 0 else f"{base}_{count}"

            # per-case scalar CSV
            if data["scalars"]:
                try:
                    rows = {"reference": data.get("ref_scalars", {}), **data["scalars"]}
                    df = pd.DataFrame(rows).T
                    df.index.name = "model"
                    df.to_csv(metric_dir / f"scalar_{sg}.csv")
                    log.info("Saved: scalar_%s.csv", sg)
                except Exception as e:
                    log.error("Could not save scalar CSV for %s: %s", group, e)
                # reference first in model_stats (its PTO signal statistics)
                all_scalars.setdefault("reference", []).append(data.get("ref_scalars", {}))
                for label, vals in data["scalars"].items():
                    all_scalars.setdefault(label, []).append(vals)
                case_rows.append(
                    {"case": sg, **_mean_std(pd.DataFrame(list(data["scalars"].values())))}
                )

            # cross-correlation CSV
            if data["corr"]:
                try:
                    cr = data.get("corr_ref", {})
                    # single lag_s (same length for x and xdot, same signal)
                    df_c = pd.DataFrame(
                        {
                            "lag_s": cr.get("lag_s", []),
                            "ref_x": cr.get("x", []),
                            "ref_xdot": cr.get("xdot", []),
                        }
                    )
                    for label, d in data["corr"].items():
                        sl = _safe(label)[:30]
                        df_c[f"{sl}_x"] = d["x"]
                        df_c[f"{sl}_xdot"] = d["xdot"]
                    df_c.to_csv(metric_dir / f"cross_corr_{sg}.csv", index=False)
                    log.info("Saved: cross_corr_%s.csv", sg)
                except Exception as e:
                    log.error("Could not save cross_corr CSV for %s: %s", group, e)

            # instantaneous phase CSV
            if data["phase"]:
                try:
                    first = next(iter(data["phase"].values()))
                    df_p = pd.DataFrame({"t": first["t"]})
                    for label, d in data["phase"].items():
                        sl = _safe(label)[:30]
                        df_p[f"{sl}_x_deg"] = d["x_deg"]
                        df_p[f"{sl}_xdot_deg"] = d["xdot_deg"]
                    df_p.to_csv(metric_dir / f"inst_phase_{sg}.csv", index=False)
                    log.info("Saved: inst_phase_%s.csv", sg)
                except Exception as e:
                    log.error("Could not save inst_phase CSV for %s: %s", group, e)

            # paired peaks CSV (long format: one row per reference peak)
            if data.get("peaks"):
                try:
                    first = next(iter(data["peaks"].values()))
                    frames = []
                    for tag, sides in first.items():
                        for side, pk in sides.items():
                            df_k = pd.DataFrame(
                                {
                                    "t": pk["t0"],
                                    "signal": tag,
                                    "side": side,
                                    "ref_t": pk["t_ref"],
                                    "ref": pk["ref"],
                                }
                            )
                            for label, d in data["peaks"].items():
                                sl = _safe(label)[:30]
                                pm = d[tag][side]
                                df_k[f"{sl}_t"] = pm["t_sim"]
                                df_k[sl] = pm["sim"]
                                df_k[f"{sl}_error"] = pm["sim"] - pk["ref"]
                            frames.append(df_k)
                    pd.concat(frames, ignore_index=True).to_csv(
                        metric_dir / f"peaks_{sg}.csv", index=False
                    )
                    log.info("Saved: peaks_%s.csv", sg)
                except Exception as e:
                    log.error("Could not save peaks CSV for %s: %s", group, e)

            # Welch spectra CSV
            if data.get("spec"):
                try:
                    sr = data["spec_ref"]
                    df_w = pd.DataFrame(
                        {"w": sr["w"], "ref_x": sr["x"], "ref_xdot": sr["xdot"]}
                    )
                    for label, d in data["spec"].items():
                        sl = _safe(label)[:30]
                        df_w[f"{sl}_x"] = d["x"]
                        df_w[f"{sl}_xdot"] = d["xdot"]
                    df_w.to_csv(metric_dir / f"spectrum_{sg}.csv", index=False)
                    log.info("Saved: spectrum_%s.csv", sg)
                except Exception as e:
                    log.error("Could not save spectrum CSV for %s: %s", group, e)

        # model_stats CSV: rows=models, statistics over the cases
        if all_scalars:
            try:
                rows = [
                    {"model": label, **_mean_std(pd.DataFrame(case_list))}
                    for label, case_list in all_scalars.items()
                ]
                pd.DataFrame(rows).set_index("model").to_csv(
                    metric_dir / "model_stats.csv"
                )
                log.info("Saved: model_stats.csv")
            except Exception as e:
                log.error("Could not save model_stats.csv: %s", e)

        # case_stats CSV: rows=cases, statistics over the models
        if case_rows:
            try:
                pd.DataFrame(case_rows).set_index("case").to_csv(
                    metric_dir / "case_stats.csv"
                )
                log.info("Saved: case_stats.csv")
            except Exception as e:
                log.error("Could not save case_stats.csv: %s", e)

    # %% PLOTS

    @staticmethod
    def plot_corr(metric_results: dict, plots_dir: Path):
        """
        Cross-correlation: one figure per case, two subplots (x, xdot).
        All models overlaid, reference autocorr as dashed black baseline.
        All cases in one figure as subplots grid (cases × 2).
        """
        groups = [g for g, d in metric_results.items() if d["corr"]]
        if not groups:
            return

        n = len(groups)
        fig, axes = plt.subplots(n, 2, figsize=(14, max(3, 4 * n)), squeeze=False)

        for row, group in enumerate(groups):
            data = metric_results[group]
            cr = data.get("corr_ref", {})
            for col, (var, lk, rk) in enumerate(
                [
                    ("x", "lag_s", "x"),
                    ("xdot", "lag_s", "xdot"),
                ]
            ):
                ax = axes[row, col]
                if lk in cr:
                    ax.plot(
                        cr[lk],
                        cr[rk],
                        color="k",
                        lw=1.5,
                        ls="--",
                        label="ref (autocorr)",
                    )
                for label, d in data["corr"].items():
                    ax.plot(d[lk], d[var], label=label[:30], alpha=0.8)
                ax.axvline(0, color="gray", lw=0.7, ls=":")
                ax.set_xlabel("Lag [s]")
                ax.set_ylabel("Correlation")
                ax.set_title(f"{var} — {group}", fontsize=9)
                ax.legend(fontsize=7)
                ax.grid(True)

        plt.tight_layout()
        Plotter._save(fig, plots_dir, "metric", "cross_corr")
        return fig

    @staticmethod
    def plot_spectrum(metric_results: dict, plots_dir: Path):
        """
        Welch spectra of x and xdot: all cases in one figure (cases x 2),
        reference in black, models overlaid, linear scale. x axis up to 4
        times the reference peak frequency of x.
        """
        groups = [g for g, d in metric_results.items() if d.get("spec")]
        if not groups:
            return

        n = len(groups)
        fig, axes = plt.subplots(n, 2, figsize=(14, max(3, 4 * n)), squeeze=False)
        units = {"x": "m^2 s/rad", "xdot": "m^2/s/rad"}
        for row, group in enumerate(groups):
            data = metric_results[group]
            sr = data["spec_ref"]
            # peak frequency without the w = 0 bin (a drift or offset would
            # put the peak there and give an empty [0, 0] axis)
            w, s = np.asarray(sr["w"]), np.asarray(sr["x"])
            pos = w > 0
            w_pk = w[pos][np.argmax(s[pos])] if pos.any() else 0.0
            w_max = 4 * w_pk if w_pk > 0 else None  # None: full range
            for col, var in enumerate(("x", "xdot")):
                ax = axes[row, col]
                ax.plot(sr["w"], sr[var], color="k", lw=1.5, label="ref")
                for label, d in data["spec"].items():
                    ax.plot(d["w"], d[var], label=label[:30], alpha=0.8)
                ax.set_xlim(0, w_max)
                ax.set_ylim(bottom=0)
                ax.set_xlabel("ω [rad/s]")
                ax.set_ylabel(f"S_{var} [{units[var]}]")
                ax.set_title(f"{var} — {group}", fontsize=9)
                ax.legend(fontsize=7)
                ax.grid(True, alpha=0.4)

        fig.suptitle(f"Welch spectra (segment {WELCH_SEGMENT_S:.0f} s)")
        fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the suptitle
        Plotter._save(fig, plots_dir, "metric", "spectrum")
        return fig

    @staticmethod
    def plot_stat_case(metric_results: dict, plots_dir: Path):
        """
        Statistics of the error vectors WITHIN each case (physical units):
        one subplot per error vector, x axis = cases, one bar per model:
        mean line, +-std band, min/max whiskers (as plot_stat, which shows the
        statistics ACROSS cases). Vectors: per-peak errors (crest, trough) of x
        and xdot, absolute and relative (divided by the mean reference peak).
        """
        specs = [
            ("x crest peak error", "peak_crest_error_{}_x", "m"),
            ("x trough peak error", "peak_trough_error_{}_x", "m"),
            ("xdot crest peak error", "peak_crest_error_{}_xdot", "m/s"),
            ("xdot trough peak error", "peak_trough_error_{}_xdot", "m/s"),
            ("x crest peak relative error", "peak_crest_rel_error_{}_x", "-"),
            ("x trough peak relative error", "peak_trough_rel_error_{}_x", "-"),
            ("xdot crest peak relative error", "peak_crest_rel_error_{}_xdot", "-"),
            ("xdot trough peak relative error", "peak_trough_rel_error_{}_xdot", "-"),
        ]

        groups = list(metric_results.keys())
        models = sorted({l for d in metric_results.values() for l in d["scalars"]})
        if not groups or not models:
            return
        colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
        width = 0.8 / max(len(models), 1)
        xg = np.arange(len(groups))

        def _short(g):
            hs_te = [p for p in g.split("_") if p.startswith(("Hs", "Te"))]
            return "_".join(hs_te) if hs_te else g[:15]

        ncols = 2
        nrows = (len(specs) + 1) // 2
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(min(20, max(10, 0.9 * len(groups) * len(models))), 3.6 * nrows),
            squeeze=False,
        )
        for i, (title, pattern, unit) in enumerate(specs):
            ax = axes[i // ncols][i % ncols]
            for k, model in enumerate(models):
                c = colors[k]
                for j, g in enumerate(groups):
                    sc = metric_results[g]["scalars"].get(model, {})
                    mean, std, mn, mx = (
                        sc.get(pattern.format(st), np.nan)
                        for st in ("mean", "std", "min", "max")
                    )
                    if not np.isfinite(mean):
                        continue
                    x = xg[j] + (k - (len(models) - 1) / 2) * width
                    ax.bar(
                        x,
                        2 * std,
                        bottom=mean - std,
                        width=width * 0.8,
                        color=c,
                        alpha=0.35,
                        label=model if (i, j) == (0, 0) else "_",
                    )
                    ax.hlines(
                        mean,
                        x - width * 0.4,
                        x + width * 0.4,
                        color=c,
                        lw=2.5,
                        zorder=5,
                    )
                    ax.vlines(x, mn, mx, color=c, lw=1.2, zorder=4)
                    cap = width * 0.15
                    ax.hlines([mn, mx], x - cap, x + cap, color=c, lw=1.5, zorder=4)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(xg)
            ax.set_xticklabels([_short(g) for g in groups], rotation=30, ha="right")
            ax.set_ylabel(f"[{unit}]")
            ax.set_title(title, fontsize=9)
            ax.grid(axis="y", alpha=0.4)
        for i in range(len(specs), nrows * ncols):
            axes[i // ncols][i % ncols].set_visible(False)
        axes[0, 0].legend(fontsize=7)
        fig.suptitle(
            "Error statistics within each case  —  line=mean  |  band=±std  |  whiskers=min/max"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the suptitle
        Plotter._save(fig, plots_dir, "metric", "stat_case")
        return fig

    @staticmethod
    def plot_phase_rose(metric_results: dict, plots_dir: Path):
        """
        Phase rose: one figure per case, cases as row subplots.
        For each case: columns = models, rows = x / xdot.
        """
        groups = [g for g, d in metric_results.items() if d["phase"]]
        if not groups:
            return

        # determine max models across groups for consistent layout
        max_models = max(
            len(d["phase"]) for _, d in metric_results.items() if d["phase"]
        )
        n_cases = len(groups)

        fig, axes = plt.subplots(
            n_cases * 2,
            max_models,
            subplot_kw={"projection": "polar"},
            figsize=(4 * max_models, 3.5 * n_cases * 2),
        )
        if axes.ndim == 1:
            axes = axes.reshape(-1, max_models)

        for r, group in enumerate(groups):
            data = metric_results[group]
            models = list(data["phase"].keys())
            for c, label in enumerate(models):
                for v, (key, var) in enumerate([("x_deg", "x"), ("xdot_deg", "xdot")]):
                    ax = axes[r * 2 + v, c]
                    deg = data["phase"][label][key]
                    deg = deg[np.isfinite(deg)]  # record ends are NaN
                    rad = np.radians(deg % 360)
                    ax.hist(rad, bins=np.linspace(0, 2 * np.pi, 37), alpha=0.7)
                    ax.set_title(f"{label[:20]}\n{var} — {group[:15]}", fontsize=7)
            # hide unused columns
            for c in range(len(models), max_models):
                for v in range(2):
                    axes[r * 2 + v, c].set_visible(False)

        plt.tight_layout()
        Plotter._save(fig, plots_dir, "metric", "phase_rose")
        return fig

    @staticmethod
    def plot_grid(metric_results: dict, plots_dir: Path, metrics: list):
        """
        Te×Hs grid colored by chosen scalar metric.
        One subplot per model in same figure, unified color scale.
        Uses Plotter.plot_multi_scatter. Returns the figures.
        """
        if isinstance(metrics, str):
            metrics = [metrics]

        all_models = sorted({l for d in metric_results.values() for l in d["scalars"]})
        figs = []
        if not all_models:
            return figs

        for metric in metrics:
            per_model = {m: {"x": [], "y": [], "s": [], "c": []} for m in all_models}
            all_vals = []

            for data in metric_results.values():
                wp = data.get("wave_params", {}) or {}
                Te = wp.get("Te")
                Hs = wp.get("Hs")
                J = wp.get("J", 1.0)
                if Te is None or Hs is None:
                    continue
                for label in all_models:
                    v = data["scalars"].get(label, {}).get(metric, np.nan)
                    per_model[label]["x"].append(Te)
                    per_model[label]["y"].append(Hs)
                    per_model[label]["s"].append(J or 1.0)  # raw J, Plotter clips
                    per_model[label]["c"].append(v)
                    try:
                        fv = float(v)
                        if np.isfinite(fv):
                            all_vals.append(fv)
                    except (TypeError, ValueError):
                        pass

            if not all_vals:
                log.warning(
                    "metric_grid: no finite data for %s — check that metric is computed"
                    " (time_ratio requires sim_time to be set)",
                    metric,
                )
                continue

            vmin = float(np.nanmin(all_vals))
            vmax = float(np.nanmax(all_vals))
            if vmin == vmax:
                vmin -= 0.5
                vmax += 0.5  # prevent degenerate colormap

            fig = Plotter.plot_multi_scatter(
                per_model,
                vmin=vmin,
                vmax=vmax,
                xlabel="Te [s]",
                ylabel="Hs [m]",
                clabel=metric,
                title=f"{metric}  —  Te × Hs",
                save_path=plots_dir,
                name="metric",
                suffix=f"grid_{_safe(metric)}",
            )
            if fig is not None:
                figs.append(fig)
        return figs

    @staticmethod
    def plot_stat(
        metric_results: dict, plots_dir: Path, metrics: list, group: str = ""
    ):
        """
        One subplot per metric. X axis = models.
        Layout: mean horizontal line, ±std bar centered on mean (not from 0),
        min/max as vertical tick marks at the ends of a thin line (like whiskers).
        """
        if isinstance(metrics, str):
            metrics = [metrics]

        all_scalars = {}
        for data in metric_results.values():
            for label, vals in data["scalars"].items():
                all_scalars.setdefault(label, []).append(vals)
        if not all_scalars or not metrics:
            return

        model_labels = sorted(all_scalars.keys())
        n = len(metrics)
        ncols = min(n, 4)
        nrows = (n + ncols - 1) // ncols
        colors = plt.cm.tab10(np.linspace(0, 1, len(model_labels)))
        width = 0.5

        fig, axes = plt.subplots(
            nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False
        )

        for m_idx, metric in enumerate(metrics):
            ax = axes[m_idx // ncols][m_idx % ncols]
            for mod_idx, label in enumerate(model_labels):
                df_m = pd.DataFrame(all_scalars[label])
                col = (
                    df_m[metric].dropna()
                    if metric in df_m.columns
                    else pd.Series(dtype=float)
                )
                if col.empty:
                    continue
                mean = col.mean()
                std = col.std()
                mn = col.min()
                mx = col.max()
                c = colors[mod_idx]
                x = mod_idx

                # std band: rectangle centered on mean from mean-std to mean+std
                ax.bar(
                    x,
                    2 * std,
                    bottom=mean - std,
                    width=width,
                    color=c,
                    alpha=0.35,
                    label=label if m_idx == 0 else "_",
                )

                # mean: horizontal line across the full width of the band
                ax.hlines(mean, x - width / 2, x + width / 2, color=c, lw=2.5, zorder=5)

                # min/max: thin vertical line with tick caps (whisker style)
                ax.vlines(x, mn, mx, color=c, lw=1.2, zorder=4)
                # caps at min and max
                cap = width * 0.3
                ax.hlines(mn, x - cap, x + cap, color=c, lw=1.5, zorder=4)
                ax.hlines(mx, x - cap, x + cap, color=c, lw=1.5, zorder=4)

            ax.set_xticks(range(len(model_labels)))
            ax.set_xticklabels([l[:15] for l in model_labels], rotation=30, ha="right")
            ax.set_title(metric, fontsize=8)
            ax.axhline(0, color="k", lw=0.6)
            ax.grid(axis="y", alpha=0.4)

        axes[0, 0].legend(fontsize=7)
        for idx in range(n, nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        fig.suptitle(
            f"Metric statistics {group}  —  line=mean  |  band=±std  |  whiskers=min/max"
        )
        fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the suptitle
        Plotter._save(fig, plots_dir, "metric", f"stat_{group}" if group else "stat")
        return fig

    @staticmethod
    def plot_scalar(
        metric_results: dict, plots_dir: Path, metrics: list, group: str = ""
    ):
        """
        One subplot per metric. X axis = sea states. Bars = models.
        """
        if isinstance(metrics, str):
            metrics = [metrics]

        groups = list(metric_results.keys())
        all_models = sorted({l for d in metric_results.values() for l in d["scalars"]})

        # keep only metrics that have at least one finite value across all groups/models
        def _has_data(metric):
            for data in metric_results.values():
                for label in all_models:
                    v = data["scalars"].get(label, {}).get(metric)
                    if v is not None and np.isfinite(float(v)):
                        return True
            return False

        valid_metrics = [m for m in metrics if _has_data(m)]
        missing = [m for m in metrics if m not in valid_metrics]
        if missing:
            log.warning("plot_scalar: no finite data for %s — skipping", missing)
        metrics = valid_metrics
        if not metrics:
            log.warning("plot_scalar: no valid data for any requested metric")
            return

        # short labels: Hs+Te only, no PTO params
        def _short_label(g):
            parts = g.split("_")
            hs_te = [p for p in parts if p.startswith("Hs") or p.startswith("Te")]
            return "_".join(hs_te) if hs_te else g[:15]

        sea_labels = [_short_label(g) for g in groups]

        n = len(metrics)
        ncols = min(n, 4)
        nrows = (n + ncols - 1) // ncols
        colors = plt.cm.tab10(np.linspace(0, 1, len(all_models)))
        x = np.arange(len(groups))
        width = 0.8 / max(len(all_models), 1)

        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(max(6, 2 * len(groups)) * ncols / 2, 4 * nrows),
            squeeze=False,
        )

        for m_idx, metric in enumerate(metrics):
            ax = axes[m_idx // ncols][m_idx % ncols]
            for mod_idx, model in enumerate(all_models):
                vals = [
                    metric_results[g]["scalars"].get(model, {}).get(metric, np.nan)
                    for g in groups
                ]
                ax.bar(
                    x + mod_idx * width,
                    vals,
                    width=width,
                    color=colors[mod_idx],
                    alpha=0.85,
                    label=model if m_idx == 0 else "_",
                )
            ax.set_xticks(x + width * (len(all_models) - 1) / 2)
            ax.set_xticklabels(sea_labels, rotation=30, ha="right")
            ax.set_title(metric, fontsize=8)
            ax.grid(axis="y")

        axes[0, 0].legend(fontsize=7)
        for idx in range(n, nrows * ncols):
            axes[idx // ncols][idx % ncols].set_visible(False)

        fig.suptitle(f"Scalar metrics per sea state {group}")
        fig.tight_layout(rect=(0, 0, 1, 0.97))  # room for the suptitle
        Plotter._save(
            fig, plots_dir, "metric", f"scalar_{group}" if group else "scalar"
        )
        return fig

    @staticmethod
    def plot_all(metric_results: dict, plots_dir: Path):
        """
        Every metric plot (scalar metrics: _DEFAULT_METRICS). The Te x Hs maps
        only with 2 or more cases with wave parameters (one point otherwise).
        """
        Metric.plot_corr(metric_results, plots_dir)
        Metric.plot_phase_rose(metric_results, plots_dir)
        Metric.plot_spectrum(metric_results, plots_dir)
        n_waves = sum(1 for d in metric_results.values() if d.get("wave_params"))
        if n_waves >= 2:
            Metric.plot_grid(metric_results, plots_dir, _DEFAULT_METRICS)
        Metric.plot_stat(metric_results, plots_dir, _DEFAULT_METRICS)
        Metric.plot_scalar(metric_results, plots_dir, _DEFAULT_METRICS)
        Metric.plot_stat_case(metric_results, plots_dir)
