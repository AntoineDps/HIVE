import json
import logging

import h5py
import numpy as np

from source.config import DATA_DIR

"""
# -------------------------------------------------------------------------
# Name:            run_mat2cfd.py
# Description:     convert wave basin simulations (.mat, MATLAB 7.3) into the
#                  CFD raw data format read by run_handle_data
#
# Author:          Antoine
# Date created:    10/2026
# Project:         wec_modeling_benchmark
#
# Inputs:
# - [mat_dir/**/*.mat]: .mat files in mat_dir or in its sub-folders (e.g.
#   mat_dir/out_Case_Rxx_xxx/<file>.mat), one simulationData struct per file:
#     gauges.time (1 x N), gauges.elevation (n_gauges x N), gauges.x_positions
#     (n_gauges x 1), metadata.caseID / waterDepth / waveHeight / wavePeriod,
#     BodyMotion and Forces (empty: empty basin)
# - [tag]: tag of the case folders
# - [x_ref]: x position of the reference gauge (body position) [m]
#
# Outputs (data/cfd/out_Case_<T>_<H>_<tag>/, T and H from the metadata, e.g.
# out_Case_66_20_emptybasin; no PTO gains: wave-only case):
# - [wg0.csv]: Part;Time_s_;Elevation_0_m_;Elevation_1_m_;...  (sep ";", same
#     header as the original CFD wave gauge files; Part = row number)
#     Elevation_0_m_ = gauge at x_ref (reference, used for the sea state),
#     Elevation_1_m_ ... = the other gauges in increasing x
# - [wg_positions.csv]: gauge;x_m_ -- x relative to x_ref (gauge 0 at x = 0)
# - [metadata.json]: source file and metadata of the .mat (traceability)
#
# Handle config of these cases: "T" and "H" as in the metadata (floats,
# e.g. 6.6 and 2.0), "damping": null, "stiffness": null, "tag": <tag>
# -------------------------------------------------------------------------
"""

from source.function.log_utils import setup_logging  # noqa: E402

setup_logging()  # before any capytaine import, see log_utils
log = logging.getLogger(__name__)

# %% INPUT

mat_dir = DATA_DIR / "mat" / "emptybasin"
tag = "emptybasin"
x_ref = 0.0
out_dir = DATA_DIR / "cfd"


# %% FUNCTIONS


def read_mat(path):
    """simulationData of a MATLAB 7.3 file -> t, eta (n_gauges x N), x, metadata."""
    with h5py.File(path, "r") as h:
        sd = h["simulationData"]
        g, m = sd["gauges"], sd["metadata"]
        t = g["time"][()].ravel()
        eta = g["elevation"][()].astype(float)
        x = g["x_positions"][()].ravel()
        meta = {k: float(m[k][()].ravel()[0]) for k in m}
    if eta.shape != (len(x), len(t)):
        raise ValueError(
            f"{path.name}: elevation {eta.shape} vs {len(x)} gauges x {len(t)} samples"
        )
    return t, eta, x, meta


def case_folder(T, H):
    """Same rule as DataHandle.case_names: str(T), str(H) without the dot."""
    return "_".join(
        [
            "out",
            "Case",
            str(float(T)).replace(".", ""),
            str(float(H)).replace(".", ""),
            tag,
        ]
    )


# %% CONVERT

files = sorted(mat_dir.rglob("*.mat"))
if not files:
    raise FileNotFoundError(f"No .mat file in {mat_dir} or its sub-folders")
log.info("Found %d .mat file(s) in %s", len(files), mat_dir)

done = {}
for path in files:
    src = path.relative_to(
        mat_dir
    ).as_posix()  # e.g. out_Case_R01_xxx/simulation_data.mat
    t, eta, x, meta = read_mat(path)
    T, H = meta["wavePeriod"], meta["waveHeight"]
    name = case_folder(T, H)
    if name in done:
        raise ValueError(
            f"{src} and {done[name]} have the same T, H -> same folder {name}"
        )
    done[name] = src

    # reference gauge first, then the others in increasing x
    i_ref = np.flatnonzero(np.isclose(x, x_ref))
    if len(i_ref) != 1:
        raise ValueError(
            f"{src}: no single gauge at x_ref = {x_ref} (x = {x.tolist()})"
        )
    order = [int(i_ref[0])] + [i for i in np.argsort(x) if i != i_ref[0]]

    folder = out_dir / name
    if folder.exists():
        log.warning("%s exists: overwritten", folder)
    folder.mkdir(parents=True, exist_ok=True)

    header = ";".join(
        ["Part", "Time_s_"] + [f"Elevation_{j}_m_" for j in range(len(order))]
    )
    np.savetxt(
        folder / "wg0.csv",
        np.column_stack([np.arange(len(t)), t, eta[order].T]),
        delimiter=";",
        header=header,
        comments="",
        fmt=["%d", "%.10g"] + ["%.7g"] * len(order),
    )
    np.savetxt(
        folder / "wg_positions.csv",
        np.column_stack([np.arange(len(order)), x[order] - x_ref]),
        delimiter=";",
        header="gauge;x_m_",
        comments="",
        fmt=["%d", "%.6g"],
    )
    with open(folder / "metadata.json", "w") as f:
        json.dump({"source": src, **meta, "x_ref": x_ref}, f, indent=2)

    log.info(
        "%s -> %s  (caseID %d, T=%s H=%s depth=%s, %d gauges, %d samples, dt=%.3f)",
        src,
        name,
        meta["caseID"],
        T,
        H,
        meta["waterDepth"],
        len(x),
        len(t),
        t[1] - t[0],
    )

log.info("Converted %d file(s) into %s", len(done), out_dir)
