from source.function.name_utils import num_tag

"""
# -------------------------------------------------------------------------
# Name:            run_naming.py
# Description:     Names of the simulations of run_validate: run labels,
#                   wave group names and CSV prefixes. run_metric uses the
#                   same functions to find the CSVs again:
#                   <safe_name(csv_prefix)>_<safe_name(run_label)>.csv
#
# Author:          Antoine
# Date created:    12/2026
# Project:         wec_modeling_benchmark
# -------------------------------------------------------------------------
"""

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


def synthetic_group(ws: dict) -> str:
    """Group name of a synthetic wave: synthetic_<wave_type>_Hs<H>_Te<T>,
    e.g. synthetic_irr_Hs2p0_Te7p0 (for a regular wave Hs/Te are its H/T)."""
    return f"synthetic_{ws['wave_type']}_Hs{num_tag(ws['H'])}_Te{num_tag(ws['T'])}"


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
