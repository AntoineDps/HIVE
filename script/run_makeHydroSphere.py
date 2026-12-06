# %%  PACKAGE

from source.classes.HydroSphere import HydroSphere
from source.config import DATA_DIR, MODEL_DIR
from source.function.log_utils import setup_logging

setup_logging()  # HydroSphere reports (checks, passivity) go to the log


"""
# -------------------------------------------------------------------------
# Name:            run_makeHydroSphere.py
# Description:     create HydroSphere object from the WAMIT output and save it
#                  for later use, with its plots
#
# Author:          Antoine
# Collaborator:
# Date created:    04/2026
# Data:            WAMIT output in data/bem/<name_input>/
# Project:         surrogate_hydro
#
# Inputs:
# - [name_input, name_output, r]: WAMIT folder/file name, output (pkl) name,
#   radius. Several outputs from one WAMIT run, e.g. meshes: r5_m20, r5_m40
# - [rho, g, ulen]: density, gravity, WAMIT length scale (dimensionalisation)
# - [water_depth]: water depth of the WAMIT run [m] or "deep" (wave kinematics
#   of the models: dispersion relation, pressure profile)
# - [n_state, rad_tol]: radiation state space fit (max order, tolerance)
# - [mesh, n_phi, n_theta]: mesh flag and mesh parameters
#
# Outputs (source/models/bem/<name_output>/):
# - [<name_output>.pkl]: HydroSphere object
# - [<name_output>_*.png]: hydro coefficients, excitation (total vs FK + diffraction),
#   excitation IRF, radiation fit, PI gains, mesh
#
# Dependencies:
# - [HydroSphere.py]: HydroSphere class
#
"""

# %% INPUT

# buoy
name_input = "r5_wd45"
name_output = "r5_wd45_m40"
r = 5

# WAMIT output: data/bem/<name_input>/<name_input>.1, .3, .3fk, .3sc, _JR.3, _KR.1
wamit_dir = DATA_DIR / "bem" / name_input
rho = 1025
g = 9.81
ulen = 1.0
water_depth = 45  # water depth, or "deep"

# radiation state space: orders 1..n_state tried, lowest stable order with
# fit error (NMSE) <= rad_tol kept (else the best stable fit)
n_state = 6
rad_tol = 1e-4

# mesh
mesh = True
n_phi = 40
n_theta = 40

# plots: shown on screen (always saved)
show_plots = False

# output saving: source/models/bem/<name_output>/<name_output>.pkl
out_path = MODEL_DIR / "bem"

# %% INITIALIZE HYDROSPHERE

HS = HydroSphere(
    name_input,
    name_output,
    r,
    wamit_dir,
    water_depth,
    rho=rho,
    g=g,
    ulen=ulen,
    n_state=n_state,
    rad_tol=rad_tol,
)

if mesh:
    HS.make_mesh(n_theta, n_phi)

# %% SAVE OBJECT AND PLOTS

folder = HS.save(out_path)
HS.plot_all(save_dir=folder, show=show_plots)
