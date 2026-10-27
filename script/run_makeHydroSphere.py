# %%  PACKAGE

from source.classes.HydroSphere import HydroSphere
from source.config import DATA_DIR, MODEL_DIR


"""
# -------------------------------------------------------------------------
# Name:            run_makeHydroSphere.py
# Description:     create HydroSphere object from the WAMIT output and save it
#                  for later use, with its plots
#
# Author:          Antoine
# Collaborator:
# Date created:    04/2026
# Data:            WAMIT output in data/bem/<name>/
# Project:         surrogate_hydro
#
# Inputs:
# - [name, r]: object name and radius
# - [rho, g, ulen]: density, gravity, WAMIT length scale (dimensionalisation)
# - [n_state, rad_tol]: radiation state space fit (max order, tolerance)
# - [mesh, n_phi, n_theta]: mesh flag and mesh parameters
#
# Outputs (source/models/bem/<name>/):
# - [<name>.pkl]: HydroSphere object
# - [<name>_*.png]: hydro coefficients, excitation (total vs FK + diffraction),
#   excitation IRF, radiation fit, PI gains, mesh
#
# Dependencies:
# - [HydroSphere.py]: HydroSphere class
#
"""

# %% INPUT

# buoy
name = "r5"
r = 5

# WAMIT output: data/bem/<name>/<name>.1, .3, .3fk, .3sc, _JR.3, _KR.1
wamit_dir = DATA_DIR / "bem" / name
rho = 1025
g = 9.81
ulen = 1.0

# radiation state space: orders 1..n_state tried, lowest stable order with
# fit error (NMSE) <= rad_tol kept (else the best stable fit)
n_state = 6
rad_tol = 1e-4

# mesh
mesh = True
n_phi = 40
n_theta = 40

# plots: shown on screen (always saved)
show_plots = True

# output saving: source/models/bem/<name>/<name>.pkl
out_path = MODEL_DIR / "bem"

# %% INITIALIZE HYDROSPHERE

HS = HydroSphere(
    name,
    r,
    wamit_dir,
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
