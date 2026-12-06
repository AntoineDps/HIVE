# run_makeHydroSphere

Builds a `HydroSphere` object, the BEM data of the sphere, from a WAMIT run and saves it as a pickle with its plots. Every model (`body.hydro_sphere_pkl` in [Model](model.md)) and `run_handle_data` (linear forces of the CFD cases) read this pickle.

---

## Run

```bash
python -m script.run_makeHydroSphere
```

There is no JSON config: the inputs are set at the top of `script/run_makeHydroSphere.py` (section `INPUT`). Run it once per WAMIT output and mesh. An existing pickle of the same name is overwritten.

**Rebuild the pickles after a change of `HydroSphere`**: a pickle stores the object as it was computed. For example, the radiation passivity enforcement (12/2026) only applies to pickles built after it.

---

## Inputs

| Variable | Description |
|---|---|
| `name_input` | WAMIT run name: files `data/bem/<name_input>/<name_input>.1`, `.3`, `.3fk`, `.3sc`, `_JR.3`, `_KR.1` |
| `name_output` | Pickle name, e.g. `r5_m40`: the name models use in `hydro_sphere_pkl`. Several outputs can come from one WAMIT run (e.g. one per mesh: `r5_m20`, `r5_m40`) |
| `r` | Sphere radius [m] |
| `rho`, `g` | Water density [kg/m³], gravity [m/s²]: dimensionalisation, mass, stiffness |
| `ulen` | WAMIT length scale `ULEN` (dimensionalisation) |
| `water_depth` | Water depth of the WAMIT run [m], or `"deep"`. The models use it for the wave kinematics (dispersion relation, pressure profile) so that they match the BEM |
| `n_state` | Maximum order tried for the radiation state space |
| `rad_tol` | Radiation fit tolerance (NMSE): the lowest stable order reaching it is kept, else the best stable fit |
| `mesh` | `True`: build the panel mesh (needed by the panel force terms, `_x` options and `pressure_field`) |
| `n_phi`, `n_theta` | Mesh divisions in azimuth and elevation |
| `show_plots` | Show the plots on screen (they are always saved) |

---

## What it does

1. Reads the WAMIT output: added mass \(A(\omega)\), radiation damping \(B(\omega)\), excitation (total, Froude-Krylov, diffraction), and dimensionalises it.
2. Fits the radiation state space \((A_r, B_r, C_r, D_r)\) to the radiation kernel, then checks and, if needed, enforces its passivity (see [Radiation passivity](model.md#radiation-passivity)). The result is printed.
3. Computes the excitation impulse response functions (total, Froude-Krylov, diffraction).
4. Computes the mass (half the displaced sphere, \(m = \rho\,\tfrac{2}{3}\pi r^3\)), hydrostatic stiffness \(K = \rho g \pi r^2\), natural period, and the complex-conjugate PI gains \(K_p(\omega), K_i(\omega)\).
5. Optionally builds the panel mesh (capytaine).
6. Saves the pickle and the plots.

---

## Outputs

```
source/models/bem/<name_output>/
├── <name_output>.pkl                   ← HydroSphere object
├── <name_output>_hydro_coef.png        ← added mass and radiation damping
├── <name_output>_excitation_coef.png   ← excitation: total vs Froude-Krylov + diffraction
├── <name_output>_excitation_irf.png    ← excitation impulse responses
├── <name_output>_radiation.png         ← radiation state-space fit
├── <name_output>_pi_gains.png          ← optimal PI gains vs period
└── <name_output>_mesh.png              ← panel mesh (if mesh = True)
```
