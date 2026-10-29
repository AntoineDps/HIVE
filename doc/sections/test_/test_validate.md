# Validate model test

The availabel validate model type test are listed and summarized in the table below: 

| test | description | input | model | .pkl |
|---|---|---|---|---|
| test 2 | physics-based model comparison | test_0_handle_case | "lin", "nl", "nlr_eta_z0", "nlr_eta_z0_x", "nlfk", "nlfk_x" | r5_m40.pkl |
| test 3 | cfd force-based model comparison | test_0_handle_case | "cfd_replay", "cfd_total", "cfd_residual" | r5_m40.pkl |
| test 4 | dt and solver type sensitivity analysis | synthetic wave | "lin syn" | r5_m40.pkl |
| test 5 | `nonlinear_eta_z0_x` | synthetic wave | "nlfk_x_mesh_10", "nlfk_x_mesh_20", "nlfk_x_mesh_40", "nlfk_x_mesh_60", "nlfk_x_mesh_80" | r5_m10, r5_m20, r5_m40, r5_m60, r5_m80.pkl |
| test 6 | `nonlinear_eta` | test_0_handle_case | "lin", "nlr_eta_z0", "nlfk" | r5_m40.pkl |
| test 7 | `nonlinear_eta` | synthetic wave | "nlfk_syn_ncomp_5", "nlfk_syn_ncomp_10", "nlfk_syn_ncomp_30", "nlfk_syn_ncomp_all" | r5_m40.pkl |

## test 2: physics-based model comparison

This test compare and validate the main physics-based WEC model using cfd case from test 0 as reference.  
!! input json
!! model.json

## test 3: cfd force comparison 

This test compare and validate non-physical models by using cfd reference data force directly into the solver. This is a way to compare the cfd solver to the environment solver.  
!! input json
!! model.json

## test 4: solver type and time step analysis

In this test, the impact of solver type and dt can be observed looking at convergence to a reference simulation with lowest dt and highest order solver in synthetic irregular wave.
!! input json
!! model.json

## test 5: mesh convergence for nonlinear FK

The buoy mesh convergence is studied here in term of resultant WEC dynamic using a nonlinear FK model. Note that the mesh convergence in perspective of the nonlinear FK force is tested, not to the hydrodynamic coef. Note also that this test require different .pkl bem model, holding the different mesh resolution (see run_makeHydroSphere.py). 
!! input json
!! model.json

## test 6: interpolation impact

The impact of interpolating the exogenous input to the model (wave elevation, linear excitation force, cfd based force) withint the solver substep is studied.  
!! input json
!! model.json

## test 7: number of considered wave component for nonlinear FK. 

This test  studies the impact of the number of wave component considered for the computation of nonlinear FK force. It is usefull to find a computation time / accuracy trade off.
!! input json
!! model.json
