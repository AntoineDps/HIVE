# Model

Defines the parameter, structure of force variant of the model. Consumed by `run_identify` and `run_validate`.

Config files `model.json` lives in `source/model/<name>/`.

---

## JSON config

```json
{
  "name": "linear_sphere_r5",
  "body": {
    "rho": 1025,
    "g": 9.81
  },
  "force_terms": {
    "restoring":  "linear",
    "radiation":  "state_space",
    "excitation": "linear_conv",
    "drag":       null
  },
  "identified": {
    "c_v": 14.2
  }
}
```

| Field | Type | Required | Description |
|---|---|---|---|
| `name` | `string` | Yes | folder name containing ´model.json´ |
| `body` | `dict` | No | Physical constants. Mass, radius, and hydrostatic stiffness come from `HydroSphere` which load BEM data and is saved as .pkl. This is not described in this documentation. |
| `force_terms` | `dict` | Yes | Composable force model — see [`force_terms`](#force_terms) |
| `identified` | `dict` | No | Parameters written back by `run_identify`. Required if `drag: "viscous"` |

### `force_terms`

| Field | Type | Default | Options / Values | Description |
|---|---|---|---|---|
| `restoring` | `string\|null` | `null` | `"linear"` — `F = −S·x`, linear stiffness from HydroSphere (`fb_lin`) | Hydrostatic restoring force |
| | | | `"nonlinear"` — `F = Vs(x)·ρg − mg`, nonlinear buoyancy at flat still water (`fb_nl`) | |
| | | | `"nonlinear_eta"` — same with `η(t)`, free-surface elevation included in submergence depth (`fb_nl_eta`) | |
| `radiation` | `string\|null` | `null` | `"state_space"` — remainder-form: `F = −(Cr·z + Dr·ẋ)`, matrices from HydroSphere, `ma_inf` folded into LHS | Radiation damping and added mass. States init at zero — first ~30 s discarded (`t_warmup`) |
| `excitation` | `string\|null` | `null` | `"linear_conv"` — linear convolution `fe = IRF * η`, IRF from HydroSphere (`fe_lin`) | Incident wave excitation. IRF margins clipped automatically (`t_warmup`, `t_causal`) |
| | | | `"fk_nonlinear"` — nonlinear Froude-Krylov, integrates wave pressure over instantaneous wetted surface (`f_fk`). Requires `make_mesh()` on HydroSphere. Wave decomposed by FFT into top-50 `(A, ω, k, φ)` components | |
| `drag` | `string\|null` | `null` | `"viscous"` — `F = −c_v · \|ẋ\| · ẋ`, Morison-type drag (`f_visc`). Requires `identified.c_v` | Optional viscous drag |

## Notes

**Time margins** — `t_warmup` and `t_causal` are derived automatically from the BEM IRF data of each loaded model and are **not** JSON inputs. The most conservative values across all models are applied uniformly to clip every simulation before metric computation.