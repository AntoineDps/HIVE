# Solver

Documents the solver entry used in `run_identify` and `run_validate` configs.

---

## input JSON config

```json
{
  "method": "rk4",
  "dt": 0.05,
  "interpolation": {
    "eta_hs": true,
    "fe":     true,
    "fk":     true
  }
}
```

| Field | Type | Default | Options / values | Description |
|---|---|---|---|---|
| `method` | `string` | `"rk4"` | `"euler"`, `"rk2"`, `"rk4"` | Integration method |
| `dt` | `float` | `0.05` | any positive float (s) | Fixed timestep |
| `interpolation` | `dict` | `{"fe": true, "eta_hs": true}` | keys: `"fe"`, `"fk"`, `"eta_hs"` — values: `true` / `false` | Sub-step interpolation flags passed to the model. `"fe"` interpolates the excitation force; `"eta_hs"` interpolates the wave elevation for hydrostatic correction |

## Notes

**dt mismatch** — if a solver `dt` differs from the CFD reference `dt` by more than 1 %, the script warns and asks to continue. Metrics are still computed via resampling, but accuracy may be reduced.