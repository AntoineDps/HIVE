# run_plot

2. links
3. model
4. solver
5. run_plot

Loads saved simulation CSVs from one or more `validate_case` output folders and plots them together. No simulation, no model loading, no HydroSphere needed.

Useful for overlaying results produced by different models, solvers, or interpolation settings without re-running anything.

---

## Run

```bash
python -m script.run_plot --case <name>.json
```

Config files `<name>.json` live in `inputs/read_case/`. The `output_name` field in the config becomes the output folder name under `outputs/read_case/`.

### rerun options

When the output folder already exists, the script prompts:

```
[1] erase and redo
[2] stop, do nothing
[3] load saved figures     — reopen existing .pkl plots interactively
```

### what it does

1. For each entry in `runs`, globs CSVs from `outputs/validate_case/<folder>/data/` using an optional filter pattern
2. Reconstructs `SimRun` objects from the matched CSVs
3. Plots all loaded runs together using `plot_options`
4. Saves output to `outputs/read_case/<output_name>/plots/`

---

## Input JSON config

```json
{
  "output_name": "comparison_linear_vs_viscous",
  "runs": [
    {"folder": "run_linear",  "filter": "*Hs2p0*.csv", "label": "linear"},
    {"folder": "run_viscous", "filter": "*Hs2p0*.csv", "label": "viscous"}
  ],
  "plot_options": {
    "states": true
  }
}
```

| Field | Type | Description |
|---|---|---|
| `output_name` | `string` | Name of the output folder under `outputs/read_case/` |
| `runs` | `list[dict]` | CSV sources to load and plot together. See [`runs` fields](#runs-fields) |
| `plot_options` | `dict` | Controls which plots to generate. See [`plot_options`](#plot_options) |

### `runs`

| Field | Type | Required | Description |
|---|---|---|---|
| `folder` | `string` | Yes | Subfolder name under `outputs/validate_case/` — typically the stem of the `run_validate` config used to produce it |
| `filter` | `string` | No (default `*.csv`) | Glob pattern applied inside `<folder>/data/` to select which CSVs to load |
| `label` | `string` | No | Display label for the loaded run(s). If the filter matches multiple CSVs, ` (1)`, ` (2)`, … is appended to keep them distinct. If omitted, the CSV filename stem is used |

All matched CSVs across all entries are plotted together on the same figure.

### `plot_options`

| Key | Type | Description |
|---|---|---|
| `"states"` | `bool` | Time series of displacement $x$ and velocity $\dot{x}$ |

---

## Output

```
outputs/read_case/<output_name>/
├── <name>.json       ← copy of the config used
├── run.log
└── plots/
    ├── *.png
    └── *.pkl         ← interactive figure snapshots
```
