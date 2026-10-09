# Getting Started

## Requirements

- environment **surrogate**
- A HydroSphere BEM pickle file (`r5.pkl` is the project default) placed under `source/models/bem/` for validation and/or identification  pipeline
- A reference raw dataset folder for placed under 'data/cfd/' for handle pipeline
- A reference handled dataset (`.csv`) for validation and identification pipeline placed under `data/handled/`
- A model (`.json`) for validation and/or identification pipeline placed under `source/models/` 

---

## Quick test run

All scripts are run as **modules** from inside the `code/` folder. A minimal test case is provided using `r5.pkl` as BEM model and `out_Case_65_20_120000_-430000_example` as raw reference dataset.
Run it with: 

```bash

# 1 — process CFD data
python -m script.run_handle_data --case example_cases.json

# 2 — validate models
python -m script.run_validate --case example_validate.json

# 3 — identify parameters
python -m script.run_identify --case example_identify.json
```

Outputs land in `data/handled/example_cases/` (handle data), `out/validated_case/example_validate/` (validate), or `models/example_identify/identification/` for identification results (identify). When repeating the test run again, a user command is required, choose `[1] erase and redo all`. More information is available in the [user manual](manual/pipeline_overview.md).

