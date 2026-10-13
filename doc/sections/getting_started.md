# Getting Started

## Requirements

- environment **surrogate**
- A HydroSphere BEM pickle file (`r5.pkl` is the project default) placed under `source/models/bem/` for validation and/or identification  pipeline
- A reference raw dataset folder for placed under 'data/cfd/' for handle pipeline
- A reference handled dataset (`.csv`) for validation and identification pipeline placed under `data/handled/`
- A model folder with model definition (`.json`) for validation and/or identification pipeline placed under `source/models/` 

---

## Quick start example

All scripts are run as **modules** from inside the `code/` folder. A minimal test case is provided using `r5.pkl` as BEM model and `out_Case_65_20_120000_-430000_example` as raw reference dataset. When repeating the test run again, a user command is required, choose `[1] erase and redo all`. More information is available in the [user manual](manual/pipeline_overview.md).

### Process raw CFD data

The example_cases.json handle and process two raw CFD simulation. Run it with: 

```bash

python -m script.run_handle_data --case example_cases.json
```

Outputs land in `data/handled/example_cases/`. When repeating the test run again, a user command is required, choose `[1] erase and redo all`. More information is available in the [user manual](manual/pipeline_overview.md).

The accumulated absorbed energy time serie is shown below: 
![Accumulated energy](figures/energy_accum.png)

### Viscous drag identification

The example_identify.json identify a viscous drag for possible method (type) and search type, over the two previous CFD cases from example_cases. Run it with: 

```bash

python -m script.run_identify --case example_identify.json
```

Outputs land in `source/models/example_identify/` for identification results. When repeating the test run again, a user command is required, choose `[1] erase and redo all`. More information is available in the [user manual](manual/pipeline_overview.md).

One response time serie is shown below: 
![Response timeseries](figures/viscous_id_timeseries.png)

### Validation

This example_validate.json validate and compare two model, linear and augmented with viscous drag, against the reference data from the two previous CFD case from example_cases. One synthetic wave is also used to run the model. Run it with: 

```bash

python -m script.run_validate --case example_validate.json
```

Outputs land in `out/validated_case/example_validate/`. 

The scalar metric is shown below: 
![Scalar metric](figures/metric_scalar.png)




