# Roadmap & Known Gaps

This page tracks planned features, missing integrations, and known issues in HIVE.

---

## Priority

### fix title variable plot for validate
### implement fr_lin and fr_damp from validate

### 1. debug, verify raw data and check associate handle csv names and doc
### 2. nonlinear FK, diffracted wave, `n_wave_components` input from wave source to model, etc
### 3. implement robust test case

### 4. adapt code for multi wave gauge data (need Bona)
### 5. compute PI gains (need Bona)
### 6. for interpolation option, merge fe and fk
### 7. read plot option
### 8. synthetic wave output csv name same format as cfd_case
### 9. Metric.md
### 10. rename output scalar metric .csv file
### 11. add wave length to the wave processed file
### 12. separate metric and validate (add run_metric that compute metric from a validated case with plot options)

## Pipeline gaps

### 1. merge system identification to run_identify pipeline. Plan on reference dataset type (specific signal) (need report)
### 2. merge SINDY to run_identify pipeline (need report)
### 3. explanation on t_start and t_end, time vector decomposition and cleaning

---

## Technical matters

### 1. Wave prediction / forecast
### 2. No passivity enforcement
### 3. CWR larger than 1
### 4. Uncertainty quantification
