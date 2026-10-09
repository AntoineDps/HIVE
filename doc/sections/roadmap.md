# Roadmap & Known Gaps

This page tracks planned features, missing integrations, and known issues in HIVE.

---

## Pipeline gaps

### 1. merge system identification to run_identify pipeline. Plan on reference dataset type (specific signal)
### 2. merge SINDY to run_identify pipeline
### 3. Wave prediction / forecast
### 4. Uncertainty quantification
### 5. implement robust test case
### 6. debug, verify raw data
### 7. immplement quick run exmaple case
### 8. add wave length to the wave processed file
### 9.
> ⚠️ **Known mismatch:** `Pi_gain._load_synthetic` currently passes `wave_type`, `duration`, and `d` to `Wave`, but `Wave.__init__` expects `type`, `t_end`, and has no `d` parameter. The two files are out of sync — this source type will raise a `TypeError` until one is updated to match the other.

---

## Technical matters

### 1. No passivity enforcement
