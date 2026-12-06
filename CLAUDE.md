# HIVE — instructions for Claude

HIVE: Python research framework to model, identify and validate a heaving-sphere wave energy
converter against CFD. Human documentation is in `doc/sections/` (mkdocs). Read it rather than
guessing: start with `doc/sections/manual/pipeline_overview.md` (pipelines, folders, outputs).

## Running code
- Conda env `surrogate`. Run from this folder (repo root) as modules: `python -m script.run_<x> --case <name>.json`.
- Scripts ask `input()` when the output folder exists: answer non-interactively with `echo 1 | ...` (1 = erase and redo).
- `run_handle_data`, `run_validate`, `run_identify` and `run_metric` save and close their figures (no `plt.show()`, except the "load saved figures" rerun option); other scripts and `HydroSphere` still call `plt.show()`: set `MPLBACKEND=Agg` when running unattended.
- No test suite or linter. Verification = rerun the matching documented test case (`doc/sections/test_/`) and compare with outputs from `main`.

## Rules
- **Never modify anything in `data/`** (raw and handled CFD data). Do not run `script.run_handle_data` (it writes to `data/handled/`) without explicit permission.
- Input JSON is strict (every key present, `null` = none). Adding a key means updating the script's key list, every JSON in `inputs/`, and the docs.
- Paths come from `source/config.py`; never hard-code paths.
- Never edit `doc/site/` (build output). When behaviour, config keys or outputs change, update `doc/sections/`.
- Do not touch legacy code unless asked: `source/classes/old/`, `script/to_update/`, `script/run_sindy*.py`, `*.m`.
- Work on a `claude*` branch, never on `main`. Commit freely on `claude*` branches (enforced by `.claude/hooks/guard_commit.sh`); never push, merge or commit elsewhere without the user's OK. Small diffs, one fix per commit, no unrelated reformatting.
- Review findings are hypotheses: show evidence + proposed fix; the user decides fix / intended / later.
- For physics/numerics changes, state the expected effect on results and which test case verifies it.

## Intentional behaviour (do not flag as bugs)
<!-- Filled from review triage, e.g. "- Radiation warm-up >= 30 s in Model.py: intended." -->
- `run_identify` requires a base model with BEM data for every scheme (no `"none"`).
- `doc/site/` is tracked in git on purpose (alongside `gh-pages`).
- The repo lives in OneDrive on purpose (data backup, data next to the code); GitHub `origin` is the code backup.

## On hold (known bugs, listed in `doc/sections/roadmap.md` "Known bugs"; do not fix unless asked)
- `Linear_si.py` / `vectfit.py` (`linear_si` scheme): never run, needs data first.
- `script/run_plot.py`: stand-by, not used.
