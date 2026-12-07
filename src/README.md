# Production Source

This directory contains reusable implementation code. Entry points for the
canonical dataset, default agent training, and standard prediction are located
in `data/build_dataset.py`, `agents/train.py`, and
`prediction/run_prediction.py`, respectively. Analytical runners do not live
here; they belong under `analysis/`. Execute them directly as
`uv run python src/<package>/<entry_point>.py`.

`api/` provides the local FastAPI entry point. Its HTTP layer delegates to a
small service that calls the existing data and model functions and persists
local snapshots under `artifacts/`. See `api/README.md` for local and Docker
commands.

`POST /analysis` delegates holdout comparison to `backtesting/holdout.py`,
using the current model snapshot's data and saved training parameters.

`publication/export.py` prepares local JSON packages (monthly allocation,
holdout metrics, equity curves and manifest) for a future static frontend.
Run `uv run python src/publication/export.py`; see `publication/README.md` for
the versioned data contract. No HTTP server is needed to export.
