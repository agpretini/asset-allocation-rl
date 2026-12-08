# Local publication export

This package prepares JSON for the future static frontend. It reuses saved
inference and the existing holdout comparison; it contains no model logic.

From repository root, after a successful `/retrain`:

```bash
uv run python src/publication/export.py
# Optional output root; each export creates a new child directory:
uv run python src/publication/export.py --output-dir /tmp/allocation-publications
```

`--artifacts-dir` optionally selects another local artifacts root containing
`model/current.json`; it defaults to this repository's `artifacts/` directory.

By default, a package is written to `artifacts/publication/<release_id>/`.
The command reads the current snapshot once, uses its model for the monthly
signal and its saved parameters for a separate pre-holdout training. There are
no downloads, production retraining, API requests, or changes to source model
files. Holdout evaluation still trains locally and can take considerable time
with the selected 54,000-episode configuration. At least 84 months are required.

## JSON contract, version 1

All four files belong to one export. Returns and weights are fractions (0.25
means 25%); dates use `YYYY-MM-DD`, months use `YYYY-MM`, and timestamps include
a timezone. Numeric data must be finite JSON numbers, never NaN or Infinity.

| File | Fields |
| --- | --- |
| `manifest.json` | `schema_version` (1), `release_id`, `created_at`, `model_id`, `model_metadata`, `source_sha256`, `files` |
| `prediction.json` | `month`, `allocation` (`arg`, `ced`, `sp500`, `gold`), `prediction` (the existing modal Model B signal and diagnostics) |
| `holdout.json` | `split_id`, `training_start/end`, `holdout_start/end`, `holdout_months`, `risk_free_rate`, `results`, `model_minus_baselines` |
| `equity-curves.json` | `dates` (one shared date array), `series` (strategy name → aligned portfolio-value array) |

`files` maps `prediction`, `holdout`, and `equity_curves` to relative filenames
within this package. `model_id` is the local snapshot directory name, not a
filesystem path. `model_metadata` preserves the saved configuration, feature
mode, training timestamp, dataset boundaries, and simulation parameters.
`source_sha256.model` and `.dataset` identify the exact source model and parquet
file. The package does not include the Q-table or raw market history.

Each `results` row has `strategy`, `kind`, `cagr`, `volatility`, `sharpe`,
`sortino`, `maximum_drawdown`, `average_turnover`, `final_value`, and
`total_return`. Comparison rows identify `baseline` and contain
`model_minus_<metric>` for the six standard metrics plus `total_return`.

Each equity series starts at 1.0 on `training_end`, followed by the 24 holdout
month-end values. Thus each array has 25 points; the initial anchor is not an
extra return month. Its final value equals the corresponding report's
`final_value`, and its growth from 1.0 equals `total_return`.

The signal month follows the snapshot's dataset cutoff. The holdout is the
latest complete standard walk-forward split and may end before that cutoff.
It is a frozen cost-aware execution backtest; prediction publishes the modal
strategic target. Sharpe is annualized with risk-free rate zero. Passive
baselines retain their no-cost convention; model/rule-based strategies deduct
the existing turnover costs. See `src/api/README.md` for evaluation details.

## Consistency and failures

The exporter checks source dataset dates, allocation weights, curve alignment
and agreement with reported returns. Strict JSON serialization finishes before
output files are created. Each invocation creates a separate directory and
writes `manifest.json` last; only a directory with that file is complete.
Write failures remove the incomplete directory and preserve previous exports.
If the process is forcibly killed, an unfinished directory without a manifest
may remain and can be removed.

Generated exports stay ignored by Git. The stage-2 frontend consumes a package
using `uv run python web/serve.py`, which maps its files to `/data/` without
copying them. See `web/README.md`. Atomic public releases and deployment follow
in later stages.
