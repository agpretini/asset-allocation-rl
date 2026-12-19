# Local publication export

This package prepares JSON for the static frontend. It reuses saved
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
with the default 8,000-episode Double Q configuration. At least 84 months are required.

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
Double Q reports carry `execution: modal_half_step_with_drift`. The model
follows halfway from the drifted weights to its modal target, and all strategies
pay 1.4% of turnover, including initial trades. Legacy reports use their
original cost conventions, including no fees for passive references. Prediction
publishes the modal strategic target. Sharpe is annualized with risk-free rate
zero. See `src/api/README.md` for evaluation details.

## Consistency and failures

The exporter checks source dataset dates, allocation weights, curve alignment
and agreement with reported returns. Strict JSON serialization finishes before
output files are created. Each invocation creates a separate directory and
writes `manifest.json` last; only a directory with that file is complete.
Write failures remove the incomplete directory and preserve previous exports.
If the process is forcibly killed, an unfinished directory without a manifest
may remain and can be removed.

## Prepare and activate releases (stage 3)

Exporting does not change what the web displays. After reviewing an export,
prepare an immutable copy and explicitly activate it. Example from repository
root (replace the example ID with the one printed by your export):

```bash
uv run python src/publication/releases.py prepare artifacts/publication/20261208T214309_8f141109
uv run python src/publication/releases.py activate 20261208T214309_8f141109
uv run python src/publication/releases.py list
uv run python web/serve.py
```

`prepare` validates all four payloads using `validation.py`, then copies only
their JSON to `web/data/releases/<release_id>/` through a temporary directory.
It never changes the active pointer. Repeating preparation of identical data
is safe; reusing an ID for different data is rejected. No model or raw market
data is copied, and no training or downloads run.

`activate` revalidates that prepared directory and atomically replaces
`web/data/current.json`. A failed validation, write or replacement leaves the
previous active release intact. Roll back with the same `activate` command
and a previous prepared ID. No version is overwritten or deleted.

The CLI's optional `--data-dir <directory>` goes **before** the subcommand and
selects an isolated release root. `list` marks the active release with `*`.

`current.json` contains `schema_version: 1`, `release_id`, and `activated_at`.
It is separate from the package's unchanged version-1 `manifest.json`. The
frontend reads the pointer once without caching, then reads the manifest and
three files under `/data/releases/<release_id>/`. Activation during that load
cannot mix versions. Reloading the page selects the new active release without
restarting the preview. Prepared versions must be treated as immutable;
retaining them keeps existing visits valid and enables rollback.

The preview uses `no-store` for the pointer and immutable caching for existing
versioned JSON. Vercel header configuration is packaged by `build_vercel.py`.
Generated exports and prepared data stay ignored by Git. A process killed
during preparation may leave a `.prepare-*` directory; it is never active and
can be removed. A process killed before pointer replacement leaves the previous
pointer intact. See `web/README.md` for local viewing. This stage does not
deploy the website publicly.

## Prepare Vercel output (stage 4, deployment deferred)

```bash
.venv/bin/python src/publication/build_vercel.py
```

`build_vercel.py` uses only stdlib and the shared validator. It snapshots the
active pointer and all prepared versions, then stages an explicit list of
public frontend files plus each release's four JSON files. Model files and
extra files are excluded. An invalid release fails before replacing the prior
build. It writes `.vercel/output/{config.json,static/}` without networking,
training, activation or a Vercel account. Rebuild after local activation to
change the packaged selection. See [Vercel preparation](../../docs/VERCEL.md)
for caching, local preview and future manual deployment.

To export a saved model ahead of activation, pass `--snapshot <run_id>`.
