# Portfolio MDP

Research repository for monthly four-asset allocation with tabular Q-learning,
historical backtesting, and a regime-based synthetic market simulator.

## Repository Contract

- `src/` contains reusable production code, including dataset generation,
  training, and prediction entry points.
- `data/processed/` contains only the canonical monthly dataset.
- `analysis/` contains all generated analytical outputs and their topic runners.
- `experiments/` contains HPO and tracking runners; their results are written
  under `analysis/hyperparameter_search/`.
- `tests/` contains the pytest suite.
- `src/api/` exposes the local FastAPI service; `artifacts/` holds its
  Git-ignored model snapshots and predictions.

Start with [analysis/README.md](analysis/README.md) for results and with the
README in each `src` package for the production pipeline.

## Main Commands

```bash
uv sync
uv run pytest
uv run ruff check .
uv run python src/data/build_dataset.py
uv run python src/agents/train.py
uv run python analysis/baselines/run_benchmarks.py
uv run python analysis/walk_forward/run.py
uv run python experiments/hpo/run.py
```

The selected operational Model B configuration is documented and executed from:

```bash
caffeinate -i uv run python analysis/runs/run.py
```

It derives its destination from `run_label` in the selected-model YAML and
writes validation, test, policy, and forecast artifacts together. The current
selected run is `analysis/runs/model_b_synthetic_trial_169/`. Its August 2026
strategic Model B signal, from the July 2026 close, is 10% Argentine equities,
50% CEDEARs, 30% S&P 500, and 10% Gold; see its dated forecast directory for
the full decision record and assumptions.

## Local API and Docker

```bash
uv sync
uv run uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000/docs>. `POST /retrain` refreshes completed-month
data and trains Double Q with 8,000 episodes by default. A JSON body chooses another
configuration: `{"config":"selected_synthetic_model"}`. `POST /predict`
accepts `{"month":"2026-10"}`, uses the saved model without retraining, and
saves and logs the allocation. The requested month must immediately follow
the model's data cutoff. Retraining is synchronous; use one worker.

`POST /analysis` uses the saved dataset and configuration to train a separate
evaluation model before the latest standard 24-month holdout. It returns
compounded return, annualized Sharpe, other metrics, and comparisons against
the two passive and three rule-based baselines over the same monthly returns.
It requires a saved snapshot with at least 84 months and does not replace the
production model. Like retraining, analysis is synchronous.

```bash
docker build -t asset-allocation-rl .
docker run --rm --name asset-allocation-api \
  -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts" \
  asset-allocation-rl
```

Docker must be installed and running; no Docker account is required for this
local setup. The bind mount keeps model snapshots and predictions in the
repository after the container stops. See [API usage](src/api/README.md) for
request examples, configuration selection and error behavior.

## Local web frontend

After exporting a publication, start the static dashboard from repository root:

```bash
# Replace the example ID with the one printed by your export:
uv run python src/publication/releases.py prepare artifacts/publication/20261208T214309_8f141109
uv run python src/publication/releases.py activate 20261208T214309_8f141109
uv run python web/serve.py
```

Open <http://127.0.0.1:8080>. The frontend reads the explicitly activated
release, without running FastAPI or training. Exporting or preparing another
package does not change the active one. To roll back, activate a previous ID.
Reload the page to select the changed version; the server need not restart.
The **Asignación** tab shows monthly weights, asset icons, a capital calculator
and the historical return/Sharpe comparison. **Evolución** plots the six
exported strategy curves over the same dates, normalized to 100.

The frontend uses only local HTML/CSS/JavaScript/SVG, supports mobile and
keyboard interaction, and displays explicit loading/unavailable states instead
of fabricated data. See [frontend usage](web/README.md) for package selection,
checks and local operation. The public dashboard is available at
[asset-allocation-rl.vercel.app](https://asset-allocation-rl.vercel.app). Updates
are manual; see [Vercel deployment and local credentials](docs/VERCEL.md).

## Export publication data

After training through the local API, prepare a JSON package from its saved
snapshot:

```bash
uv run python src/publication/export.py
```

This writes a new directory under `artifacts/publication/` containing the
monthly allocation, holdout report, aligned equity curves and version-1
manifest. It reuses the saved model for inference and separately trains the
holdout evaluation policy; it does not download data or replace the production
model. Generated packages are ignored by Git. See
[the export contract](src/publication/README.md) for fields and output options.

## How the Model Works

The selected formulation is **Model B**, a tabular Q-learning allocation model.
At each month it observes a compact market regime, selects one of 286 discrete
four-asset target allocations, receives a CRRA utility reward, and updates its
Q-table from the observed transition.

The learned state is intentionally market-only (`compact_regime`):

- momentum leader: Argentine equities, CEDEARs, S&P 500, or Gold;
- momentum strength: low, medium, or high;
- USD/ARS monthly-change regime: low, medium, or high; and
- VIX regime: low, medium, or high.

This produces 108 possible market states (`4 × 3 × 3 × 3`) rather than a
separate learned state for every starting portfolio. The 286 target portfolios
are allocations on a 10% weight grid that sum to 100%.

The training reward is CRRA utility of the portfolio's **net** monthly return,
with relative risk aversion `gamma = 0.5`; rebalancing cost is charged through
turnover. Reporting is deliberately separate: CAGR, Sharpe, drawdown, and
other evaluation metrics use financial net returns, not utility.

At historical evaluation time, Model B keeps the actual portfolio outside the
learned state solely to price execution. It selects the target maximizing
`Q(market_state, target) − rebalance_cost(current, target)`. For a published
single allocation signal, the same decision is evaluated from all 286 permitted
origins and the deterministic modal target is returned. This makes the policy
interpretable while retaining rebalancing awareness.

## Synthetic Training

Synthetic episodes expand the experience available to Q-learning without
turning validation or test into simulations. For every training window, the
simulator is fitted only on the observations available in that window:

1. Historical VIX terciles define low-, medium-, and high-volatility regimes.
2. A smoothed Markov chain estimates how regimes transition month to month.
3. Each regime gets a regularized multivariate Student-t distribution (`nu=8`
   by default) over primitive monthly variables: log returns for the four
   assets, log change in USD/ARS, and log change in VIX.
4. A lazy, seeded generator samples one regime path and one return vector per
   month, reconstructs prices/USD-ARS/VIX, and passes them through the same
   causal feature and `StateBuilder` pipeline used by historical data.

The agent updates its Q-table from these streaming synthetic episodes, so tens
of thousands of episodes do not need to live in memory. No future historical
observations are used to fit the simulator or calculate state thresholds.

Validation remains a frozen-policy backtest on real validation observations;
test retrains from scratch on train plus validation and is evaluated only on
real test observations. The full-data forecast follows the same rule: it fits
the simulator only on data available at the signal date.

## Model B performance research

The corrected optimizer separates multi-seed validation selection from final
historical evaluation and compares execution/modal policies, gross/net returns
and all existing baselines. Start with a short pilot:

```bash
.venv/bin/python experiments/mode_comparison/run.py search --pilot
# Then use the output directory printed above:
.venv/bin/python experiments/mode_comparison/run.py evaluate RUTA
```

This never replaces the production model or web data. See
[research protocol](experiments/mode_comparison/README.md) for the long grid,
resuming, diagnostics and the limits of previously inspected test periods.
