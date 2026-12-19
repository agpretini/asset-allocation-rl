# Local allocation API

`main.py` validates HTTP requests and delegates to `service.py`. The service
coordinates existing data, training and prediction functions; model logic stays
in `prediction/next_allocation.py`, `agents/`, and `backtesting/`.

From the repository root:

```bash
uv sync
uv run uvicorn api.main:app --app-dir src --host 127.0.0.1 --port 8000 --workers 1
```

Open <http://127.0.0.1:8000/docs> to try the endpoints.

## Retrain

```bash
curl -X POST http://127.0.0.1:8000/retrain
curl -X POST http://127.0.0.1:8000/retrain \
  -H 'Content-Type: application/json' \
  -d '{"config":"selected_synthetic_model"}'
```

The optional body selects a YAML filename in `src/config/`, without its
extension. The default is `double_q_model_b` with 8,000 synthetic episodes and
`compact_regime`. The example explicitly selects the previous Q-learning model. To expose another trial, save its
fixed parameters as another operational YAML; HPO search-space files are not
individual model configurations.

Retraining downloads Yahoo data through the last completed calendar month in
Buenos Aires, checks that the requested close exists, and trains from scratch.
It does not run HPO, backtests, or analytical reports. The request waits for
training to finish; the default training can take considerable time.

A successful run saves an immutable snapshot of the Q-table, dataset and
configuration, then atomically updates `artifacts/model/current.json`.
Training or save failures leave the previous model available. Old snapshots
remain local so saved predictions retain their model reference.

The named YAML also selects the training algorithm. Existing configs use
tabular Q-learning by default. Sending `{"config":"double_q_model_b"}`
explicitly trains and activates Double Q-learning through the same endpoint.
Prediction reads the selected snapshot with the existing interface. The
web calculator applies the half step when the user enters current weights.

## Predict

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"month":"2026-10"}'
```

Use the month immediately after the saved model's `dataset_end`; the example
requires a model through September 2026. Other months are rejected. Prediction
loads the saved model and its data without downloading or retraining. The
published Model B target remains the deterministic mode across all 286 origin
portfolios, with the lowest action ID breaking ties.

The response includes `allocation` (fractions summing to one), prediction
diagnostics, model metadata, `file`, and `message`. A unique JSON file is saved
for each request under `artifacts/predictions/`. The server logs the allocation
and `se guardo el archivo {ruta/nombre} con la prediccion`.

HTTP 422 indicates an invalid configuration, month or dataset; HTTP 409 means
no model exists yet or another operation is running. Unexpected failures return
HTTP 500 and are recorded by Uvicorn. Run exactly one worker: the in-process
lock rejects overlapping requests instead of queuing expensive training.

## Holdout analysis

```bash
curl -X POST http://127.0.0.1:8000/analysis
```

First run `/retrain`. Analysis uses the current snapshot's dataset and saved
training/simulation parameters, without downloading data or changing the
production model. It trains a separate evaluation policy on the 48 training
plus 12 validation months preceding the latest complete 24-month test window
returned by the repository's walk-forward splitter (12-month step). At least
84 consecutive months are required. The latest split can end before the
dataset's final month; the response explicitly reports both dates.

The response includes `training_start/end`, `holdout_start/end`,
`holdout_months`, and `results` with one row per strategy: `model_b`, `sp500`,
`sp500_gold_50_50`, `equal_weight`, `momentum`, and `inverse_volatility`.
`total_return` is compounded return over the entire holdout (0.25 means 25%);
`final_value` starts from 1.0. CAGR and annualized Sharpe use the existing
metrics, with annual risk-free rate 0. For Double Q, the model applies a half
step from drifted holdings toward the modal target. All five references use
the same drift and turnover fees of 1.4%, including the initial trades.
Legacy Q-learning snapshots keep their original accounting. The report
identifies the Double Q rule as `execution: modal_half_step_with_drift`.
`model_minus_baselines` reports metric differences.

Every strategy covers the same 24 return months. Market features use only
information through the previous month. The evaluation Q-table stays frozen.
`/predict` publishes the modal target. The historical window has already been
examined in research.

Analysis is a synchronous POST because the separate evaluation model trains
with 8,000 episodes by default. It shares the
single-operation lock and returns HTTP 409 if no snapshot exists or the server
is busy, or HTTP 422 if history is too short. The report is returned as JSON;
it does not write analytical files.

## Docker

Install Docker with its engine running. A Docker account is not needed to build
and run this local image. From the repository root:

```bash
docker build -t asset-allocation-rl .
docker run --rm --name asset-allocation-api \
  -p 127.0.0.1:8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts" \
  asset-allocation-rl
```

Use the same endpoints and documentation URL. The bind mount preserves models
and predictions in the repository when the container is removed. Downloads
require internet access during retraining; there is no external hosting or
database. Stop the server with Ctrl+C.
