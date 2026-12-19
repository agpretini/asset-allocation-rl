# Prediction Layer

`next_allocation.py` separates `train_allocation_model` (training only) from
`predict_allocations` (inference from an existing Q-table, without training or
changing it). The existing `predict_next_allocation` and
`predict_next_allocations` functions compose these operations for research
callers. They produce a myopic latest-return reference and the published
Model B strategic allocation. The API uses the separate operations.

The published allocation is the deterministic modal target across all 286
possible starting portfolios for the current market state. Its `score` is the
modal share, not an expected return. The current user portfolio remains useful
for execution diagnostics, but does not change the published strategic target.

## Runner and configuration

Run the product entry point from repository root:

```bash
uv run python src/prediction/run_prediction.py
```

The only command-line option is:

```bash
--feature-mode {compact_regime,raw,normalized_binned,tercile_binned}
```

`compact_regime` is the default and the supported Model B product state. The
other modes remain research compatibility options and do not change the Model B
product contract.

Training parameters are intentionally not duplicated as CLI arguments. The
runner reads them from:

```text
src/config/double_q_model_b.yaml
```

The shared `config/models.py` loader reads `episodes`, `training_mode`
(`historical` or `synthetic`),
seed, learning rate and schedule, discount factor, epsilon schedule, and state
precision. The default is Double Q-learning with 8,000 synthetic episodes,
seed 42, a constant learning rate of 0.05, discount factor 0.95, and epsilon
decay 0.9995 toward a floor of 0.02. The previous trial 169 is available through
the named API configuration `selected_synthetic_model`. The public web
calculator can apply a half step from user-entered pre-trade weights.

The runner currently uses an equal-weight execution reference
`[0.25, 0.25, 0.25, 0.25]`. This reference is retained for myopic diagnostics;
the published Model B modal target itself is computed across all 286 origin
portfolios and therefore does not depend on that assumption.

The runner writes dated artifacts under `analysis/forecasts/standard/`:

- `allocation_prediction.csv`: the published Model B modal target.
- `allocation_predictions.csv`: modal target plus the myopic reference.
- `trained_model.json`: Q-table used for the forecast.
- `training_history.csv` and `prediction_metadata.json`: reproducibility data.

`resolve_q_values` exposes the existing exact/nearest-learned-state fallback
without changing the Q-table. The corrected research diagnostic reuses it and
`select_modal_model_b_action` to replay the exact published decision rule.
