# Double Q-learning comparison

Run from the repository root using the completed Model B optimization as input.

```bash
.venv/bin/python analysis/diagnostics/model_b_double_q/run.py \
  analysis/hyperparameter_search/model_b_corrected_full_20261213T230307_66d4bafa
```

The comparison holds the market state, allocation grid, synthetic episode
stream, training budget, reward and evaluation policy constant across agents.
It uses 500 episodes per fit by default, three earlier validation windows and
seeds 123, 456 and 789. The earlier search winner used 8,000 episodes. Use
`--episodes` to set a different budget and `--output` to write a new result
folder. The historical windows have already been inspected. The final
24-month test is excluded and the comparison does not select a model for the app.

Both agents execute half of the modal recommendation from the portfolio's
actual pre-trade weights, with drift and fees applied as in `model_b_turnover`.
The benchmark `fixed_train` picks one of the same 286 weight vectors by the
highest compounded net training return. It rebalances to those fixed weights
monthly during validation. It uses the same fee rate and starting weights as
all other strategies. The other five baselines are the existing repo references.

Generated results include metrics, positions and the input protocol under
`results/`. The deployment configuration stays separate from this experiment.
