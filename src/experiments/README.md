# Experiment Library

Reusable HPO grid-search and filesystem-tracking utilities live here. CLI
runners live in the top-level `experiments/` directory and write analytical
artifacts to `analysis/hyperparameter_search/`.

`model_b.py` composes existing training, policies, baselines and metric functions
for frozen execution/modal diagnostics. Gross/net reports replay the same
actions. `model_b_search.py` owns validation-only multi-seed selection,
checkpoints, the frozen winner and a separate final historical evaluation.
The CLI remains `experiments/mode_comparison/run.py`; its README defines the
score and chronology. `optimizer.py` and the old generic HPO runner remain
legacy exploratory utilities; their test-ranked results are not independent
performance evidence. No search promotes a model or updates public data.

`model_b_turnover.py` reuses the modal policy and backtest accounting to compare
fixed execution rules and audit next-month simulator signals. Run it with
`analysis/diagnostics/model_b_turnover/run.py` and see its adjacent README.
`backtesting/drift.py` implements the follow-up replay with marked-to-market
pre-trade weights and the same transaction-cost convention for all strategies.
The runner is `analysis/diagnostics/model_b_turnover/run_drift.py`.
