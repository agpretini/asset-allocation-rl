# Backtesting Library

This package implements passive benchmarks, rule-based strategies, agent
backtests, split generation, feature-mode comparisons, and walk-forward
evaluation. It contains no output directories; analytical runners in
`analysis/` write the resulting reports. Synthetic walk-forward training fits
only the permitted pre-evaluation history, while validation and test paths are
always historical.

Legacy Q-learning evaluation uses `CostAwareFrozenPolicy`: it reads Model B's
market-only Q-values and selects `Q(m, a) - 0.014 × turnover(current, a)` while
keeping the Q-table immutable. Portfolio accounting still deducts the same
rebalance cost in the environment.

`holdout.py` provides `run_holdout_comparison` for `POST /analysis`. It selects
the latest standard walk-forward split, trains only on its train + validation
history, and evaluates a frozen Model B policy against both configured passive
benchmarks and the three existing rule-based strategies. The previous month's
state seeds the first holdout decision so all strategies cover exactly the same
24 monthly returns. The report includes compounded total return, annualized
Sharpe, existing performance metrics, and model-minus-baseline differences.

`include_curves=True` additionally returns `equity_curves`, with shared dates
and one portfolio-value array per strategy, including the initial 1.0 anchor
at the training cutoff. The publication exporter uses this to obtain metrics
and curves from the same backtest; the API's default response is unchanged.

`holdout.run_baselines` exposes the same five reference paths to the corrected
research search, preserving their cost conventions and exact evaluation dates.
Research compares execution and published-modal rules separately; it does not
change the API/publication report or production policy.

`modal.py` and `drift.py` implement Double Q historical execution and the
five references with common turnover fees. The same replay is used by the
research diagnostics and the operational holdout report.
