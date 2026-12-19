# Model B turnover and simulator audit

Run from the repository root. Pass the folder of a completed, non-pilot Model B
search. That folder supplies the dataset, settings and six saved test checkpoints.

```bash
.venv/bin/python analysis/diagnostics/model_b_turnover/run.py \
  analysis/hyperparameter_search/model_b_corrected_full_20261213T230307_66d4bafa
```

The results go to `results/` next to the script. Use `--output` to write a new
run elsewhere. The runner refuses to overwrite an existing output folder.

## Turnover

The experiment compares three predetermined policies using the same modal target
and the same start from equal weights. `monthly` implements the full target each
month. `half_step` moves halfway from the previous weights to that month's
target. `quarterly_target` holds the latest target for three months, starting
with the first decision of each window. These research rules allow intermediate
weights outside the model's discrete grid.

The six saved models are replayed in December 2024–November 2026, a period
already inspected. The runner checks that `monthly` reproduces their original
return, Sharpe and turnover. The second comparison uses the winning training
settings with only 500 episodes, over the same three historical validation
windows and with new seeds 123, 456 and 789. Those fits test sensitivity to
seeds and time windows at lower training budget. The periods were already used
for research and do not provide independent confirmation. The shortened fits
are exploratory and should not be interpreted as an 8,000-episode replication.

Portfolio accounting follows the existing convention: each month's return uses
the chosen target weights, with costs of 1.4% of the half-L1 distance between
successive targets. It does not model market-driven weight drift, so repeating
a target incurs zero turnover in this experiment. Passive references retain
their existing cost convention. `gross_timing_bps_per_month` decomposes each
policy's average monthly gross return relative to its own average weights
computed ex post. It is a diagnostic and uses information unavailable when trading.

## Simulator signal

Each window fits its simulator only on its training slice. By default, 100 new
simulated episodes per window use that fit. Both datasets use the existing causal
state features at month t matched to asset returns at t+1. `signal_by_level.csv`
shows simulated and real mean returns relative to the equal-weight cross-sectional
mean, with sample counts for each feature level. Empty historical groups stay blank.

For each feature individually, the audit picks the asset with the highest mean
simulated return in each level. It compares that rule with the asset that has the
highest unconditional simulated mean in that window. The policy is then applied
to actual validation months. `signal.csv` measures the difference in average
monthly return in basis points before costs and counts how often the choice
changes. This checks whether one-feature signals travel from simulation to history.
It does not test joint or multistep effects. Synthetic increments are measured on
the same episodes used to estimate the rules; the small historical samples should
be read as descriptive evidence.

`metrics.csv` and `paths.csv` retain the paired comparisons and all five baselines.
`protocol.json` records seeds, input hashes and run settings. The experiment runs
entirely locally with research outputs outside the model and publication paths.

## Replay with drift and new months

```bash
.venv/bin/python analysis/diagnostics/model_b_turnover/run_drift.py \
  analysis/hyperparameter_search/model_b_corrected_full_20261213T230307_66d4bafa \
  --output analysis/diagnostics/model_b_turnover/results_drift_next
```

This follow-up freezes the same six model checkpoints. It measures turnover as
half the sum of absolute weight changes from the portfolio immediately before
trading. Each post-trade weight grows by its own asset's return and is divided
by total portfolio growth to get the next pre-trade weight. Costs are paid from
portfolio value before the month's returns, proportionally across holdings.
The half step starts from the drifted portfolio each time. All five baselines
use the same fees and start at 25% per asset. Monthly fixed-weight baselines
pay for restoring their weights, and the 100% S&P 500 baseline trades only at
the start. Under this convention the baseline returns differ from the original
app metrics. The cost excludes trading within each modeled asset bucket.

`--as-of` defaults to the current Buenos Aires date. The runner keeps the
original dataset through November 2026 intact, and adds subsequent complete
months from the configured Yahoo tickers. It needs the original cutoff month's
prices to calculate the first new return. It rejects missing quotes instead of
imputing the new returns. Each portfolio carries holdings from historical replay
into the new months. The CSVs distinguish those months and omit annualized
statistics for samples shorter than 12 months. Results are local research output.
