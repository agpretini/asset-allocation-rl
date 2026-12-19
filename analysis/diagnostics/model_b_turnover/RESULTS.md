# Model B turnover and simulator findings

The half-step rule reduced turnover and improved net return and Sharpe for all
three 8,000-episode checkpoints over December 2024–November 2026. It still fell
short of inverse volatility and of the S&P 500 on Sharpe in every seed. Keep
it as an experimental variant for later evaluation.

| Checkpoint | Target rule | Net return | Sharpe | Monthly turnover | Cost drag |
| --- | --- | ---: | ---: | ---: | ---: |
| 8,000 episodes | Monthly | 5.64% | 0.222 | 44.72% | 17.08 pp |
| 8,000 episodes | Half-step | 17.35% | 0.510 | 20.21% | 8.21 pp |
| 8,000 episodes | Quarterly target | 13.15% | 0.378 | 14.03% | 5.58 pp |
| 54,000 episodes | Monthly | 10.89% | 0.383 | 46.39% | 18.54 pp |
| 54,000 episodes | Half-step | 15.83% | 0.548 | 20.57% | 8.19 pp |
| 54,000 episodes | Quarterly target | 11.08% | 0.370 | 16.53% | 6.36 pp |
| Baseline | Inverse volatility | 30.26% | 1.037 | 3.25% | 1.43 pp |

Model rows are means of per-seed metrics. The half-step rule only improved
Sharpe in one of the three 54,000-episode checkpoints despite improving the
mean. The quarterly target reduced turnover further but had a lower return
and Sharpe than half-step on average for both sets of checkpoints.

Across the nine shortened fits (three windows × seeds 123, 456 and 789, with
500 episodes each), half-step improved Sharpe over the monthly rule in 9/9
comparisons and quarterly in 8/9. Quarterly averaged a higher Sharpe (1.59 vs.
1.42) on these shortened fits. Inverse volatility averaged 2.29. Both rules
reduced turnover across all nine shortened fits and all six saved checkpoints.
The short fits use already-inspected historical windows and have a different
training budget, so their improvement is diagnostic.

The simulator audit generated 11,900 next-month observations per window, with
36 corresponding historical months across the three windows. CEDEARs had the
highest mean next-month return in every simulated group for every individual
state feature examined. Even in the closest simulated group in each window, their lead over the
next asset was about 128, 91 and 36 basis points, respectively. The
per-feature rules therefore made zero changes from the unconditional simulated
choice, including on historical replay. This result identifies a persistent
simulated mean-return preference under the tested fits. The audit leaves
joint states, relative risk and multi-month effects open.

Transaction costs follow the repository's target-to-target accounting. A
future evaluation for promotion should use unseen months and model weight
drift before computing realized turnover. See `results/metrics.csv`,
`results/signal.csv` and `results/signal_by_level.csv` for the full outputs.

## Replay with drifted portfolio weights

The follow-up found zero completed months after November 2026. The table
replays December 2024–November 2026 and isolates the change in accounting.
All strategies start at equal weights and pay 1.4% of realized turnover,
including the trade into the initial allocation. Model rows average three seeds.

| Strategy | Net return | Sharpe | Monthly turnover |
| --- | ---: | ---: | ---: |
| 8,000 episodes, monthly | 5.47% | 0.218 | 44.95% |
| 8,000 episodes, half-step | 16.12% | 0.498 | 20.31% |
| 54,000 episodes, monthly | 10.49% | 0.374 | 46.70% |
| 54,000 episodes, half-step | 14.96% | 0.531 | 20.58% |
| S&P 500 | 20.36% | 0.801 | 3.13% |
| S&P 500 / gold | 28.55% | 0.968 | 3.51% |
| Equal weight | 23.56% | 0.743 | 2.10% |
| Momentum | 4.52% | 0.229 | 12.77% |
| Inverse volatility | 30.02% | 1.031 | 3.80% |

Half-step improved the selected model's return and Sharpe in all three seeds.
Average compound cost drag dropped from 17.25 pp to 8.22 pp. It improved only
one of three older checkpoints on return and two of three on Sharpe. Neither
half-step variant beat inverse volatility on return or Sharpe in any seed.
The drift results are under `results_drift/`. The runner can append the first
new month once it closes and labels it separately from the historical replay.
