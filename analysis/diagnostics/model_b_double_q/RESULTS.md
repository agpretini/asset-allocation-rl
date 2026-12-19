# Double Q-learning comparison results

Double Q improved average return and Sharpe over single Q in the 500-episode
comparison. Inverse volatility and equal weights still had higher average
Sharpe. The three windows cover December 2021 through November 2024 and were
already examined. The 24-month test was excluded.

| Strategy | Mean net return per window | Mean Sharpe | Mean monthly turnover |
| --- | ---: | ---: | ---: |
| Q-learning, half-step | 18.56% | 1.43 | 17.08% |
| Double Q-learning, half-step | 25.69% | 1.64 | 15.76% |
| Fixed allocation selected on train | 25.65% | 1.10 | 6.25% |
| Equal weight | 27.68% | 2.07 | 1.78% |
| Inverse volatility | 19.90% | 2.28 | 3.65% |
| S&P 500 / gold | 12.41% | 1.85 | 5.17% |
| Momentum | 20.24% | 1.10 | 21.09% |
| S&P 500 | 9.99% | 1.09 | 6.25% |

Model metrics average nine runs across three windows and three seeds. Baseline
metrics average the same three windows. Double Q beat single Q on net return
in 6/9 pairs and on Sharpe in 7/9. Its mean Sharpe was higher in each window,
although its worst drawdown averaged 12.69%, compared with 12.26% for single Q.
Against inverse volatility, Double Q won on net return in 7/9 comparisons and
on Sharpe in 5/9. The benchmark selected on training data was 100% CEDEARs in
each window. Double Q produced nearly the same mean net return with higher
mean Sharpe and higher turnover.

Retain Double Q as a research contender. The result is conditional on the
500-episode budget, these windows and half-step with drift. Evaluate with
8,000 episodes and previously unseen market months before considering a
change to the published model. Raw results are in `results/metrics.csv`,
`results/paths.csv` and `results/protocol.json`.
