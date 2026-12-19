# Diagnostics

This folder contains focused, reproducible investigations of model behavior.
Unlike `analysis/runs/`, a diagnostic is not a candidate production run and its
outputs must not be treated as a selected investment policy.

- `model_formulations/`: isolates the effect of including the current
  allocation in the tabular state and of applying transaction costs during
  learning versus action selection.
- `model_b_turnover/`: compares fixed adjustments to the monthly Model B target
  and checks whether the simulator's individual market signals carry over to
  historical next-month returns.
- `model_b_double_q/` compares single and double tabular Q-learning with paired
  market scenarios and a fixed-allocation reference selected on train.
