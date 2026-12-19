# Agent Layer

This module currently contains Milestone 6 and Milestone 8 agent logic.

Implemented pieces:

- `random_agent.py`: selects random discrete action IDs from the environment
  action space, with optional seeding for reproducibility
- `q_learning.py`: tabular Q-learning agent for the discrete action space
- `training.py`: reproducible Q-learning training loop
- `artifacts.py`: shared reader for the active model snapshot and metadata,
  used by the API and local publication exporter

The random agent is a baseline for validating that `PortfolioEnv` can run a
complete episode end to end. The first RL agent is intentionally tabular and
simple; DQN remains a future upgrade once the evaluation loop is stable.

Q-learning supports a constant learning rate and `visit_decay`. The latter
uses `learning_rate / (1 + visit_learning_rate_decay * visits(state, action))`.
The selected trial uses an initial rate of `0.30` and a decay coefficient of
`0.01`; the hyperparameter search also evaluates fixed-rate alternatives.

The same loop supports `historical` and `synthetic` training. Historical mode
resets one real environment for every episode. Synthetic mode consumes a lazy
stream of generated `PortfolioEnv` instances. Agent updates and epsilon decay
are otherwise identical.

For Model B, the default `compact_regime` state contains only the four market
regime variables. Portfolio-dependent execution scoring belongs to the
backtesting and prediction policy adapters, not to Q-learning training.

`uv run python src/agents/train.py` saves:

- `analysis/runs/q_learning_default/training/q_learning_model.json`
- `analysis/runs/q_learning_default/training/q_learning_training_history.csv`
- `analysis/runs/q_learning_default/training/q_learning_report.csv`
- `analysis/runs/q_learning_default/training/q_learning_paths.csv`

Planned future agents from the roadmap include DQN and Double DQN.

Hyperparameter search for the tabular agent is implemented in
`src/experiments/optimizer.py`.

Portfolio behavior analysis for trained agent outputs is implemented in
`src/analysis/portfolio.py`.

`double_q_learning.py` implements the tabular Double Q update. Each transition
updates one table, using that table to select the next action and the other to
estimate its value. The existing trainer selects the implementation from
`QLearningTrainingConfig.algorithm`. Both expose a single Q table to the
policy and save the same inference snapshot format. Double Q exports the mean
of the two estimators. This file is for inference rather than resuming Double Q
training. Training metadata records the selected algorithm.
