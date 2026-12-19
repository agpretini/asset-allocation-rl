# Configuration

YAML files define assets, simulation parameters, and the fixed selected-model
configuration. `paths.py` centralizes repository locations for the canonical
dataset and analytical output roots.

`models.py` loads named operational YAML files for the API and the standard
prediction runner. Both default to `double_q_model_b.yaml` (8,000 synthetic
episodes, seed 42).
`selected_synthetic_model.yaml` remains the 54,000-episode Q-learning reference.
Each operational YAML must contain `episodes` and `training_mode`, plus any
`QLearningTrainingConfig` overrides and an optional `feature_mode` (default:
`compact_regime`). `run_label` and `walk_forward_splits` are research metadata
and are excluded from training parameters. HPO search-space YAMLs cannot be
used as individual model configurations.

`model_b_search.yaml` is research-only: temporal windows, a predefined benchmark,
selection policy, multiple seeds and a small synthetic-training search space.
The corrected runner records all effective parameters in each experiment.
It does not replace `selected_synthetic_model.yaml`.

A named YAML can set `algorithm: q_learning` or `algorithm: double_q_learning`.
Older configs default to `q_learning`. The default preset is
`double_q_model_b.yaml`. The existing `/retrain` config selector can use that
preset or another named configuration. It activates the resulting model snapshot.
Double Q's published curves use the half-step policy with drift. Prediction
returns its modal target, which the web calculator uses with the user's
pre-trade weights.
