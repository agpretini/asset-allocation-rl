# Hyperparameter Search

`current/` contains the mutable current best-grid output. Numbered HPO and
mode-comparison directories are immutable historical snapshots. Runners live in
the top-level `experiments/` directory.

`model_b_corrected_*/` contains validation-only multi-seed searches with a
separate frozen-selection test phase. Their generated README identifies pilot
runs and historical-test reuse. Metrics/models are ignored by Git. The runner
and protocol are documented in `experiments/mode_comparison/README.md`.
