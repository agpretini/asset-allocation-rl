# HPO Runner

`run.py` executes the compact-state grid search and writes current outputs plus
a numbered snapshot under `analysis/hyperparameter_search/`.

This legacy exploratory runner ranks historical test metrics. For corrected
Model B selection using validation and multiple seeds, use
`experiments/mode_comparison/run.py search` and its adjacent README instead.
