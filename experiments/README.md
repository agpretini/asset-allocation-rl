# Experiment Runners

This directory contains runners, not analytical results.

- `hpo/run.py`: legacy exploratory compact-state search; ranks historical test metrics.
- `mode_comparison/run.py`: corrected Model B multi-seed validation search,
  followed by separate frozen-selection evaluation and cost/policy diagnostics.
- `tracking/run.py`: snapshot the default model run.

Run outputs are stored in `analysis/hyperparameter_search/` or in the relevant
model run under `analysis/runs/`. For example:

```bash
uv run python experiments/hpo/run.py
uv run python experiments/mode_comparison/run.py search --dry-run
```

See `mode_comparison/README.md` before running a long search. Start with
`search --pilot` to verify the flow; it cannot establish production quality.
