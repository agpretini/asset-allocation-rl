# Model B corrected research run

Pilot: False. Previously inspected historical test; not an untouched holdout. No automatic promotion.

`protocol.json` freezes data/settings. `validation.csv` includes all candidates/windows/seeds. `ranking.csv` uses validation only. `selection.json` freezes the winner.

Only evaluate creates `test.csv`, `models/` (per-seed Q-tables) and `paths/` (monthly actions, costs and capital). Both child directories have their own README.

See experiments/mode_comparison/README.md for commands/limitations.
