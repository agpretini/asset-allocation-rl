# Local publication packages

`src/publication/export.py` creates one JSON-only package per invocation in a
new child directory. A completed package contains `prediction.json`,
`holdout.json`, `equity-curves.json`, and `manifest.json` (written last).
Generated directories are ignored by Git; source models remain in `model/`.

See `src/publication/README.md` for commands and the version-1 JSON contract.
These files are prepared locally, not automatically published to the web.

`uv run python web/serve.py` previews the newest complete package in the local
frontend. `--publication <directory>` selects another package explicitly.
