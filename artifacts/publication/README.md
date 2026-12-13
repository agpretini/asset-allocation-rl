# Local publication packages

`src/publication/export.py` creates one JSON-only package per invocation in a
new child directory. A completed package contains `prediction.json`,
`holdout.json`, `equity-curves.json`, and `manifest.json` (written last).
Generated directories are ignored by Git; source models remain in `model/`.

See `src/publication/README.md` for commands and the version-1 JSON contract.
These files are prepared locally, not automatically published to the web.

To display an export, run `src/publication/releases.py prepare <directory>`,
then `activate <release_id>`. The frontend reads that explicit selection via
`web/serve.py`. New exports are never activated automatically. See
`src/publication/README.md` for the full commands and rollback.
