# Prepared data releases

Each generated `<release_id>/` contains a complete validated publication.
`src/publication/releases.py prepare` creates these immutable copies; it does
not activate them. Never modify a prepared version in place. Use a new export
ID for changed data. Generated JSON and temporary preparation directories are
ignored by Git. The active version is selected by `../current.json`.
