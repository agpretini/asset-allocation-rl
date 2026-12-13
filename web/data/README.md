# Versioned publication data

`releases/<release_id>/` contains each prepared package's four JSON files.
`current.json` explicitly selects the active ID; it is written atomically only
by `src/publication/releases.py activate`. Preparing or exporting data does not
change that selection. The frontend captures it once per page load and reads
the package under its immutable URL. Reload after activation or rollback.

All generated JSON is ignored by Git. Keep previous releases for existing
visits and rollback. Never modify their files in place or put model weights or
market history here. Both the local preview and Vercel static output use
this directory structure. See `src/publication/README.md` for commands.

`build_vercel.py` snapshots this selection into `.vercel/output/static/data/`;
activation here does not change that package or any deployed site until it is
rebuilt and explicitly published. See `docs/VERCEL.md`.
