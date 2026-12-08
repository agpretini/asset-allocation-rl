# Publication data mount

`web/serve.py` maps the selected local publication to `/data/` without copying
its files here. For a plain static server, place one complete export's
`manifest.json`, `prediction.json`, `holdout.json` and `equity-curves.json` in
this directory. Generated JSON is ignored by Git. Never place model weights or
the market dataset here. Public release selection belongs to stage 3.
