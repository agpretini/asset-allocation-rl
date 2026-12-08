# Local web frontend (stage 2)

Buildless HTML, CSS and browser JavaScript. No Node installation, frontend
framework, chart CDN or running FastAPI server is needed to use the page.

From the repository root:

```bash
# Run once if there is no exported package yet; this computes the local backtest:
uv run python src/publication/export.py
# Serve the latest complete package:
uv run python web/serve.py
# Or select a specific package:
uv run python web/serve.py --publication artifacts/publication/<release_id> --port 8080
```

Open <http://127.0.0.1:8080>. The server binds only to localhost and serves
`web/` plus the selected package's four JSON files under `/data/`. Model files
and market datasets are never exposed. Restart the preview to select a newer
package. Stop it with Ctrl+C. Do not open `index.html` using `file://` because
browser modules and JSON loading require HTTP.

## Interface

- **Asignación:** monthly target, market-data cutoff, four asset cards and a
  capital calculator. Argentina and US flags are local vector assets; CEDEARs
  use a globe and gold uses a bullion bar. Calculated amounts stay in the
  user's input currency; there is no currency conversion. Rounding to cents
  preserves the total by adjusting the largest allocation.
- **Evolución:** all six strategy curves, normalized to an initial value of
  100, over the exact exported evaluation dates. Legend buttons toggle series;
  pointer or keyboard arrows inspect a date. The initial pre-period anchor is
  displayed with the series but is not an additional return month.
- The comparison table uses exported cumulative returns and annualized Sharpe,
  not CRRA rewards. Methodology describes the pre-period training boundary,
  the different cost conventions and zero risk-free rate. The UI calls this
  the historical period, without showing the word "holdout".
- Dates are formatted explicitly to avoid timezone shifts. The page identifies
  signals from past months and provides loading, unavailable-data and retry
  states. No fabricated fallback performance is shown.

`publication.mjs` loads and checks version-1 data. `app.js` presents it and
handles tabs/calculator. `chart.js` draws responsive SVG curves without external
dependencies. All observations, colors and comparisons remain aligned; data
loading never calls training, prediction or analysis endpoints.

## Static files and scope

`data/` is the future static data mount. The preview maps an exported package
there without copying files. A plain static server can instead serve this
directory after placing all four exported JSON files in `web/data/`; generated
JSON is ignored by Git. `assets/` contains the small local icons.

Public release versioning, caching and hosting are later roadmap stages.
This commit only adds the local frontend and preview.

## Checks

```bash
node --test tests/test_web.mjs
uv run pytest
```

The Node tests use its built-in test runner and require no npm dependencies.
Browser QA additionally covers desktop/mobile layout, tabs, capital entry,
legend toggles, keyboard inspection, missing/malformed data and local SVGs.
