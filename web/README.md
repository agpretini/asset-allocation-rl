# Static web frontend

Buildless HTML, CSS and browser JavaScript. No Node installation, frontend
framework, chart CDN or running FastAPI server is needed to use the page.

From the repository root:

```bash
# Run once if there is no exported package yet; this computes the local backtest:
uv run python src/publication/export.py
# Prepare and activate an export (replace this ID with your export's ID):
uv run python src/publication/releases.py prepare artifacts/publication/20261208T214309_8f141109
uv run python src/publication/releases.py activate 20261208T214309_8f141109
# Serve the explicitly activated version:
uv run python web/serve.py
```

Open <http://127.0.0.1:8080>. The server binds only to localhost and serves
`web/` plus `data/current.json` and the prepared versions under
`/data/releases/<release_id>/`. Model files and market datasets are never
exposed. Activate a different version and reload the page to switch; the
server does not need restarting. Stop it with Ctrl+C. Do not open `index.html` using `file://` because
browser modules and JSON loading require HTTP.

## Interface

- **Asignación:** monthly target, market-data cutoff, four asset cards and a
  capital calculator. Argentina and US flags are local vector assets; CEDEARs
  use a globe and gold uses a bullion bar. Calculated amounts stay in the
  user's input currency; there is no currency conversion. Rounding to cents
  preserves the total by adjusting the largest allocation. For Double Q, enter
  current percentages totaling 100% to apply the half step in the cards and
  calculator. Without those percentages the cards show the full model target.
- **Evolución:** all six strategy curves, normalized to an initial value of
  100, over the exact exported evaluation dates. Legend buttons toggle series;
  pointer or keyboard arrows inspect a date. The initial pre-period anchor is
  displayed with the series but is not an additional return month.
- The comparison table uses exported cumulative returns and annualized Sharpe,
  not CRRA rewards. Methodology describes the pre-period training boundary,
  drift, the common turnover fees for Double Q releases and zero risk-free rate. The UI calls this
  the historical period, without showing the word "holdout".
- Dates are formatted explicitly to avoid timezone shifts. The page identifies
  signals from past months and provides loading, unavailable-data and retry
  states. No fabricated fallback performance is shown.

`publication.mjs` reads the active pointer once and checks that the version-1
package matches its ID. It keeps using that version throughout the load.
`app.js` presents it and
handles tabs/calculator. `chart.js` draws responsive SVG curves without external
dependencies. All observations, colors and comparisons remain aligned; data
loading never calls training, prediction or analysis endpoints.

## Static files and scope

`data/` contains an explicit active pointer plus immutable prepared release
directories. `--data-dir <directory>` optionally selects another data root for
the local preview. A plain static server can serve the same tree directly.
Generated JSON is ignored by Git. `assets/` contains the small local icons.

Preparing a newer export does not activate it. Rollback uses
`uv run python src/publication/releases.py activate <previous_id>`.
Without a valid active pointer, the page shows its unavailable-data state;
there is no automatic fallback to an arbitrary or older export.

The preview disables caching for the pointer and uses immutable caching for
existing versioned JSON. Browser visits request a single version even while
activation happens concurrently. Vercel cache rules live in
`vercel-output.json`; `src/publication/build_vercel.py` prepares a public-only
package in `.vercel/output/` without deploying. HTML/JS/CSS/SVG revalidate;
versioned JSON is immutable and the active pointer is never cached. See
[Vercel preparation](../docs/VERCEL.md) for the public URL, manual updates and public checks,
and `src/publication/README.md` for release commands and failure behavior.

## Checks

```bash
node --test tests/test_web.mjs
uv run pytest
```

The Node tests use its built-in test runner and require no npm dependencies.
Browser QA additionally covers desktop/mobile layout, tabs, capital entry,
legend toggles, keyboard inspection, missing/malformed data and local SVGs.
