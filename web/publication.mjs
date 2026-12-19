/** Version-1 publication reader and display helpers, without model computation. */
export const ASSETS = [
  { id: 'arg', name: 'Acciones argentinas', description: 'Mercado local', color: '#2d8ca8' },
  { id: 'ced', name: 'CEDEARs', description: 'Empresas globales', color: '#7865b8' },
  { id: 'sp500', name: 'S&P 500', description: 'Índice estadounidense', color: '#3159a6' },
  { id: 'gold', name: 'Oro', description: 'Metal precioso', color: '#ad7b1f' },
];

export const STRATEGIES = [
  { id: 'model_b', name: 'Modelo RL', color: '#172e4d' },
  { id: 'sp500', name: 'S&P 500', color: '#3159a6' },
  { id: 'sp500_gold_50_50', name: 'S&P 500 / oro', color: '#ad7b1f' },
  { id: 'equal_weight', name: 'Equiponderada', color: '#2d8ca8' },
  { id: 'momentum', name: 'Momentum', color: '#7865b8' },
  { id: 'inverse_volatility', name: 'Volatilidad inversa', color: '#6a7784' },
];

const numbers = new Intl.NumberFormat('es-AR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const percentages = new Intl.NumberFormat('es-AR', { style: 'percent', maximumFractionDigits: 1 });
export const number = value => numbers.format(value);
export const percent = value => percentages.format(value);
export function halfStepAllocation(currentPercentages, target) {
  if (ASSETS.some(({ id }) => String(currentPercentages[id] ?? '').trim() === '')) return null;
  const current = ASSETS.map(({ id }) => Number(currentPercentages[id]));
  if (current.some(value => !Number.isFinite(value) || value < 0 || value > 100)
      || Math.abs(current.reduce((sum, value) => sum + value, 0) - 100) > 1e-8) return null;
  return Object.fromEntries(ASSETS.map(({ id }, i) => [id, (current[i] / 100 + target[id]) / 2]));
}
export const formatDate = value => new Intl.DateTimeFormat('es-AR', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC',
}).format(new Date(`${value.slice(0, 10)}T12:00:00Z`));
export const formatMonth = value => new Intl.DateTimeFormat('es-AR', {
  month: 'long', year: 'numeric', timeZone: 'UTC',
}).format(new Date(`${value.slice(0, 7)}-01T12:00:00Z`));

const finite = value => typeof value === 'number' && Number.isFinite(value);
const close = (left, right) => Math.abs(left - right) < 1e-8;
const validRelease = value => typeof value === 'string' && /^\d{8}T\d{6}_[0-9a-f]{8}$/.test(value);
const validDate = value => typeof value === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(value)
  && Number.isFinite(Date.parse(value)) && new Date(value).toISOString().slice(0, 10) === value;

export function validatePublication(manifest, prediction, report, curves) {
  const fail = () => { throw new Error('Publicación incompleta o incompatible con el contrato de datos.'); };
  const metadata = manifest?.model_metadata;
  if (manifest?.schema_version !== 1 || !validRelease(manifest.release_id) || !metadata || !validDate(metadata.dataset_end)
      || !validDate(metadata.dataset_start) || metadata.dataset_start > metadata.dataset_end
      || !Number.isFinite(Date.parse(metadata.trained_at)) || !Number.isFinite(Date.parse(manifest.created_at))) fail();
  const [year, month] = metadata.dataset_end.split('-').map(Number);
  const expectedMonth = new Date(Date.UTC(year, month, 1)).toISOString().slice(0, 7);
  const allocation = prediction?.allocation;
  if (prediction?.month !== expectedMonth || prediction?.prediction?.signal_date !== metadata.dataset_end
      || prediction?.prediction?.target_period !== expectedMonth
      || !allocation || Object.keys(allocation).length !== ASSETS.length
      || ASSETS.some(({ id }) => !finite(allocation[id]) || allocation[id] < 0 || allocation[id] > 1)
      || !close(Object.values(allocation).reduce((sum, value) => sum + value, 0), 1)) fail();
  if (report?.risk_free_rate !== 0 || !Array.isArray(report?.results) || report.results.length !== STRATEGIES.length
      || ('execution' in report && report.execution !== 'modal_half_step_with_drift')
      || new Set(report.results.map(row => row.strategy)).size !== STRATEGIES.length
      || !Array.isArray(curves?.dates) || curves.dates.length !== report.holdout_months + 1
      || curves.dates.length < 2 || curves.dates.some((date, i) => !validDate(date) || (i && date <= curves.dates[i - 1]))
      || curves.dates[0] !== report.training_end || curves.dates[1] !== report.holdout_start
      || curves.dates.at(-1) !== report.holdout_end || report.holdout_end > metadata.dataset_end) fail();
  for (const { id } of STRATEGIES) {
    const row = report.results.find(item => item.strategy === id);
    const values = curves?.series?.[id];
    if (!row || !['total_return', 'final_value', 'sharpe', 'cagr'].every(key => finite(row[key]))
        || !Array.isArray(values) || values.length !== curves.dates.length
        || values.some(value => !finite(value) || value <= 0) || values[0] !== 1
        || !close(values.at(-1), row.final_value) || !close(values.at(-1) - 1, row.total_return)) fail();
  }
  return { manifest, prediction, report, curves };
}

export async function loadPublication(base, request = fetch) {
  const read = async (name, root = base, cache = 'default') => {
    const response = await request(new URL(name, root), { cache });
    if (!response.ok) throw new Error(`No se pudo cargar ${name}.`);
    return response.json();
  };
  // Capture the active ID once; keep using its immutable URLs during loading.
  const pointer = await read('current.json', base, 'no-store');
  if (pointer?.schema_version !== 1 || !validRelease(pointer.release_id)) {
    throw new Error('No hay una versión activa válida.');
  }
  const releaseBase = new URL(`releases/${pointer.release_id}/`, base);
  const manifest = await read('manifest.json', releaseBase);
  // Only local, fixed filenames from the version-1 contract may be requested.
  const expected = { prediction: 'prediction.json', holdout: 'holdout.json', equity_curves: 'equity-curves.json' };
  if (manifest.schema_version !== 1 || manifest.release_id !== pointer.release_id
      || Object.entries(expected).some(([key, file]) => manifest.files?.[key] !== file)) {
    throw new Error('Formato de publicación no compatible.');
  }
  const [prediction, report, curves] = await Promise.all(Object.values(expected).map(name => read(name, releaseBase)));
  return validatePublication(manifest, prediction, report, curves);
}

export function capitalAmounts(value, allocation) {
  if (String(value).trim() === '') return null;
  const capital = Number(value);
  if (!Number.isFinite(capital) || capital < 0 || capital > 1e12) return null;
  const cents = Math.round(capital * 100);
  const amounts = ASSETS.map(({ id }) => Math.round(cents * allocation[id]));
  const largest = ASSETS.reduce((best, asset, i) => allocation[asset.id] > allocation[ASSETS[best].id] ? i : best, 0);
  amounts[largest] += cents - amounts.reduce((sum, amount) => sum + amount, 0);
  return Object.fromEntries(ASSETS.map(({ id }, i) => [id, amounts[i] / 100]));
}
