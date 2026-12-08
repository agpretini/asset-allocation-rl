import { ASSETS, STRATEGIES, loadPublication, capitalAmounts, formatDate, formatMonth, number, percent } from './publication.mjs';
import { mountChart } from './chart.js';

const $ = id => document.getElementById(id);
let publication, chart;
const tabs = [$('tab-allocation'), $('tab-evolution')];

function activateTab(tab, updateLocation = true) {
  tabs.forEach(item => {
    const active = item === tab;
    item.setAttribute('aria-selected', String(active)); item.tabIndex = active ? 0 : -1;
    $(item.getAttribute('aria-controls')).hidden = !active;
  });
  if (updateLocation) history.replaceState(null, '', tab === tabs[1] ? '#evolucion' : '#asignacion');
  if (tab === tabs[1] && publication) {
    if (!chart) chart = mountChart($('chart'), $('chart-legend'), $('chart-readout'), publication.curves);
    chart.draw();
  }
}

tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => activateTab(tab));
  tab.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? tabs[0] : event.key === 'End' ? tabs[1] : tabs[1 - index];
    activateTab(next); next.focus();
  });
});
window.addEventListener('hashchange', () => activateTab(location.hash === '#evolucion' ? tabs[1] : tabs[0], false));

function renderAmounts() {
  if (!publication) return;
  const amounts = capitalAmounts($('capital').value, publication.prediction.allocation);
  $('capital-error').hidden = Boolean(amounts); $('capital').setAttribute('aria-invalid', String(!amounts));
  ASSETS.forEach(({ id }) => { $(`amount-${id}`).textContent = amounts ? `$ ${number(amounts[id])}` : '—'; });
}
$('capital').addEventListener('input', renderAmounts);

function render() {
  const { manifest, prediction, report } = publication;
  $('signal-month').textContent = `Estrategia mensual · ${formatMonth(prediction.month)}`;
  $('signal-date').textContent = `Datos al ${formatDate(manifest.model_metadata.dataset_end)}`;
  $('publication-date').textContent = `Modelo entrenado el ${formatDate(manifest.model_metadata.trained_at)} · Publicado el ${formatDate(manifest.created_at)}`;
  const today = new Date();
  const currentMonth = new Intl.DateTimeFormat('sv-SE', { year:'numeric', month:'2-digit', timeZone:'America/Argentina/Buenos_Aires' }).format(today);
  $('stale-notice').hidden = prediction.month >= currentMonth;
  $('stale-notice').textContent = `La última señal publicada corresponde a ${formatMonth(prediction.month)}. Todavía no hay una actualización para este mes.`;
  $('asset-cards').replaceChildren(); $('allocation-bar').replaceChildren();
  ASSETS.forEach(({ id, name, description, color }) => {
    const card = document.createElement('article'); card.className = 'asset-card'; card.style.setProperty('--asset-color', color);
    card.innerHTML = `<span class="asset-icon"><img src="assets/${id}.svg" alt="" width="32" height="28"></span><h2>${name}</h2><p class="asset-description">${description}</p><p class="allocation-value"></p><p id="amount-${id}" class="allocation-amount"></p>`;
    card.querySelector('.allocation-value').textContent = percent(prediction.allocation[id]);
    $('asset-cards').append(card);
    if (prediction.allocation[id] > 0) {
      const segment = document.createElement('span'); segment.style.setProperty('--asset-color', color); segment.style.flex = prediction.allocation[id]; $('allocation-bar').append(segment);
    }
  });
  $('allocation-bar').setAttribute('aria-label', ASSETS.map(({ id, name }) => `${name}: ${percent(prediction.allocation[id])}`).join(', '));
  const period = `${formatMonth(report.holdout_start)} — ${formatMonth(report.holdout_end)}`;
  document.querySelectorAll('[data-period]').forEach(node => { node.textContent = period; });
  $('comparison-rows').replaceChildren();
  STRATEGIES.forEach(({ id, name, color }) => {
    const metrics = report.results.find(row => row.strategy === id);
    const row = document.createElement('tr'); if (id === 'model_b') row.className = 'model-row';
    const label = document.createElement('td'); const nameSpan = document.createElement('span'); nameSpan.className = 'strategy-label';
    const key = document.createElement('span'); key.className = 'line-key'; key.style.setProperty('--series-color', color);
    nameSpan.append(key, name); label.append(nameSpan); row.append(label);
    for (const value of [percent(metrics.total_return), number(metrics.sharpe)]) {
      const cell = document.createElement('td'); cell.textContent = value; row.append(cell);
    }
    $('comparison-rows').append(row);
  });
  renderAmounts();
}

async function load() {
  $('dashboard').hidden = true; $('status').hidden = false; $('retry').hidden = true;
  $('status-title').textContent = 'Cargando la publicación…';
  $('status-message').textContent = 'Buscando la última asignación y sus resultados históricos.';
  try {
    const next = await loadPublication(new URL('./data/', location.href));
    if (chart) chart.destroy(); chart = null;
    publication = next; render();
    $('status').hidden = true; $('dashboard').hidden = false;
    activateTab(location.hash === '#evolucion' ? tabs[1] : tabs[0], false);
  } catch (error) {
    console.error(error);
    $('status-title').textContent = 'La publicación no está disponible.';
    $('status-message').textContent = 'Todavía no hay datos publicados o no se pudieron cargar. Volvé a intentar en unos momentos.';
    $('retry').hidden = false;
  }
}
$('retry').addEventListener('click', load);
load();
