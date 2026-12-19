/** Responsive, dependency-free SVG chart over already computed portfolio values. */
import { STRATEGIES, formatDate, number } from './publication.mjs';

export function mountChart(container, legend, readout, curves, strategies = STRATEGIES) {
  const visible = new Set(strategies.map(({ id }) => id));
  let selected = curves.dates.length - 1;
  let svg, x, y, padding, width;
  const height = 310;
  const svgNS = 'http://www.w3.org/2000/svg';
  const element = (name, attributes) => {
    const node = document.createElementNS(svgNS, name);
    Object.entries(attributes).forEach(([key, value]) => node.setAttribute(key, value));
    return node;
  };

  function updateReadout() {
    readout.replaceChildren();
    const date = document.createElement('p');
    date.className = 'readout-date'; date.textContent = formatDate(curves.dates[selected]);
    const values = document.createElement('div'); values.className = 'readout-values';
    for (const { id, name, color } of strategies.filter(item => visible.has(item.id))) {
      const row = document.createElement('div'); row.className = 'readout-item';
      const label = document.createElement('span'); label.className = 'strategy-label';
      const key = document.createElement('span'); key.className = 'line-key'; key.style.setProperty('--series-color', color);
      label.append(key, name);
      const value = document.createElement('strong'); value.textContent = number(curves.series[id][selected] * 100);
      row.append(label, value); values.append(row);
    }
    readout.append(date, values);
    svg.querySelectorAll('[data-cursor]').forEach(node => node.remove());
    svg.append(element('line', { x1:x(selected), x2:x(selected), y1:padding.top, y2:height - padding.bottom, class:'crosshair', 'data-cursor':'' }));
    for (const { id, color } of strategies.filter(item => visible.has(item.id))) {
      svg.append(element('circle', { cx:x(selected), cy:y(curves.series[id][selected] * 100), r:3.5, fill:color, 'data-cursor':'' }));
    }
  }

  function draw() {
    if (!container.clientWidth) return;
    const focused = container.contains(document.activeElement);
    width = container.clientWidth;
    padding = { top:18, right:16, bottom:35, left:48 };
    const values = strategies.filter(item => visible.has(item.id)).flatMap(({ id }) => curves.series[id].map(value => value * 100));
    const low = Math.floor(Math.min(...values, 100) / 10) * 10;
    const high = Math.max(low + 10, Math.ceil(Math.max(...values, 100) / 10) * 10);
    x = index => padding.left + index / (curves.dates.length - 1) * (width - padding.left - padding.right);
    y = value => height - padding.bottom - (value - low) / (high - low) * (height - padding.top - padding.bottom);
    svg = element('svg', { viewBox:`0 0 ${width} ${height}`, height, role:'img', tabindex:'0', 'aria-label':'Evolución del capital, base 100. Usá las flechas para recorrer las fechas.', 'aria-describedby':'chart-readout' });
    for (let i = 0; i <= 4; i++) {
      const value = low + (high - low) * i / 4;
      svg.append(element('line', { x1:padding.left, x2:width - padding.right, y1:y(value), y2:y(value), class:'grid-line' }));
      const label = element('text', { x:padding.left - 9, y:y(value) + 4, 'text-anchor':'end', class:'axis-label' });
      label.textContent = new Intl.NumberFormat('es-AR', { maximumFractionDigits:1 }).format(value); svg.append(label);
    }
    const ticks = width < 480 ? 3 : 5;
    for (let i = 0; i < ticks; i++) {
      const index = Math.round(i / (ticks - 1) * (curves.dates.length - 1));
      const label = element('text', { x:x(index), y:height - 10, 'text-anchor':i === 0 ? 'start' : i === ticks - 1 ? 'end' : 'middle', class:'axis-label' });
      label.textContent = new Intl.DateTimeFormat('es-AR', { month:'short', year:'2-digit', timeZone:'UTC' }).format(new Date(`${curves.dates[index]}T12:00:00Z`)); svg.append(label);
    }
    for (const { id, color } of strategies.filter(item => visible.has(item.id)).reverse()) {
      const path = curves.series[id].map((value, index) => `${index ? 'L' : 'M'}${x(index)} ${y(value * 100)}`).join(' ');
      svg.append(element('path', { d:path, fill:'none', stroke:color, 'stroke-width':id === 'model_b' ? 3.5 : 1.8, 'stroke-dasharray':id === 'inverse_volatility' ? '5 4' : 'none' }));
    }
    const inspectPoint = event => {
      const rect = svg.getBoundingClientRect();
      selected = Math.max(0, Math.min(curves.dates.length - 1, Math.round(((event.clientX - rect.left) * width / rect.width - padding.left) / (width - padding.left - padding.right) * (curves.dates.length - 1))));
      updateReadout();
    };
    svg.addEventListener('pointermove', inspectPoint);
    svg.addEventListener('pointerdown', inspectPoint);
    svg.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault();
      selected = event.key === 'Home' ? 0 : event.key === 'End' ? curves.dates.length - 1 : Math.max(0, Math.min(curves.dates.length - 1, selected + (event.key === 'ArrowRight' ? 1 : -1)));
      updateReadout();
    });
    container.replaceChildren(svg); updateReadout();
    if (focused) svg.focus({ preventScroll:true });
  }

  for (const { id, name, color } of strategies) {
    const button = document.createElement('button'); button.type = 'button'; button.setAttribute('aria-pressed', 'true');
    const key = document.createElement('span'); key.className = 'line-key'; key.style.setProperty('--series-color', color);
    button.append(key, name);
    button.addEventListener('click', () => {
      if (visible.has(id) && visible.size === 1) return;
      if (visible.has(id)) visible.delete(id); else visible.add(id);
      button.setAttribute('aria-pressed', String(visible.has(id))); draw();
    });
    legend.append(button);
  }
  const observer = new ResizeObserver(draw); observer.observe(container); draw();
  return { draw, destroy:() => { observer.disconnect(); legend.replaceChildren(); container.replaceChildren(); readout.replaceChildren(); } };
}
