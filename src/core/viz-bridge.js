/* ---------------------------------------------------------------------------
   The Python -> JavaScript drawing bridge.

   Python emits {kind, payload}; this module turns that into a rendered figure
   in a specific container. It also remembers the last thing each container was
   asked to draw, so switching light/dark theme repaints correctly instead of
   leaving stale colours behind.
   --------------------------------------------------------------------------- */

import { el, onThemeChange } from './dom.js';
import { heatmap } from '../viz/matrix.js';
import { lineChart, barChart, scatterChart } from '../viz/chart.js';
import { tokenStrip } from '../viz/tokenstrip.js';

/** container -> { kind, payload, lines } */
const lastDraw = new WeakMap();
const liveContainers = new Set();

onThemeChange(() => {
  for (const c of liveContainers) {
    const s = lastDraw.get(c);
    if (s) paint(c, s.kind, s.payload, s);
  }
});

/**
 * Build a sink for one container. Pass it to captureViz() around a run.
 */
export function makeVizSink(container) {
  liveContainers.add(container);
  // Each run starts with a clean accumulator so loss curves don't stack up
  // across separate runs of the same cell.
  const state = { lines: new Map() };

  return (kind, payload) => {
    if (kind === 'clear') {
      container.replaceChildren();
      state.lines.clear();
      lastDraw.delete(container);
      return;
    }
    lastDraw.set(container, { kind, payload, lines: state.lines });
    paint(container, kind, payload, state);
  };
}

export function releaseVizSink(container) {
  liveContainers.delete(container);
  lastDraw.delete(container);
}

/* --- rendering ----------------------------------------------------------- */

function paint(container, kind, payload, state) {
  switch (kind) {
    case 'heatmap':
      heatmap(container, {
        matrix: payload.matrix,
        rows: payload.rows,
        cols: payload.cols,
        title: payload.title,
        scale: payload.scale,
        diverging: payload.diverging,
      });
      break;

    case 'line': {
      // viz.line() called repeatedly inside a training loop should extend the
      // same curve rather than replacing it — that's what makes the loss chart
      // animate as the model trains.
      if (payload.reset) state.lines.clear();
      const label = payload.label || 'series';
      const incoming = normaliseSeries(payload.series);

      if (incoming.length === 1 && typeof payload.series === 'number') {
        const prev = state.lines.get(label) || [];
        prev.push(payload.series);
        state.lines.set(label, prev);
      } else {
        state.lines.set(label, incoming);
      }

      lineChart(container, {
        series: [...state.lines.entries()].map(([lbl, values]) => ({ label: lbl, values })),
        title: payload.title,
        xlabel: payload.xlabel,
        ylabel: payload.ylabel,
      });
      break;
    }

    case 'bars':
      barChart(container, {
        values: payload.values,
        labels: payload.labels,
        title: payload.title,
        highlight: payload.highlight,
      });
      break;

    case 'scatter':
      scatterChart(container, {
        points: payload.points,
        labels: payload.labels,
        colors: payload.colors,
        title: payload.title,
      });
      break;

    case 'tokens':
      tokenStrip(container, { items: payload.items, title: payload.title });
      break;

    case 'table':
      renderTable(container, payload);
      break;

    case 'text':
      container.replaceChildren(
        payload.title ? el('p', { class: 'fig-hint', style: 'margin-bottom:.4rem' }, payload.title) : '',
        el('pre', { class: 'viz-text' }, payload.value),
      );
      break;

    default:
      console.warn('unknown viz kind:', kind);
  }
}

function normaliseSeries(s) {
  if (typeof s === 'number') return [s];
  if (Array.isArray(s)) return s;
  return [];
}

function renderTable(container, { rows = [], header = null, title = null }) {
  const table = el('table', { class: 'viz-table' });
  if (header) {
    table.append(el('thead', {}, el('tr', {}, ...header.map((h) => el('th', {}, String(h))))));
  }
  const body = el('tbody');
  for (const r of rows) {
    body.append(el('tr', {}, ...(Array.isArray(r) ? r : [r]).map((c) => el('td', {}, String(c)))));
  }
  table.append(body);

  container.replaceChildren(
    title ? el('p', { class: 'fig-hint', style: 'margin-bottom:.4rem' }, title) : '',
    el('div', { class: 'scroll-x' }, table),
  );
}
