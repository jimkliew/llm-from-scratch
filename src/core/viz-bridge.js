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

      /*
       * Three call shapes are supported, and they have to be told apart here
       * because Python hands all three over the same bridge:
       *
       *   viz.line(0.42, label="loss")                  a point, APPENDED
       *   viz.line([0.9, 0.6, 0.4], label="loss")       one series, replaced
       *   viz.line([{"label": ..., "values": [...]}])   many series, replaced
       *
       * The third form used to fall through to the second, which stored plain
       * objects where numbers were expected: the chart came out empty with a
       * legend reading "series · [object Object]".
       */
      if (typeof payload.series === 'number') {
        const prev = state.lines.get(label) || [];
        prev.push(payload.series);
        state.lines.set(label, prev);
      } else if (isMultiSeries(payload.series)) {
        payload.series.forEach((s, i) => {
          state.lines.set(s.label ?? s.name ?? `series ${i + 1}`, numbersOf(s.values ?? s.data ?? s.y));
        });
      } else {
        state.lines.set(label, numbersOf(payload.series));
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

/** Is this the `[{label, values}, ...]` multi-series form? */
function isMultiSeries(s) {
  return Array.isArray(s) && s.length > 0 && s.every(
    (e) => e && typeof e === 'object' && !Array.isArray(e)
      && (Array.isArray(e.values) || Array.isArray(e.data) || Array.isArray(e.y)),
  );
}

/**
 * Coerce to finite numbers, loudly.
 *
 * Silently dropping bad values is how an empty chart gets shipped: the plot
 * renders, the axes render, and nothing tells you the data never arrived. If a
 * caller hands over something unplottable, that is a bug worth surfacing.
 */
function numbersOf(s) {
  if (typeof s === 'number') return Number.isFinite(s) ? [s] : [];
  if (!Array.isArray(s)) return [];
  const out = [];
  let dropped = 0;
  for (const v of s) {
    const n = typeof v === 'number' ? v : Number(v);
    if (Number.isFinite(n)) out.push(n);
    else dropped++;
  }
  if (dropped) {
    console.warn(
      `viz.line: dropped ${dropped} of ${s.length} values that were not finite numbers. ` +
      'To plot several curves pass viz.line([{"label": ..., "values": [...]}, ...]).',
    );
  }
  return out;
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
