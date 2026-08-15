/* ---------------------------------------------------------------------------
   Matrix heatmap.

   Used for attention maps, weight matrices, gradients and similarity tables —
   most of the "look, that's what the numbers mean" moments in the course.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt } from '../core/dom.js';
import { colorScale, contrastInk } from './palette.js';

const PAD_LEFT_MAX = 96;
const PAD_TOP_MAX = 76;

export function heatmap(container, opts = {}) {
  const {
    matrix = [],
    rows = null,
    cols = null,
    title = null,
    scale = null,          // [lo, hi] to fix the colour range across frames
    diverging = false,
    caption = null,
  } = opts;

  container.replaceChildren();
  if (!matrix.length || !Array.isArray(matrix[0])) {
    container.append(el('p', { class: 'fig-hint' }, 'Nothing to draw yet.'));
    return;
  }

  const nRows = matrix.length;
  const nCols = matrix[0].length;

  const flat = matrix.flat().filter(Number.isFinite);
  const lo = scale ? scale[0] : Math.min(...flat);
  const hi = scale ? scale[1] : Math.max(...flat);
  const color = colorScale(lo, hi, { diverging });

  // Size cells to the available width, within sane bounds.
  const avail = Math.max(280, container.clientWidth || 640);
  const rowLabelW = rows ? Math.min(PAD_LEFT_MAX, 8 + longest(rows) * 7.2) : 8;
  const colLabelH = cols ? Math.min(PAD_TOP_MAX, 10 + longest(cols) * 6.4) : 8;

  const cell = clamp(Math.floor((avail - rowLabelW - 12) / nCols), 16, 52);
  const w = rowLabelW + nCols * cell + 4;
  const h = colLabelH + nRows * cell + 4;

  const root = svg('svg', {
    viewBox: `0 0 ${w} ${h}`,
    width: w,
    height: h,
    class: 'viz-heatmap',
    role: 'img',
    'aria-label': describe(matrix, rows, cols, title),
    style: `max-width:100%;height:auto;`,
  });

  const inkDim = token('--ink-dim', '#666');
  const inkFaint = token('--ink-faint', '#999');
  const line = token('--line', '#ddd');

  if (title) {
    root.append(svg('text', {
      x: rowLabelW, y: 12, fill: inkDim,
      'font-size': 11, 'font-weight': 600,
    }, title));
  }

  // Column labels along the top, rotated when they'd collide.
  if (cols) {
    const rotate = cell < 34 || longest(cols) > 4;
    cols.forEach((label, j) => {
      const cx = rowLabelW + j * cell + cell / 2;
      const t = svg('text', {
        x: cx, y: colLabelH - 6,
        fill: inkFaint, 'font-size': 10,
        'text-anchor': rotate ? 'start' : 'middle',
        ...(rotate ? { transform: `rotate(-45 ${cx} ${colLabelH - 6})` } : {}),
      }, String(label));
      root.append(t);
    });
  }

  const readout = el('div', { class: 'readout' }, ' ');

  for (let i = 0; i < nRows; i++) {
    if (rows) {
      root.append(svg('text', {
        x: rowLabelW - 6, y: colLabelH + i * cell + cell / 2 + 3.5,
        fill: inkFaint, 'font-size': 10, 'text-anchor': 'end',
      }, String(rows[i])));
    }

    for (let j = 0; j < nCols; j++) {
      const v = matrix[i][j];
      const fill = Number.isFinite(v) ? color(v) : token('--surface-2', '#eee');
      const x = rowLabelW + j * cell;
      const y = colLabelH + i * cell;

      const rect = svg('rect', {
        x, y, width: cell - 1, height: cell - 1,
        rx: 2, fill, stroke: line, 'stroke-width': 0.5,
      });
      rect.addEventListener('pointerenter', () => {
        const r = rows ? rows[i] : `row ${i}`;
        const c = cols ? cols[j] : `col ${j}`;
        readout.innerHTML = `${escapeText(String(r))} → ${escapeText(String(c))}  <span class="hl">${fmt(v, 3)}</span>`;
      });
      root.append(rect);

      // Print the number too, when there's room. Colour alone is never the
      // only channel carrying the value.
      if (cell >= 30 && Number.isFinite(v)) {
        root.append(svg('text', {
          x: x + (cell - 1) / 2, y: y + (cell - 1) / 2 + 3.5,
          'text-anchor': 'middle', 'font-size': cell >= 40 ? 10 : 9,
          fill: contrastInk(fill),
          'font-family': 'ui-monospace, monospace',
          'pointer-events': 'none',
        }, fmt(v, cell >= 44 ? 2 : 1)));
      }
    }
  }

  const wrap = el('div', { class: 'scroll-x' }, root);
  container.append(wrap, legend(lo, hi, color), readout);
  if (caption) container.append(el('p', { class: 'fig-caption' }, caption));
}

function legend(lo, hi, color) {
  const steps = 24;
  const bar = svg('svg', { viewBox: `0 0 ${steps * 6} 10`, width: steps * 6, height: 10,
                            style: 'max-width:180px;height:10px;' });
  for (let i = 0; i < steps; i++) {
    bar.append(svg('rect', {
      x: i * 6, y: 0, width: 6, height: 10,
      fill: color(lo + ((hi - lo) * i) / (steps - 1)),
    }));
  }
  return el('div',
    { class: 'viz-legend', style: 'display:flex;align-items:center;gap:.5rem;margin-top:.5rem;font-size:.74rem;color:var(--ink-faint);font-family:var(--font-mono)' },
    el('span', {}, fmt(lo, 2)), bar, el('span', {}, fmt(hi, 2)));
}

/* --- helpers -------------------------------------------------------------- */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const longest = (arr) => arr.reduce((m, s) => Math.max(m, String(s).length), 0);

function escapeText(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** A sentence describing the figure, for screen readers. */
function describe(matrix, rows, cols, title) {
  const n = matrix.length;
  const m = matrix[0].length;
  const flat = matrix.flat().filter(Number.isFinite);
  const hi = Math.max(...flat);
  let where = '';
  outer: for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      if (matrix[i][j] === hi) {
        where = ` The largest value, ${fmt(hi, 3)}, is at ${rows ? rows[i] : 'row ' + i}` +
                `, ${cols ? cols[j] : 'column ' + j}.`;
        break outer;
      }
    }
  }
  return `${title || 'Heatmap'}: a ${n} by ${m} grid of numbers shown as colour intensity.${where}`;
}
