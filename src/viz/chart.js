/* ---------------------------------------------------------------------------
   Line, bar and scatter charts.

   Small, shared, and deliberately plain: these carry loss curves, probability
   distributions and embedding projections throughout the course, so they need
   to be readable at a glance rather than decorative.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt } from '../core/dom.js';
import { series as seriesColor } from './palette.js';

const M = { top: 22, right: 14, bottom: 34, left: 46 };

function frame(container, { width, height, title, aria }) {
  container.replaceChildren();
  const w = Math.max(280, Math.min(width || container.clientWidth || 640, 900));
  const h = height || Math.round(Math.min(340, Math.max(180, w * 0.42)));

  const root = svg('svg', {
    viewBox: `0 0 ${w} ${h}`, width: w, height: h,
    role: 'img', 'aria-label': aria || title || 'chart',
    style: 'max-width:100%;height:auto;',
  });

  if (title) {
    root.append(svg('text', {
      x: M.left, y: 13, fill: token('--ink-dim', '#666'),
      'font-size': 11, 'font-weight': 600,
    }, title));
  }
  return { root, w, h };
}

function axes(root, w, h, { xTicks = [], yTicks = [], xlabel, ylabel }) {
  const line = token('--line', '#ddd');
  const faint = token('--ink-faint', '#999');

  root.append(svg('line', {
    x1: M.left, y1: h - M.bottom, x2: w - M.right, y2: h - M.bottom,
    stroke: line, 'stroke-width': 1,
  }));
  root.append(svg('line', {
    x1: M.left, y1: M.top, x2: M.left, y2: h - M.bottom,
    stroke: line, 'stroke-width': 1,
  }));

  for (const t of yTicks) {
    root.append(svg('line', {
      x1: M.left, y1: t.y, x2: w - M.right, y2: t.y,
      stroke: line, 'stroke-width': 1, 'stroke-dasharray': '2 4', opacity: .7,
    }));
    root.append(svg('text', {
      x: M.left - 7, y: t.y + 3.5, 'text-anchor': 'end',
      'font-size': 10, fill: faint, 'font-family': 'ui-monospace, monospace',
    }, t.label));
  }

  for (const t of xTicks) {
    root.append(svg('text', {
      x: t.x, y: h - M.bottom + 15, 'text-anchor': 'middle',
      'font-size': 10, fill: faint, 'font-family': 'ui-monospace, monospace',
    }, t.label));
  }

  if (xlabel) {
    root.append(svg('text', {
      x: (M.left + w - M.right) / 2, y: h - 4, 'text-anchor': 'middle',
      'font-size': 10, fill: faint,
    }, xlabel));
  }
  if (ylabel) {
    root.append(svg('text', {
      x: 12, y: (M.top + h - M.bottom) / 2, 'text-anchor': 'middle',
      'font-size': 10, fill: faint,
      transform: `rotate(-90 12 ${(M.top + h - M.bottom) / 2})`,
    }, ylabel));
  }
}

function niceTicks(lo, hi, count = 4) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || lo === hi) {
    return [lo || 0];
  }
  const span = hi - lo;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(v);
  return out;
}

/* --- line ---------------------------------------------------------------- */

export function lineChart(container, opts = {}) {
  const { title, xlabel, ylabel, caption } = opts;

  // Accept either a flat array of numbers or [{label, values}, ...]
  let sets = opts.series ?? [];
  if (sets.length && typeof sets[0] === 'number') sets = [{ label: opts.label || null, values: sets }];
  sets = sets.filter((s) => s && Array.isArray(s.values) && s.values.length);

  const { root, w, h } = frame(container, { ...opts, aria: describeLine(sets, title) });
  if (!sets.length) {
    container.append(el('p', { class: 'fig-hint' }, 'No data yet — run the cell.'));
    return;
  }

  const n = Math.max(...sets.map((s) => s.values.length));
  const all = sets.flatMap((s) => s.values).filter(Number.isFinite);
  let lo = Math.min(...all);
  let hi = Math.max(...all);
  if (lo === hi) { lo -= 1; hi += 1; }
  const pad = (hi - lo) * 0.08;
  lo -= pad; hi += pad;

  const X = (i) => M.left + (i / Math.max(1, n - 1)) * (w - M.left - M.right);
  const Y = (v) => h - M.bottom - ((v - lo) / (hi - lo)) * (h - M.top - M.bottom);

  axes(root, w, h, {
    yTicks: niceTicks(lo, hi).map((v) => ({ y: Y(v), label: fmt(v, Math.abs(v) < 10 ? 2 : 0) })),
    xTicks: niceTicks(0, n - 1, 4).map((v) => ({ x: X(v), label: String(Math.round(v)) })),
    xlabel, ylabel,
  });

  sets.forEach((s, si) => {
    const stroke = s.color || seriesColor(si);
    const d = s.values
      .map((v, i) => `${i === 0 ? 'M' : 'L'}${X(i).toFixed(2)},${Y(v).toFixed(2)}`)
      .join(' ');
    root.append(svg('path', {
      d, fill: 'none', stroke, 'stroke-width': 2,
      'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    }));
    // Mark the final point — the number people actually want.
    const lastI = s.values.length - 1;
    root.append(svg('circle', { cx: X(lastI), cy: Y(s.values[lastI]), r: 3, fill: stroke }));
  });

  container.append(root);

  if (sets.length > 1 || sets[0].label) {
    container.append(el('div',
      { style: 'display:flex;flex-wrap:wrap;gap:.9rem;margin-top:.4rem;font-size:.78rem;color:var(--ink-dim)' },
      ...sets.map((s, si) => el('span', { style: 'display:flex;align-items:center;gap:.35rem' },
        el('span', { style: `width:10px;height:2.5px;border-radius:2px;background:${s.color || seriesColor(si)}` }),
        `${s.label || 'series ' + (si + 1)} · ${fmt(s.values[s.values.length - 1], 4)}`))));
  }
  if (caption) container.append(el('p', { class: 'fig-caption' }, caption));
}

function describeLine(sets, title) {
  if (!sets.length) return title || 'Line chart';
  const s = sets[0];
  const first = s.values[0];
  const last = s.values[s.values.length - 1];
  const dir = last < first ? 'falls' : last > first ? 'rises' : 'stays flat';
  return `${title || 'Line chart'}: ${s.label || 'the series'} ${dir} from ${fmt(first, 3)} to ${fmt(last, 3)} over ${s.values.length} steps.`;
}

/* --- bars ---------------------------------------------------------------- */

export function barChart(container, opts = {}) {
  const { values = [], labels = null, title, highlight = null, caption, ylabel } = opts;
  const { root, w, h } = frame(container, { ...opts, aria: describeBars(values, labels, title) });

  if (!values.length) {
    container.append(el('p', { class: 'fig-hint' }, 'No data yet — run the cell.'));
    return;
  }

  const hi = Math.max(...values, 0);
  const lo = Math.min(...values, 0);
  const Y = (v) => h - M.bottom - ((v - lo) / (hi - lo || 1)) * (h - M.top - M.bottom);
  const bandW = (w - M.left - M.right) / values.length;
  const barW = Math.max(2, Math.min(bandW * 0.72, 46));

  axes(root, w, h, {
    yTicks: niceTicks(lo, hi).map((v) => ({ y: Y(v), label: fmt(v, hi <= 1 ? 2 : 0) })),
    ylabel,
  });

  const accent = token('--accent', '#0d7c74');
  const dim = token('--surface-3', '#ddd');
  const readout = el('div', { class: 'readout' }, ' ');

  values.forEach((v, i) => {
    const cx = M.left + bandW * (i + 0.5);
    const y = Y(Math.max(v, 0));
    const height = Math.abs(Y(v) - Y(0));
    const isHi = highlight === i || (Array.isArray(highlight) && highlight.includes(i));
    const fill = isHi ? token('--attn', '#b4530a') : (values.length > 24 ? accent : accent);

    const rect = svg('rect', {
      x: cx - barW / 2, y, width: barW, height: Math.max(1, height),
      rx: 2, fill, opacity: isHi ? 1 : 0.85,
    });
    rect.addEventListener('pointerenter', () => {
      readout.innerHTML = `${labels ? escapeText(String(labels[i])) : 'item ' + i} <span class="hl">${fmt(v, 4)}</span>`;
    });
    root.append(rect);

    if (labels && bandW > 22) {
      root.append(svg('text', {
        x: cx, y: h - M.bottom + 14, 'text-anchor': 'middle',
        'font-size': 10, fill: token('--ink-faint', '#999'),
        'font-family': 'ui-monospace, monospace',
      }, truncate(String(labels[i]), Math.floor(bandW / 6))));
    }
  });

  container.append(root, readout);
  if (caption) container.append(el('p', { class: 'fig-caption' }, caption));
}

function describeBars(values, labels, title) {
  if (!values.length) return title || 'Bar chart';
  const maxI = values.indexOf(Math.max(...values));
  return `${title || 'Bar chart'}: ${values.length} bars. The tallest is ` +
         `${labels ? labels[maxI] : 'bar ' + maxI} at ${fmt(values[maxI], 4)}.`;
}

/* --- scatter -------------------------------------------------------------- */

export function scatterChart(container, opts = {}) {
  const { points = [], labels = null, colors = null, title, caption, xlabel, ylabel } = opts;
  const { root, w, h } = frame(container, {
    ...opts,
    height: opts.height || 360,
    aria: `${title || 'Scatter plot'}: ${points.length} labelled points in two dimensions.`,
  });

  if (!points.length) {
    container.append(el('p', { class: 'fig-hint' }, 'No points yet — run the cell.'));
    return;
  }

  const xs = points.map((p) => p[0]);
  const ys = points.map((p) => p[1]);
  const padX = (Math.max(...xs) - Math.min(...xs) || 1) * 0.12;
  const padY = (Math.max(...ys) - Math.min(...ys) || 1) * 0.12;
  const xLo = Math.min(...xs) - padX, xHi = Math.max(...xs) + padX;
  const yLo = Math.min(...ys) - padY, yHi = Math.max(...ys) + padY;

  const X = (v) => M.left + ((v - xLo) / (xHi - xLo)) * (w - M.left - M.right);
  const Y = (v) => h - M.bottom - ((v - yLo) / (yHi - yLo)) * (h - M.top - M.bottom);

  axes(root, w, h, {
    yTicks: niceTicks(yLo, yHi).map((v) => ({ y: Y(v), label: fmt(v, 1) })),
    xTicks: niceTicks(xLo, xHi).map((v) => ({ x: X(v), label: fmt(v, 1) })),
    xlabel, ylabel,
  });

  points.forEach((p, i) => {
    const fill = colors ? colors[i] : seriesColor(0);
    root.append(svg('circle', { cx: X(p[0]), cy: Y(p[1]), r: 4.5, fill, opacity: .9 }));
    if (labels && labels[i] != null) {
      root.append(svg('text', {
        x: X(p[0]) + 7, y: Y(p[1]) + 3.5, 'font-size': 10,
        fill: token('--ink-dim', '#555'),
      }, String(labels[i])));
    }
  });

  container.append(root);
  if (caption) container.append(el('p', { class: 'fig-caption' }, caption));
}

/* --- helpers -------------------------------------------------------------- */

const truncate = (s, n) => (s.length > n ? s.slice(0, Math.max(1, n - 1)) + '…' : s);
const escapeText = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
