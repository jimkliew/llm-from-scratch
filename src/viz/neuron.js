/* ---------------------------------------------------------------------------
   A single neuron, drawn.

   Inputs on the left, one weighted edge each, everything summed with a bias,
   then squashed. Edge thickness shows |weight| and colour shows its sign, so
   "this input matters a lot, negatively" is visible at a glance rather than
   something you have to read off a number.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

const W = 560;
const H = 260;

export const ACTIVATIONS = {
  relu:    { label: 'ReLU',    fn: (x) => Math.max(0, x),                 tex: '\\max(0, z)' },
  sigmoid: { label: 'Sigmoid', fn: (x) => 1 / (1 + Math.exp(-x)),         tex: '\\frac{1}{1+e^{-z}}' },
  tanh:    { label: 'tanh',    fn: (x) => Math.tanh(x),                   tex: '\\tanh(z)' },
  none:    { label: 'none',    fn: (x) => x,                              tex: 'z' },
};

export function neuronDiagram(container, opts = {}) {
  const state = {
    inputs: opts.inputs || [1.0, 0.5, -1.0],
    weights: opts.weights || [0.8, -0.4, 0.6],
    bias: opts.bias ?? 0.1,
    activation: opts.activation || 'relu',
    labels: opts.labels || null,
  };

  const root = svg('svg', {
    viewBox: `0 0 ${W} ${H}`, width: W, height: H,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  function compute() {
    const z = state.inputs.reduce((s, x, i) => s + x * state.weights[i], 0) + state.bias;
    const a = ACTIVATIONS[state.activation].fn(z);
    return { z, a };
  }

  function draw() {
    root.replaceChildren();
    const { z, a } = compute();

    const ink = token('--ink', '#111');
    const dim = token('--ink-dim', '#555');
    const faint = token('--ink-faint', '#888');
    const line = token('--line', '#ddd');
    const surface = token('--surface', '#fff');
    const pos = token('--c1', '#218c84');
    const neg = token('--c4', '#c24c68');
    const accent = token('--accent', '#0d7c74');

    const n = state.inputs.length;
    const bodyX = 330;
    const bodyY = H / 2;
    const inX = 92;
    const spacing = Math.min(58, (H - 80) / Math.max(1, n - 1));
    const top = bodyY - (spacing * (n - 1)) / 2;

    // Edges first so the nodes sit on top of them.
    state.inputs.forEach((x, i) => {
      const y = top + i * spacing;
      const w = state.weights[i];
      const strength = Math.min(9, 1 + Math.abs(w) * 5);
      root.append(svg('line', {
        x1: inX + 22, y1: y, x2: bodyX - 34, y2: bodyY,
        stroke: w >= 0 ? pos : neg,
        'stroke-width': strength,
        'stroke-linecap': 'round',
        opacity: 0.75,
      }));
      // Weight label, nudged along the edge so labels don't stack up.
      const t = 0.42 + i * 0.06;
      root.append(svg('text', {
        x: inX + 22 + (bodyX - 34 - inX - 22) * t,
        y: y + (bodyY - y) * t - 7,
        'text-anchor': 'middle', 'font-size': 11,
        'font-family': 'ui-monospace, monospace',
        fill: w >= 0 ? pos : neg, 'font-weight': 600,
      }, `w${i}=${fmt(w)}`));
    });

    // Bias edge, drawn from below so it reads as "always-on input".
    root.append(svg('line', {
      x1: bodyX, y1: H - 26, x2: bodyX, y2: bodyY + 34,
      stroke: state.bias >= 0 ? pos : neg, 'stroke-width': Math.min(8, 1 + Math.abs(state.bias) * 5),
      'stroke-linecap': 'round', opacity: .6, 'stroke-dasharray': '4 3',
    }));
    root.append(svg('text', {
      x: bodyX + 8, y: H - 14, 'font-size': 11, fill: dim,
      'font-family': 'ui-monospace, monospace',
    }, `bias = ${fmt(state.bias)}`));

    // Input nodes.
    state.inputs.forEach((x, i) => {
      const y = top + i * spacing;
      root.append(svg('circle', {
        cx: inX, cy: y, r: 21, fill: surface, stroke: line, 'stroke-width': 1.5,
      }));
      root.append(svg('text', {
        x: inX, y: y + 4, 'text-anchor': 'middle', 'font-size': 12,
        'font-family': 'ui-monospace, monospace', fill: ink,
      }, fmt(x)));
      root.append(svg('text', {
        x: inX - 30, y: y + 4, 'text-anchor': 'end', 'font-size': 11, fill: faint,
      }, state.labels ? state.labels[i] : `x${i}`));
    });

    // The body: sum, then squash.
    root.append(svg('circle', {
      cx: bodyX, cy: bodyY, r: 34, fill: surface, stroke: accent, 'stroke-width': 2,
    }));
    root.append(svg('text', {
      x: bodyX, y: bodyY - 4, 'text-anchor': 'middle', 'font-size': 17, fill: ink,
    }, 'Σ'));
    root.append(svg('text', {
      x: bodyX, y: bodyY + 13, 'text-anchor': 'middle', 'font-size': 10.5,
      'font-family': 'ui-monospace, monospace', fill: dim,
    }, fmt(z)));

    root.append(svg('line', {
      x1: bodyX + 36, y1: bodyY, x2: bodyX + 74, y2: bodyY,
      stroke: dim, 'stroke-width': 1.5,
    }));

    // Activation box with a miniature of its own curve inside.
    const actX = bodyX + 76;
    root.append(svg('rect', {
      x: actX, y: bodyY - 28, width: 56, height: 56, rx: 8,
      fill: surface, stroke: line, 'stroke-width': 1.5,
    }));
    root.append(miniCurve(state.activation, actX + 6, bodyY - 22, 44, 44, accent, line));
    root.append(svg('text', {
      x: actX + 28, y: bodyY + 44, 'text-anchor': 'middle', 'font-size': 10, fill: faint,
    }, ACTIVATIONS[state.activation].label));

    root.append(svg('line', {
      x1: actX + 58, y1: bodyY, x2: actX + 92, y2: bodyY,
      stroke: dim, 'stroke-width': 1.5,
    }));
    root.append(svg('circle', {
      cx: actX + 112, cy: bodyY, r: 22, fill: accent, opacity: .12,
    }));
    root.append(svg('circle', {
      cx: actX + 112, cy: bodyY, r: 22, fill: 'none', stroke: accent, 'stroke-width': 2,
    }));
    root.append(svg('text', {
      x: actX + 112, y: bodyY + 4, 'text-anchor': 'middle', 'font-size': 12,
      'font-family': 'ui-monospace, monospace', fill: ink, 'font-weight': 600,
    }, fmt(a)));
    root.append(svg('text', {
      x: actX + 112, y: bodyY - 32, 'text-anchor': 'middle', 'font-size': 10, fill: faint,
    }, 'output'));

    const terms = state.inputs
      .map((x, i) => `${fmt(x)}×${fmt(state.weights[i])}`)
      .join(' + ');
    readout.innerHTML =
      `z = ${terms} + ${fmt(state.bias)} = <span class="hl">${fmt(z)}</span>\n` +
      `output = ${ACTIVATIONS[state.activation].label}(${fmt(z)}) = <span class="hl2">${fmt(a)}</span>`;

    root.setAttribute('aria-label',
      `A neuron with ${n} inputs. The weighted sum plus bias is ${fmt(z)}, and after the ` +
      `${ACTIVATIONS[state.activation].label} activation the output is ${fmt(a)}.`);
  }

  function miniCurve(kind, x, y, w, h, stroke, axis) {
    const g = svg('g');
    g.append(svg('line', { x1: x, y1: y + h / 2, x2: x + w, y2: y + h / 2, stroke: axis, 'stroke-width': .8 }));
    g.append(svg('line', { x1: x + w / 2, y1: y, x2: x + w / 2, y2: y + h, stroke: axis, 'stroke-width': .8 }));

    const fn = ACTIVATIONS[kind].fn;
    const pts = [];
    for (let i = 0; i <= 40; i++) {
      const zx = -3 + (6 * i) / 40;
      const zy = Math.max(-1.4, Math.min(1.4, fn(zx)));
      pts.push(`${x + ((zx + 3) / 6) * w},${y + h / 2 - (zy / 1.6) * (h / 2)}`);
    }
    g.append(svg('polyline', {
      points: pts.join(' '), fill: 'none', stroke, 'stroke-width': 1.8,
      'stroke-linejoin': 'round',
    }));
    return g;
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    node: root,
    update(patch) { Object.assign(state, patch); draw(); return compute(); },
    get value() { return compute(); },
    get state() { return { ...state }; },
  };
}
