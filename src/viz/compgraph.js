/* ---------------------------------------------------------------------------
   A computation graph you can step through, forwards and backwards.

   Backpropagation is usually taught as a wall of partial derivatives. It is
   much easier to see: every node knows how to answer one local question —
   "if my input wiggles, how much do I wiggle?" — and the chain rule is just
   multiplying those answers together along the path back.

   Forward pass fills in values (teal). Backward pass fills in gradients
   (amber), one node at a time, right to left.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

/* --- the little graph engine ---------------------------------------------- */

const OPS = {
  input: {
    symbol: null,
    forward: (n) => n.value,
    // How much does the output change per unit change of each input?
    local: () => [],
  },
  mul: {
    symbol: '×',
    forward: (n, [a, b]) => a * b,
    local: (n, [a, b]) => [b, a],           // d(ab)/da = b, d(ab)/db = a
  },
  add: {
    symbol: '+',
    forward: (n, [a, b]) => a + b,
    local: () => [1, 1],                    // addition passes gradient through
  },
  sub: {
    symbol: '−',
    forward: (n, [a, b]) => a - b,
    local: () => [1, -1],
  },
  square: {
    symbol: '( )²',
    forward: (n, [a]) => a * a,
    local: (n, [a]) => [2 * a],             // d(a²)/da = 2a
  },
  relu: {
    symbol: 'ReLU',
    forward: (n, [a]) => Math.max(0, a),
    local: (n, [a]) => [a > 0 ? 1 : 0],     // the gate that lets gradient through
  },
};

/**
 * Evaluate a graph forwards, then backwards.
 * Nodes must be listed in topological order (inputs first, output last).
 */
export function evaluate(nodes) {
  const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));

  for (const n of nodes) {
    const ins = (n.inputs || []).map((id) => byId[id].out);
    n.out = OPS[n.op].forward(n, ins);
    n.grad = 0;
  }

  // Seed: the loss's gradient with respect to itself is 1, by definition.
  nodes[nodes.length - 1].grad = 1;

  for (let i = nodes.length - 1; i >= 0; i--) {
    const n = nodes[i];
    if (!n.inputs || !n.inputs.length) continue;
    const ins = n.inputs.map((id) => byId[id].out);
    const locals = OPS[n.op].local(n, ins);
    n.inputs.forEach((id, k) => {
      // The chain rule, in one line: gradient arriving here, times how much
      // this node responds to that input.
      byId[id].grad += n.grad * locals[k];
      byId[id].viaLabel = `${fmt(n.grad, 3)} × ${fmt(locals[k], 3)}`;
    });
  }

  return byId;
}

/* --- the picture ------------------------------------------------------------ */

export function computationGraph(container, opts = {}) {
  const { nodes, width = 720, height = 300, onPhase = null } = opts;

  // phase 0 .. n-1  : forward, revealing values left to right
  // phase n .. 2n-1 : backward, revealing gradients right to left
  const total = nodes.length * 2;
  const state = { phase: total - 1 };

  const root = svg('svg', {
    viewBox: `0 0 ${width} ${height}`, width, height,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  function draw() {
    evaluate(nodes);
    root.replaceChildren();

    const ink = token('--ink', '#111');
    const dim = token('--ink-dim', '#555');
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const surface = token('--surface', '#fff');
    const accent = token('--accent', '#0d7c74');
    const attn = token('--attn', '#b4530a');

    const forwardDone = Math.min(state.phase + 1, nodes.length);
    const backwardDone = Math.max(0, state.phase + 1 - nodes.length);

    const defs = svg('defs');
    for (const [id, c] of [['cg-f', accent], ['cg-b', attn]]) {
      defs.append(svg('marker', {
        id, viewBox: '0 0 10 10', refX: 9, refY: 5,
        markerWidth: 5.5, markerHeight: 5.5, orient: 'auto-start-reverse',
      }, svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: c })));
    }
    root.append(defs);

    const byId = Object.fromEntries(nodes.map((n) => [n.id, n]));
    const R = 25;

    // Edges.
    nodes.forEach((n, ni) => {
      (n.inputs || []).forEach((id) => {
        const from = byId[id];
        const revealedF = ni < forwardDone;
        // A backward edge is revealed once the node it flows *out of* has been
        // visited on the way back.
        const backIndex = nodes.length - 1 - ni;
        const revealedB = backIndex < backwardDone;

        root.append(svg('line', {
          x1: from.x + R, y1: from.y, x2: n.x - R - 2, y2: n.y,
          stroke: revealedF ? accent : line,
          'stroke-width': revealedF ? 1.8 : 1.2,
          opacity: revealedF ? 0.9 : 0.45,
          'marker-end': revealedF ? 'url(#cg-f)' : undefined,
        }));

        if (revealedB) {
          const mid = (from.x + n.x) / 2;
          root.append(svg('line', {
            x1: n.x - R - 2, y1: n.y + 13, x2: from.x + R, y2: from.y + 13,
            stroke: attn, 'stroke-width': 1.8, 'marker-end': 'url(#cg-b)',
            'stroke-dasharray': '4 3',
          }));
          if (from.viaLabel) {
            root.append(svg('text', {
              x: mid, y: (from.y + n.y) / 2 + 28, 'text-anchor': 'middle',
              'font-size': 9.5, fill: attn, 'font-family': 'ui-monospace, monospace',
            }, from.viaLabel));
          }
        }
      });
    });

    // Nodes.
    nodes.forEach((n, ni) => {
      const revealedF = ni < forwardDone;
      const backIndex = nodes.length - 1 - ni;
      const revealedB = backIndex < backwardDone;
      const isCurrent =
        (state.phase < nodes.length && ni === state.phase) ||
        (state.phase >= nodes.length && ni === nodes.length - 1 - (state.phase - nodes.length));

      root.append(svg('circle', {
        cx: n.x, cy: n.y, r: R,
        fill: n.op === 'input' ? surface : (revealedF ? surface : surface),
        stroke: isCurrent ? attn : (revealedF ? accent : line),
        'stroke-width': isCurrent ? 3 : (revealedF ? 2 : 1.2),
        opacity: revealedF ? 1 : 0.55,
      }));

      root.append(svg('text', {
        x: n.x, y: n.y - 4, 'text-anchor': 'middle', 'font-size': 12,
        'font-weight': 600, fill: ink,
      }, n.label));

      if (revealedF) {
        root.append(svg('text', {
          x: n.x, y: n.y + 11, 'text-anchor': 'middle', 'font-size': 10.5,
          'font-family': 'ui-monospace, monospace', fill: accent,
        }, fmt(n.out, 2)));
      }

      if (OPS[n.op].symbol && revealedF) {
        root.append(svg('text', {
          x: n.x, y: n.y - R - 7, 'text-anchor': 'middle', 'font-size': 10,
          fill: faint,
        }, OPS[n.op].symbol));
      }

      // The gradient, printed under the node once the backward pass reaches it.
      if (revealedB) {
        root.append(svg('rect', {
          x: n.x - 30, y: n.y + R + 6, width: 60, height: 19, rx: 5,
          fill: token('--attn-soft', '#fbebd9'), stroke: attn, 'stroke-width': 1,
        }));
        root.append(svg('text', {
          x: n.x, y: n.y + R + 19, 'text-anchor': 'middle', 'font-size': 10,
          'font-family': 'ui-monospace, monospace', fill: attn, 'font-weight': 600,
        }, fmt(n.grad, 3)));
      }
    });

    // Legend.
    root.append(svg('text', {
      x: 8, y: 14, 'font-size': 10, fill: accent, 'font-weight': 600,
    }, '→ forward: values'));
    root.append(svg('text', {
      x: 8, y: 28, 'font-size': 10, fill: attn, 'font-weight': 600,
    }, '← backward: gradients'));

    /* --- narration --------------------------------------------------------- */

    if (state.phase < nodes.length) {
      const n = nodes[state.phase];
      const ins = (n.inputs || []).map((id) => byId[id]);
      readout.innerHTML = ins.length
        ? `forward · <span class="hl">${n.label}</span> = ` +
          `${ins.map((i) => i.label).join(` ${OPS[n.op].symbol || ''} `)} = <span class="hl">${fmt(n.out, 3)}</span>`
        : `forward · <span class="hl">${n.label}</span> is an input, value ${fmt(n.out, 3)}`;
    } else {
      const idx = nodes.length - 1 - (state.phase - nodes.length);
      const n = nodes[idx];
      readout.innerHTML = idx === nodes.length - 1
        ? `backward · start at the end: the loss changes 1-for-1 with itself, so its gradient is <span class="hl2">1</span>`
        : `backward · <span class="hl2">∂L/∂${n.label}</span> = ${n.viaLabel || '—'} = <span class="hl2">${fmt(n.grad, 3)}</span>` +
          `   (gradient arriving × how much this node responds)`;
    }

    root.setAttribute('aria-label',
      `A computation graph with ${nodes.length} nodes. ` +
      nodes.map((n) => `${n.label} has value ${fmt(n.out, 3)} and gradient ${fmt(n.grad, 3)}`).join('; ') + '.');

    onPhase?.(state.phase, total);
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw,
    get total() { return total; },
    get phase() { return state.phase; },
    setPhase(p) { state.phase = Math.max(0, Math.min(total - 1, p)); draw(); },
    next() { this.setPhase(state.phase + 1); },
    prev() { this.setPhase(state.phase - 1); },
    setValue(id, v) {
      const n = nodes.find((x) => x.id === id);
      if (n) { n.value = v; draw(); }
    },
  };
}

/** The worked example the chapter walks through: one weight, one data point. */
export function makeExampleGraph({ x = 2, w = -1, b = 1, y = 3 } = {}) {
  return [
    { id: 'x', label: 'x', op: 'input', value: x, x: 60,  y: 80 },
    { id: 'w', label: 'w', op: 'input', value: w, x: 60,  y: 175 },
    { id: 'z', label: 'z', op: 'mul', inputs: ['x', 'w'], x: 195, y: 128 },
    { id: 'b', label: 'b', op: 'input', value: b, x: 195, y: 40 },
    { id: 'p', label: 'ŷ', op: 'add', inputs: ['z', 'b'], x: 330, y: 90 },
    { id: 'y', label: 'y', op: 'input', value: y, x: 330, y: 200 },
    { id: 'd', label: 'e', op: 'sub', inputs: ['p', 'y'], x: 465, y: 145 },
    { id: 'L', label: 'L', op: 'square', inputs: ['d'], x: 605, y: 145 },
  ];
}
