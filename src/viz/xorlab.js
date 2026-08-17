/* ---------------------------------------------------------------------------
   Why two layers solve XOR, built up so you can see it happen.

     bumpBuilder   The key insight, in one dimension. Both hidden neurons look
                   at the same number — the sum of the inputs — and XOR is
                   really the question "is that sum exactly 1?". One threshold
                   can only say "above" or "below", so it can never isolate a
                   middle value. Two thresholds, subtracted, make a BUMP, and a
                   bump can.

     regionPlot    The same thing in two dimensions: each hidden neuron draws
                   its own line, and the answer lives in the strip between them.

     xorTrainer    Nobody hands a network its weights. Watch the two lines
                   slide into position, step by step, from random noise.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

const relu = (z) => Math.max(0, z);

/* --- 1. the bump ------------------------------------------------------------ */

/**
 * f(s) = w1·relu(s - b1) + w2·relu(s - b2), plotted against s = x1 + x2.
 *
 * `stage` reveals the construction: 0 shows only what is needed, 1 adds the
 * first ramp, 2 the second, 3 the result.
 */
export function bumpBuilder(container, opts = {}) {
  const {
    width = 560,
    height = 300,
    onChange = null,
  } = opts;

  const state = { stage: 3, b1: 0, b2: 1, w1: 1, w2: -2 };

  const root = svg('svg', {
    viewBox: `0 0 ${width} ${height}`, width, height,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  const PAD = { l: 46, r: 18, t: 26, b: 42 };
  const S_LO = -0.4, S_HI = 2.6;
  const Y_LO = -1.2, Y_HI = 2.3;
  const X = (s) => PAD.l + ((s - S_LO) / (S_HI - S_LO)) * (width - PAD.l - PAD.r);
  const Y = (v) => height - PAD.b - ((v - Y_LO) / (Y_HI - Y_LO)) * (height - PAD.t - PAD.b);

  const h1 = (s) => relu(s - state.b1);
  const h2 = (s) => relu(s - state.b2);
  const out = (s) => state.w1 * h1(s) + state.w2 * h2(s);

  // The four XOR inputs, grouped by their sum.
  const POINTS = [
    { s: 0, label: 0, from: '(0,0)' },
    { s: 1, label: 1, from: '(0,1) and (1,0)' },
    { s: 2, label: 0, from: '(1,1)' },
  ];

  function draw() {
    root.replaceChildren();
    const ink = token('--ink', '#111');
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const c1 = token('--c1', '#218c84');
    const c3 = token('--c3', '#6e5bd0');
    const attn = token('--attn', '#b4530a');
    const c0col = token('--c6', '#2f72b8');
    const c1col = token('--c2', '#c4801f');
    const surface = token('--surface', '#fff');

    // axes
    root.append(svg('line', {
      x1: X(S_LO), y1: Y(0), x2: X(S_HI), y2: Y(0), stroke: line, 'stroke-width': 1.4,
    }));
    root.append(svg('line', {
      x1: X(0), y1: Y(Y_LO), x2: X(0), y2: Y(Y_HI), stroke: line, 'stroke-width': 1.4,
    }));
    for (const s of [0, 1, 2]) {
      root.append(svg('line', {
        x1: X(s), y1: Y(Y_LO), x2: X(s), y2: Y(Y_HI),
        stroke: line, 'stroke-dasharray': '2 5', opacity: .8,
      }));
      root.append(svg('text', {
        x: X(s), y: height - 22, 'text-anchor': 'middle', 'font-size': 11,
        fill: faint, 'font-family': 'ui-monospace, monospace',
      }, String(s)));
    }
    root.append(svg('text', {
      x: (X(S_LO) + X(S_HI)) / 2, y: height - 6, 'text-anchor': 'middle',
      'font-size': 11, fill: faint,
    }, 's  =  x₁ + x₂   (how many inputs are on)'));
    for (const v of [0, 1, 2]) {
      root.append(svg('text', {
        x: PAD.l - 8, y: Y(v) + 4, 'text-anchor': 'end', 'font-size': 10,
        fill: faint, 'font-family': 'ui-monospace, monospace',
      }, String(v)));
    }

    const curve = (fn, stroke, dash, w = 2.2) => {
      const pts = [];
      for (let i = 0; i <= 160; i++) {
        const s = S_LO + ((S_HI - S_LO) * i) / 160;
        pts.push(`${X(s).toFixed(1)},${Y(fn(s)).toFixed(1)}`);
      }
      root.append(svg('polyline', {
        points: pts.join(' '), fill: 'none', stroke, 'stroke-width': w,
        'stroke-linejoin': 'round', ...(dash ? { 'stroke-dasharray': dash } : {}),
      }));
    };

    // Stage 1+: the first ramp.
    if (state.stage >= 1) {
      curve((s) => state.w1 * h1(s), c1, '5 4', 1.8);
      root.append(svg('text', {
        x: X(2.35), y: Y(state.w1 * h1(2.35)) - 8, 'font-size': 10.5, fill: c1,
        'text-anchor': 'end', 'font-weight': 600,
      }, `h₁ = relu(s − ${fmt(state.b1, 1)})`));
    }

    // Stage 2+: the second ramp, already scaled by its (negative) weight.
    if (state.stage >= 2) {
      curve((s) => state.w2 * h2(s), c3, '5 4', 1.8);
      root.append(svg('text', {
        x: X(2.35), y: Y(state.w2 * h2(2.35)) + 16, 'font-size': 10.5, fill: c3,
        'text-anchor': 'end', 'font-weight': 600,
      }, `${fmt(state.w2, 1)} × relu(s − ${fmt(state.b2, 1)})`));
    }

    // Stage 3: the sum of the two — the bump.
    if (state.stage >= 3) {
      curve(out, attn, null, 3);
    }

    // The four inputs, at their sums.
    for (const p of POINTS) {
      const yv = state.stage >= 3 ? out(p.s) : 0;
      root.append(svg('circle', {
        cx: X(p.s), cy: Y(yv), r: 8,
        fill: p.label ? c1col : c0col, stroke: surface, 'stroke-width': 2,
      }));
      root.append(svg('text', {
        x: X(p.s), y: Y(yv) + 3.5, 'text-anchor': 'middle', 'font-size': 10,
        fill: '#fff', 'font-weight': 700, 'font-family': 'ui-monospace, monospace',
        'pointer-events': 'none',
      }, String(p.label)));
    }

    // Verdict.
    const vals = POINTS.map((p) => out(p.s));
    const ok = vals[0] < 0.5 && vals[1] > 0.5 && vals[2] < 0.5;
    root.append(svg('text', {
      x: PAD.l, y: 16, 'font-size': 11, fill: ok ? c1 : attn, 'font-weight': 600,
    }, state.stage < 3
      ? 'building it up…'
      : ok ? '✓ high in the middle, low at both ends — that is XOR'
           : '✗ this shape does not isolate the middle'));

    readout.innerHTML =
      POINTS.map((p) =>
        `s=${p.s} ${p.from}: h₁=${fmt(h1(p.s), 1)}  h₂=${fmt(h2(p.s), 1)}  ` +
        `→ out=${fmt(out(p.s), 2)}  (want ${p.label})`
      ).join('\n');

    root.setAttribute('aria-label',
      `A plot against s, the sum of the two inputs. The four XOR inputs sit at s equal to 0, ` +
      `1 and 2, needing outputs 0, 1 and 0. The first hidden unit is a ramp starting at ` +
      `${fmt(state.b1, 1)}; the second is a ramp starting at ${fmt(state.b2, 1)} scaled by ` +
      `${fmt(state.w2, 1)}. Added together they form a triangular bump that is high at s=1 ` +
      `and low at s=0 and s=2 — which is exactly what XOR needs.`);

    onChange?.({ ok, values: vals });
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw,
    set(patch) { Object.assign(state, patch); draw(); },
    get state() { return { ...state }; },
  };
}

/* --- 2. two lines in the plane ---------------------------------------------- */

/** Each hidden neuron's own decision line, drawn in the input space. */
export function regionPlot(container, opts = {}) {
  const { size = 320, weights = null } = opts;

  // Default: the hand-built solution. h1 turns on above x1+x2=0, h2 above =1.
  const state = weights || {
    n1: { w1: 1, w2: 1, b: 0 },
    n2: { w1: 1, w2: 1, b: -1 },
    out: { a: 1, b: -2, c: 0 },
  };

  const root = svg('svg', {
    viewBox: `0 0 ${size} ${size}`, width: size, height: size,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });
  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  const PAD = 46;
  const X = (v) => PAD + ((v + 0.4) / 1.8) * (size - 2 * PAD);
  const Yc = (v) => size - PAD - ((v + 0.4) / 1.8) * (size - 2 * PAD);

  const PTS = [
    { x: 0, y: 0, label: 0 }, { x: 0, y: 1, label: 1 },
    { x: 1, y: 0, label: 1 }, { x: 1, y: 1, label: 0 },
  ];

  function draw() {
    root.replaceChildren();
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const c1 = token('--c1', '#218c84');
    const c3 = token('--c3', '#6e5bd0');
    const attn = token('--attn', '#b4530a');
    const c0col = token('--c6', '#2f72b8');
    const c1col = token('--c2', '#c4801f');
    const surface = token('--surface', '#fff');

    // Shade where the network's output is positive, on a coarse grid.
    const N = 28;
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const x = -0.4 + (1.8 * i) / (N - 1);
        const y = -0.4 + (1.8 * j) / (N - 1);
        const a = relu(state.n1.w1 * x + state.n1.w2 * y + state.n1.b);
        const b = relu(state.n2.w1 * x + state.n2.w2 * y + state.n2.b);
        const o = state.out.a * a + state.out.b * b + state.out.c;
        root.append(svg('rect', {
          x: X(x) - (size - 2 * PAD) / (2 * (N - 1)),
          y: Yc(y) - (size - 2 * PAD) / (2 * (N - 1)),
          width: (size - 2 * PAD) / (N - 1) + 1,
          height: (size - 2 * PAD) / (N - 1) + 1,
          fill: o > 0.5 ? c1col : c0col,
          opacity: 0.07 + Math.min(0.2, Math.abs(o - 0.5) * 0.14),
        }));
      }
    }

    // Each hidden neuron's line: w1·x + w2·y + b = 0
    const drawLine = (n, color, label, dy) => {
      if (Math.abs(n.w2) < 1e-9 && Math.abs(n.w1) < 1e-9) return;
      let p1, p2;
      if (Math.abs(n.w2) > 1e-9) {
        const yAt = (x) => -(n.w1 * x + n.b) / n.w2;
        p1 = [-0.4, yAt(-0.4)];
        p2 = [1.4, yAt(1.4)];
      } else {
        const xv = -n.b / n.w1;
        p1 = [xv, -0.4];
        p2 = [xv, 1.4];
      }
      root.append(svg('line', {
        x1: X(p1[0]), y1: Yc(p1[1]), x2: X(p2[0]), y2: Yc(p2[1]),
        stroke: color, 'stroke-width': 2.4,
      }));
      root.append(svg('text', {
        x: X(1.34), y: Yc(p2[1]) + dy, 'text-anchor': 'end',
        'font-size': 10.5, fill: color, 'font-weight': 700,
      }, label));
    };
    drawLine(state.n1, c1, 'neuron 1 switches on here', -6);
    drawLine(state.n2, c3, 'neuron 2 switches on here', 14);

    // unit square + points
    root.append(svg('rect', {
      x: X(0), y: Yc(1), width: X(1) - X(0), height: Yc(0) - Yc(1),
      fill: 'none', stroke: line, 'stroke-dasharray': '3 4',
    }));
    let correct = 0;
    for (const p of PTS) {
      const a = relu(state.n1.w1 * p.x + state.n1.w2 * p.y + state.n1.b);
      const b = relu(state.n2.w1 * p.x + state.n2.w2 * p.y + state.n2.b);
      const o = state.out.a * a + state.out.b * b + state.out.c;
      if ((o > 0.5 ? 1 : 0) === p.label) correct++;
      root.append(svg('circle', {
        cx: X(p.x), cy: Yc(p.y), r: 12,
        fill: p.label ? c1col : c0col, stroke: surface, 'stroke-width': 2.5,
      }));
      root.append(svg('text', {
        x: X(p.x), y: Yc(p.y) + 4, 'text-anchor': 'middle', 'font-size': 11,
        fill: '#fff', 'font-weight': 700, 'font-family': 'ui-monospace, monospace',
      }, String(p.label)));
    }

    root.append(svg('text', {
      x: size / 2, y: size - 12, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
    }, 'x₁'));
    root.append(svg('text', {
      x: 12, y: size / 2, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
      transform: `rotate(-90 12 ${size / 2})`,
    }, 'x₂'));

    readout.innerHTML =
      `${correct} of 4 correct.  The shaded band between the two lines is where ` +
      `neuron 1 is on and neuron 2 is <em>not</em> — and that band is exactly the answer.`;

    root.setAttribute('aria-label',
      'The input space with the four XOR points. Two straight lines are drawn, one per ' +
      'hidden neuron, showing where each switches on. The region between the two lines is ' +
      'shaded as the positive class, and it contains exactly the two points labelled 1.');
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return { draw, set(w) { Object.assign(state, w); draw(); }, get state() { return state; } };
}

/* --- 3. watch the weights move ---------------------------------------------- */

/**
 * A 2-H-1 network trained on XOR by plain gradient descent, with everything
 * exposed: one line per hidden neuron, the decision surface, the weight values
 * and the loss. The point is to watch random numbers become a solution — and
 * to see how often they don't.
 *
 * The hidden-unit control is the interesting part. Two units is provably
 * enough for XOR, but only about half of random starts find a solution; three
 * finds one about four times in five. Extra capacity does not add
 * expressiveness here — it makes the search easier.
 */
export function xorTrainer(container, opts = {}) {
  const { size = 300, onStep = null } = opts;

  const PTS = [
    { x: [0, 0], y: 0 }, { x: [0, 1], y: 1 },
    { x: [1, 0], y: 1 }, { x: [1, 1], y: 0 },
  ];

  const state = { hidden: 2, seed: 1, lr: 0.5 };
  let W1, b1, W2, b2, step, history;

  function rngFrom(s) {
    let a = s >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
    };
  }

  /** Fresh random weights. A small positive bias keeps ReLU units alive at the
      start, which roughly triples how often training succeeds. */
  function init(seed, H) {
    const r = rngFrom(seed);
    W1 = []; b1 = []; W2 = [];
    for (let i = 0; i < H; i++) {
      W1.push([r() * 2.5, r() * 2.5]);
      b1.push(0.3);
      W2.push(r() * 2.5);
    }
    b2 = r();
    step = 0;
    history = [];
  }

  function reset(seed = state.seed, H = state.hidden) {
    state.seed = seed;
    state.hidden = H;
    init(seed, H);
    draw();
  }

  const relu2 = (z) => Math.max(0, z);
  const sigmoid = (z) => 1 / (1 + Math.exp(-z));

  function forward(x) {
    const z = W1.map((w, i) => w[0] * x[0] + w[1] * x[1] + b1[i]);
    const h = z.map(relu2);
    const o = sigmoid(h.reduce((a, v, i) => a + v * W2[i], 0) + b2);
    return { z, h, o };
  }

  function trainStep() {
    const H = W1.length;
    const gW1 = W1.map(() => [0, 0]);
    const gb1 = W1.map(() => 0);
    const gW2 = W2.map(() => 0);
    let gb2 = 0;
    let loss = 0;

    for (const p of PTS) {
      const { z, h, o } = forward(p.x);
      loss += -(p.y * Math.log(o + 1e-9) + (1 - p.y) * Math.log(1 - o + 1e-9));
      const d = o - p.y;                       // sigmoid + cross-entropy
      gb2 += d;
      for (let i = 0; i < H; i++) {
        gW2[i] += d * h[i];
        const dh = d * W2[i] * (z[i] > 0 ? 1 : 0);   // the ReLU gate
        gW1[i][0] += dh * p.x[0];
        gW1[i][1] += dh * p.x[1];
        gb1[i] += dh;
      }
    }

    const n = PTS.length;
    for (let i = 0; i < W1.length; i++) {
      W1[i][0] -= (state.lr * gW1[i][0]) / n;
      W1[i][1] -= (state.lr * gW1[i][1]) / n;
      b1[i] -= (state.lr * gb1[i]) / n;
      W2[i] -= (state.lr * gW2[i]) / n;
    }
    b2 -= (state.lr * gb2) / n;

    step++;
    history.push(loss / n);
    if (history.length > 600) history.shift();
    return loss / n;
  }

  /** Run many independent starts headlessly and report the success rate. */
  function successRate(H, trials = 30, steps = 4000) {
    const saved = { W1, b1, W2, b2, step, history };
    let ok = 0;
    for (let s = 1000; s < 1000 + trials; s++) {
      init(s, H);
      for (let i = 0; i < steps; i++) trainStep();
      if (history[history.length - 1] < 0.02) ok++;
    }
    ({ W1, b1, W2, b2, step, history } = saved);
    return ok / trials;
  }

  /* --- rendering ---------------------------------------------------------- */

  const plot = svg('svg', {
    viewBox: `0 0 ${size} ${size}`, width: size, height: size,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const lossSvg = svg('svg', {
    viewBox: `0 0 ${size} 92`, width: size, height: 92,
    style: 'max-width:100%;height:auto;', 'aria-hidden': 'true',
  });
  const table = el('div', { class: 'readout' });
  const verdict = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(
    el('div', { style: 'display:flex;flex-wrap:wrap;gap:1rem;align-items:flex-start' },
      el('div', {}, plot),
      el('div', { style: 'flex:1;min-width:230px' }, lossSvg, table)),
    verdict,
  );

  const PAD = 34;
  const X = (v) => PAD + ((v + 0.35) / 1.7) * (size - 2 * PAD);
  const Yc = (v) => size - PAD - ((v + 0.35) / 1.7) * (size - 2 * PAD);
  const LINE_COLORS = ['--c1', '--c3', '--c5', '--c4'];

  function draw() {
    plot.replaceChildren();
    lossSvg.replaceChildren();
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const attn = token('--attn', '#b4530a');
    const c0col = token('--c6', '#2f72b8');
    const c1col = token('--c2', '#c4801f');
    const surface = token('--surface', '#fff');
    const pos = token('--pos', '#1c7a3e');

    // the decision surface
    const N = 26;
    const cell = (size - 2 * PAD) / (N - 1);
    for (let i = 0; i < N; i++) {
      for (let j = 0; j < N; j++) {
        const x = -0.35 + (1.7 * i) / (N - 1);
        const y = -0.35 + (1.7 * j) / (N - 1);
        const o = forward([x, y]).o;
        plot.append(svg('rect', {
          x: X(x) - cell / 2, y: Yc(y) - cell / 2,
          width: cell + 1, height: cell + 1,
          fill: o > 0.5 ? c1col : c0col,
          opacity: 0.06 + Math.abs(o - 0.5) * 0.34,
        }));
      }
    }

    // one line per hidden neuron: where it switches on
    W1.forEach((w, i) => {
      const color = token(LINE_COLORS[i % LINE_COLORS.length], '#333');
      if (Math.abs(w[1]) < 1e-6 && Math.abs(w[0]) < 1e-6) return;
      let p1, p2;
      if (Math.abs(w[1]) > 1e-6) {
        const yAt = (x) => -(w[0] * x + b1[i]) / w[1];
        p1 = [-0.35, yAt(-0.35)];
        p2 = [1.35, yAt(1.35)];
      } else {
        const xv = -b1[i] / w[0];
        p1 = [xv, -0.35];
        p2 = [xv, 1.35];
      }
      plot.append(svg('line', {
        x1: X(p1[0]), y1: Yc(p1[1]), x2: X(p2[0]), y2: Yc(p2[1]),
        stroke: color, 'stroke-width': 2.2, opacity: .95,
      }));
    });

    // the data
    let correct = 0;
    for (const p of PTS) {
      const o = forward(p.x).o;
      if ((o > 0.5 ? 1 : 0) === p.y) correct++;
      plot.append(svg('circle', {
        cx: X(p.x[0]), cy: Yc(p.x[1]), r: 11,
        fill: p.y ? c1col : c0col, stroke: surface, 'stroke-width': 2.5,
      }));
      plot.append(svg('text', {
        x: X(p.x[0]), y: Yc(p.x[1]) + 4, 'text-anchor': 'middle', 'font-size': 11,
        fill: '#fff', 'font-weight': 700, 'font-family': 'ui-monospace, monospace',
      }, String(p.y)));
    }

    plot.append(svg('text', {
      x: PAD, y: 18, 'font-size': 11, 'font-weight': 600,
      fill: correct === 4 ? pos : faint,
    }, `step ${step}   ·   ${correct} of 4 correct`));

    // loss curve
    const cur = history[history.length - 1];
    if (history.length > 1) {
      const hi = Math.max(...history);
      const lo = Math.min(...history);
      const LX = (i) => 8 + (i / (history.length - 1)) * (size - 16);
      const LY = (v) => 82 - ((v - lo) / (hi - lo || 1)) * 62;
      lossSvg.append(svg('polyline', {
        points: history.map((v, i) => `${LX(i).toFixed(1)},${LY(v).toFixed(1)}`).join(' '),
        fill: 'none', stroke: attn, 'stroke-width': 2,
      }));
      lossSvg.append(svg('text', { x: 8, y: 12, 'font-size': 10, fill: faint },
        `loss ${fmt(cur, 4)}`));
    } else {
      lossSvg.append(svg('text', { x: 8, y: 48, 'font-size': 11, fill: faint },
        'press Step or Train to begin'));
    }

    table.innerHTML = W1.map((w, i) =>
      `<strong style="color:var(--ink)">hidden ${i + 1}</strong>  ` +
      `w=[${fmt(w[0])}, ${fmt(w[1])}]  b=${fmt(b1[i])}   out w=${fmt(W2[i])}`
    ).join('\n') + `\n<strong style="color:var(--ink)">output bias</strong>  ${fmt(b2)}`;

    // Say something useful about where it has got to.
    const deadUnits = W1.map((_, i) =>
      PTS.every((p) => forward(p.x).z[i] <= 0)).filter(Boolean).length;

    if (correct === 4 && cur < 0.05) {
      verdict.innerHTML =
        `<span class="hl">Solved.</span> Look at the lines: they have slid into place so the ` +
        `two orange points sit in a band of their own.`;
    } else if (step > 1500 && cur > 0.2) {
      verdict.innerHTML =
        `<span class="hl2">Stuck.</span> ` +
        (deadUnits > 0
          ? `${deadUnits} hidden unit${deadUnits > 1 ? 's are' : ' is'} <em>dead</em> — negative for all four ` +
            `inputs, so ReLU outputs 0, so the gradient is 0, so it can never recover (chapter 3). `
          : `It has settled into a corner of weight space with no downhill path to a solution. `) +
        `This is not a bug. Press <em>New random start</em> — or add a hidden unit.`;
    } else if (step === 0) {
      verdict.innerHTML =
        `Random weights. The lines are in arbitrary places and the shading is meaningless.`;
    } else {
      verdict.innerHTML = `Training… watch the lines move.`;
    }

    plot.setAttribute('aria-label',
      `The XOR input space after ${step} training steps with ${W1.length} hidden units. ` +
      `One line is drawn per hidden neuron showing where it switches on, and the background ` +
      `is shaded by the network's prediction. ${correct} of the 4 points are currently ` +
      `classified correctly.`);

    onStep?.({ step, correct, loss: cur, solved: correct === 4 && cur < 0.05 });
  }

  reset(1, 2);
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw,
    reset,
    successRate,
    step(n = 1) {
      for (let i = 0; i < n; i++) trainStep();
      draw();
    },
    setHidden(H) { reset(state.seed, H); },
    newStart() { reset(state.seed + 1, state.hidden); },
    get info() { return { step, history, hidden: state.hidden, seed: state.seed }; },
  };
}
