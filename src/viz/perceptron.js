/* ---------------------------------------------------------------------------
   The XOR problem, made tangible.

   Two widgets, and between them they carry the whole argument:

     separatorPlot   four points and a line you can drag. AND and OR give way
                     in seconds. XOR does not, and cannot, and the failure has
                     to be felt rather than read.

     transformPlot   the same four points before and after a hidden layer.
                     Watch two of them land on the same spot — the space has
                     been folded — and a line suddenly works.

   Everything is computed, not drawn from a stored picture: the accuracy
   readouts come from actually classifying the points with the line you placed.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

/* --- the logic gates --------------------------------------------------------- */

export const GATES = {
  AND: {
    label: 'AND',
    note: 'fire only when both inputs are 1',
    points: [
      { x: 0, y: 0, label: 0 }, { x: 0, y: 1, label: 0 },
      { x: 1, y: 0, label: 0 }, { x: 1, y: 1, label: 1 },
    ],
    separable: true,
  },
  OR: {
    label: 'OR',
    note: 'fire when either input is 1',
    points: [
      { x: 0, y: 0, label: 0 }, { x: 0, y: 1, label: 1 },
      { x: 1, y: 0, label: 1 }, { x: 1, y: 1, label: 1 },
    ],
    separable: true,
  },
  NAND: {
    label: 'NAND',
    note: 'the opposite of AND',
    points: [
      { x: 0, y: 0, label: 1 }, { x: 0, y: 1, label: 1 },
      { x: 1, y: 0, label: 1 }, { x: 1, y: 1, label: 0 },
    ],
    separable: true,
  },
  XOR: {
    label: 'XOR',
    note: 'fire when the inputs DIFFER',
    points: [
      { x: 0, y: 0, label: 0 }, { x: 0, y: 1, label: 1 },
      { x: 1, y: 0, label: 1 }, { x: 1, y: 1, label: 0 },
    ],
    separable: false,
  },
};

/* --- widget 1: drag the line ------------------------------------------------- */

/**
 * Four points and a draggable decision line.
 *
 * The line is stored as two endpoints the learner drags. Classification uses
 * the sign of the cross product — which side of the line a point falls on —
 * so the accuracy readout is genuinely computed from where the line sits.
 */
export function separatorPlot(container, opts = {}) {
  const {
    gate = 'XOR',
    size = 320,
    onChange = null,
    showBest = false,
  } = opts;

  const state = {
    gate,
    /*
     * Endpoints in data coordinates (the unit square lives in 0..1).
     *
     * These MUST stay inside the drawn area. They used to sit at x = -0.35 and
     * x = 1.35, which with PAD = 52 maps to screen x of -24 and 344 in a 320-wide
     * viewBox — i.e. both grab handles rendered off-canvas, invisible and
     * impossible to hit. The line still drew (it is extended past the box on
     * purpose), so the widget looked fine and simply could not be used.
     */
    a: { x: 0.14, y: 0.62 },
    b: { x: 0.86, y: 0.62 },
    flipped: false,
    attempts: 0,
  };

  // How far an endpoint may stray. Kept well inside the viewBox so the handle,
  // its ring and its hit area all remain fully visible at the extremes.
  const LIMIT = { lo: -0.06, hi: 1.06 };
  const clamp = (v) => Math.max(LIMIT.lo, Math.min(LIMIT.hi, v));

  const root = svg('svg', {
    viewBox: `0 0 ${size} ${size}`, width: size, height: size,
    style: 'max-width:100%;height:auto;touch-action:none;',
    role: 'group',
    'aria-label':
      'Four labelled points and a straight decision line you can drag. ' +
      'Tab to an endpoint and use the arrow keys to move it.',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  /*
   * Two layers, and the split is load-bearing.
   *
   * `gContent` is wiped and rebuilt on every redraw. The drag handles live in
   * `gHandles` and are created exactly once, because a redraw fires on every
   * pointermove — destroying and replacing the element mid-drag drops the
   * pointer capture with it, and the handle stops following the cursor after
   * the first event.
   */
  const gContent = svg('g');
  const gHandles = svg('g');
  root.append(gContent, gHandles);

  const PAD = 52;
  const px = (x) => PAD + x * (size - 2 * PAD);
  const py = (y) => size - PAD - y * (size - 2 * PAD);
  const ux = (sx) => (sx - PAD) / (size - 2 * PAD);
  const uy = (sy) => (size - PAD - sy) / (size - 2 * PAD);

  /** Which side of the line is this point on? */
  function side(p) {
    const { a, b } = state;
    const cross = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
    return state.flipped ? -cross : cross;
  }

  function score() {
    const pts = GATES[state.gate].points;
    let correct = 0;
    for (const p of pts) {
      const predicted = side(p) > 0 ? 1 : 0;
      if (predicted === p.label) correct++;
    }
    return correct;
  }

  /*
   * Created once. Recreating these inside draw() is what broke dragging.
   *
   * Each handle is a group of four things, and all four earn their place:
   *   hit    a large transparent circle, so a fingertip on a phone can find it
   *   ring   a soft halo, so the grab point reads as raised off the plot
   *   dot    the visible knob itself — this is the focusable slider
   *   grip   three white bars, the universal "this thing moves" marking
   */
  const handles = {};
  for (const key of ['a', 'b']) {
    const g = svg('g', { cursor: 'grab' });
    const hit = svg('circle', { r: 22, fill: 'transparent' });
    const ring = svg('circle', { r: 15, fill: 'none', 'stroke-width': 2, opacity: 0.35 });
    const dot = svg('circle', {
      r: 10, 'stroke-width': 2.5, cursor: 'grab', tabindex: '0', role: 'slider',
      'aria-label': `Line endpoint ${key.toUpperCase()}`,
      'aria-valuemin': LIMIT.lo, 'aria-valuemax': LIMIT.hi,
    });
    const grip = svg('g', { 'pointer-events': 'none' });
    for (const dy of [-3.2, 0, 3.2]) {
      grip.append(svg('line', {
        x1: -3.8, y1: dy, x2: 3.8, y2: dy,
        stroke: '#fff', 'stroke-width': 1.4, 'stroke-linecap': 'round', opacity: 0.9,
      }));
    }
    g.append(hit, ring, dot, grip);
    // Bind to the group so the halo and hit area drag too, and to the dot so
    // keyboard focus lands somewhere that actually handles arrow keys.
    bindHandle(g, key, dot);
    gHandles.append(g);
    handles[key] = { g, hit, ring, dot, grip };
  }

  // A one-time nudge. Removed for good the moment the learner moves anything.
  const hintLabel = svg('g', { 'pointer-events': 'none' });
  root.append(hintLabel);

  function draw() {
    gContent.replaceChildren();
    const ink = token('--ink', '#111');
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const strong = token('--line-strong', '#bbb');
    const c0 = token('--c6', '#2f72b8');
    const c1 = token('--c2', '#c4801f');
    const accent = token('--accent', '#0d7c74');
    const neg = token('--neg', '#b3261e');
    const surface = token('--surface', '#fff');

    const g = GATES[state.gate];

    // Shade the two half-planes so "the line divides space" is visible.
    const big = size * 2;
    const dx = state.b.x - state.a.x;
    const dy = state.b.y - state.a.y;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    const mid = { x: (state.a.x + state.b.x) / 2, y: (state.a.y + state.b.y) / 2 };
    const sgn = state.flipped ? -1 : 1;

    const halfPlane = (dir, color) => {
      const ax = px(state.a.x) - (dx / len) * big;
      const ay = py(state.a.y) + (dy / len) * big;
      const bx = px(state.b.x) + (dx / len) * big;
      const by = py(state.b.y) - (dy / len) * big;
      const ox = nx * big * dir;
      const oy = -ny * big * dir;
      gContent.append(svg('polygon', {
        points: `${ax},${ay} ${bx},${by} ${bx + ox},${by + oy} ${ax + ox},${ay + oy}`,
        fill: color, opacity: .10,
      }));
    };
    halfPlane(sgn, c1);
    halfPlane(-sgn, c0);

    // Grid box for the unit square.
    gContent.append(svg('rect', {
      x: px(0), y: py(1), width: px(1) - px(0), height: py(0) - py(1),
      fill: 'none', stroke: line, 'stroke-dasharray': '3 4',
    }));
    for (const v of [0, 1]) {
      gContent.append(svg('text', {
        x: px(v), y: py(0) + 18, 'text-anchor': 'middle',
        'font-size': 11, fill: faint, 'font-family': 'ui-monospace, monospace',
      }, String(v)));
      gContent.append(svg('text', {
        x: px(0) - 12, y: py(v) + 4, 'text-anchor': 'end',
        'font-size': 11, fill: faint, 'font-family': 'ui-monospace, monospace',
      }, String(v)));
    }
    gContent.append(svg('text', {
      x: size / 2, y: size - 12, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
    }, 'input x₁'));
    gContent.append(svg('text', {
      x: 14, y: size / 2, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
      transform: `rotate(-90 14 ${size / 2})`,
    }, 'input x₂'));

    // The line itself, extended past the box.
    const ex1 = px(state.a.x) - (dx / len) * big;
    const ey1 = py(state.a.y) + (dy / len) * big;
    const ex2 = px(state.b.x) + (dx / len) * big;
    const ey2 = py(state.b.y) - (dy / len) * big;
    gContent.append(svg('line', {
      x1: ex1, y1: ey1, x2: ex2, y2: ey2,
      stroke: ink, 'stroke-width': 2.2, opacity: .75,
    }));

    // The four points.
    for (const p of g.points) {
      const predicted = side(p) > 0 ? 1 : 0;
      const right = predicted === p.label;
      const cx = px(p.x);
      const cy = py(p.y);

      gContent.append(svg('circle', {
        cx, cy, r: 13,
        fill: p.label ? c1 : c0,
        stroke: right ? surface : neg,
        'stroke-width': right ? 2.5 : 3.5,
      }));
      gContent.append(svg('text', {
        x: cx, y: cy + 4.5, 'text-anchor': 'middle', 'font-size': 12,
        'font-weight': 700, fill: '#fff', 'pointer-events': 'none',
        'font-family': 'ui-monospace, monospace',
      }, String(p.label)));

      if (!right) {
        gContent.append(svg('text', {
          x: cx + 17, y: cy - 12, 'font-size': 15, fill: neg, 'font-weight': 700,
        }, '✕'));
      }
    }

    // Move the persistent handles; never recreate them (see the note above).
    for (const key of ['a', 'b']) {
      const p = state[key];
      const h = handles[key];
      // Translate the whole group, so the hit area, halo, knob and grip marks
      // stay locked together and each keeps its own local geometry.
      h.g.setAttribute('transform', `translate(${px(p.x).toFixed(2)}, ${py(p.y).toFixed(2)})`);
      h.ring.setAttribute('stroke', accent);
      h.dot.setAttribute('fill', accent);
      h.dot.setAttribute('stroke', surface);
      h.dot.setAttribute('aria-valuenow', fmt(p.x, 2));
      h.dot.setAttribute('aria-valuetext', `at ${fmt(p.x, 2)}, ${fmt(p.y, 2)}`);
    }

    // "drag me" — shown until the learner moves something, then gone for good.
    hintLabel.replaceChildren();
    if (state.attempts === 0) {
      const hx = px(state.a.x);
      const hy = py(state.a.y);
      hintLabel.append(svg('path', {
        d: `M ${hx - 4} ${hy - 30} q -10 -10 -22 -6`,
        fill: 'none', stroke: accent, 'stroke-width': 1.6, 'stroke-linecap': 'round',
        'marker-end': '', opacity: 0.75,
      }));
      hintLabel.append(svg('text', {
        x: hx - 28, y: hy - 40, 'text-anchor': 'middle', 'font-size': 11,
        'font-weight': 600, fill: accent,
      }, 'drag me'));
    }

    const correct = score();
    const g4 = correct === 4;
    readout.innerHTML =
      `<span class="${g4 ? 'hl' : 'hl2'}">${correct} of 4 correct</span>` +
      (g4 ? '   — separated.' : '   — keep trying.') +
      (state.attempts > 6 && !g4 && state.gate === 'XOR'
        ? '\nNo line exists that does this. That is the point.'
        : '');

    root.setAttribute('aria-label',
      `${g.label} gate. Four points at the corners of a square, each labelled 0 or 1. ` +
      `The current line classifies ${correct} of 4 correctly.` +
      (g.separable ? '' : ' No straight line can classify all four.'));

    onChange?.({ correct, gate: state.gate });
  }

  function bindHandle(handle, key, focusTarget = handle) {
    let dragging = false;
    const move = (evt) => {
      if (!dragging) return;
      const pt = root.createSVGPoint();
      pt.x = evt.clientX;
      pt.y = evt.clientY;
      const local = pt.matrixTransform(root.getScreenCTM().inverse());
      // Clamped, so an endpoint can never be dragged off the canvas and lost.
      state[key] = { x: clamp(ux(local.x)), y: clamp(uy(local.y)) };
      state.attempts++;
      draw();
    };
    handle.addEventListener('pointerdown', (e) => {
      dragging = true;
      handle.setPointerCapture(e.pointerId);
      handle.setAttribute('cursor', 'grabbing');
      e.preventDefault();
    });
    handle.addEventListener('pointermove', move);
    const end = (e) => {
      if (!dragging) return;
      dragging = false;
      handle.setAttribute('cursor', 'grab');
      try { handle.releasePointerCapture(e.pointerId); } catch { /* already gone */ }
    };
    handle.addEventListener('pointerup', end);
    handle.addEventListener('pointercancel', end);
    focusTarget.addEventListener('keydown', (e) => {
      const step = e.shiftKey ? 0.2 : 0.05;
      const d = {
        ArrowLeft: [-step, 0], ArrowRight: [step, 0],
        ArrowUp: [0, step], ArrowDown: [0, -step],
      }[e.key];
      if (!d) return;
      e.preventDefault();
      state[key] = {
        x: clamp(state[key].x + d[0]),
        y: clamp(state[key].y + d[1]),
      };
      state.attempts++;
      draw();
    });
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw,
    setGate(g) { state.gate = g; state.attempts = 0; draw(); },
    flip() { state.flipped = !state.flipped; draw(); },
    reset() {
      state.a = { x: 0.14, y: 0.62 };
      state.b = { x: 0.86, y: 0.62 };
      state.flipped = false;
      state.attempts = 0;
      draw();
    },
    get correct() { return score(); },
  };
}

/* --- the gallery: all four gates at a glance ---------------------------------- */

/**
 * Small multiples. Each gate with the best line a perceptron can draw, found by
 * brute force over a grid of lines rather than asserted — so the "3 of 4" on
 * XOR is a measured result.
 */
export function gateGallery(container, { cell = 168 } = {}) {
  const wrap = el('div', {
    style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:.9rem',
  });
  container.replaceChildren();
  container.append(wrap);

  /** Search weight space for the line that gets the most points right. */
  function bestLine(points) {
    let best = { correct: -1, w1: 0, w2: 0, b: 0 };
    const R = 12;
    for (let i = -R; i <= R; i++) {
      for (let j = -R; j <= R; j++) {
        for (let k = -R * 2; k <= R * 2; k++) {
          const w1 = i / 4, w2 = j / 4, b = k / 8;
          let correct = 0;
          for (const p of points) {
            const out = w1 * p.x + w2 * p.y + b > 0 ? 1 : 0;
            if (out === p.label) correct++;
          }
          if (correct > best.correct) best = { correct, w1, w2, b };
          if (best.correct === points.length) return best;
        }
      }
    }
    return best;
  }

  function draw() {
    wrap.replaceChildren();
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const ink = token('--ink', '#111');
    const c0 = token('--c6', '#2f72b8');
    const c1 = token('--c2', '#c4801f');
    const neg = token('--neg', '#b3261e');
    const pos = token('--pos', '#1c7a3e');
    const surface = token('--surface', '#fff');

    for (const [key, gate] of Object.entries(GATES)) {
      const fit = bestLine(gate.points);
      const PAD = 34;
      const X = (v) => PAD + v * (cell - 2 * PAD);
      const Y = (v) => cell - PAD - v * (cell - 2 * PAD);

      const s = svg('svg', {
        viewBox: `0 0 ${cell} ${cell}`, width: cell, height: cell,
        style: 'max-width:100%;height:auto;', role: 'img',
        'aria-label':
          `${gate.label}: four points, best straight line classifies ` +
          `${fit.correct} of 4.`,
      });

      s.append(svg('rect', {
        x: X(0), y: Y(1), width: X(1) - X(0), height: Y(0) - Y(1),
        fill: 'none', stroke: line, 'stroke-dasharray': '3 4',
      }));

      // Draw w1*x + w2*y + b = 0 across the panel.
      if (Math.abs(fit.w2) > 1e-9) {
        const yAt = (x) => -(fit.w1 * x + fit.b) / fit.w2;
        s.append(svg('line', {
          x1: X(-0.3), y1: Y(yAt(-0.3)), x2: X(1.3), y2: Y(yAt(1.3)),
          stroke: ink, 'stroke-width': 2, opacity: .7,
        }));
      } else if (Math.abs(fit.w1) > 1e-9) {
        const xv = -fit.b / fit.w1;
        s.append(svg('line', {
          x1: X(xv), y1: Y(-0.3), x2: X(xv), y2: Y(1.3),
          stroke: ink, 'stroke-width': 2, opacity: .7,
        }));
      }

      for (const p of gate.points) {
        const out = fit.w1 * p.x + fit.w2 * p.y + fit.b > 0 ? 1 : 0;
        const right = out === p.label;
        s.append(svg('circle', {
          cx: X(p.x), cy: Y(p.y), r: 10,
          fill: p.label ? c1 : c0,
          stroke: right ? surface : neg, 'stroke-width': right ? 2 : 3,
        }));
        s.append(svg('text', {
          x: X(p.x), y: Y(p.y) + 4, 'text-anchor': 'middle', 'font-size': 10,
          fill: '#fff', 'font-weight': 700, 'font-family': 'ui-monospace, monospace',
        }, String(p.label)));
      }

      const card = el('div', { style: 'text-align:center' });
      card.append(el('div', {
        style: 'font-weight:650;font-size:.92rem;margin-bottom:.15rem',
      }, gate.label));
      card.append(s);
      card.append(el('div', {
        style: `font-size:.78rem;margin-top:.2rem;color:${fit.correct === 4 ? pos : neg};font-weight:600`,
      }, fit.correct === 4 ? '✓ 4 of 4' : `✕ best possible: ${fit.correct} of 4`));
      card.append(el('div', {
        style: 'font-size:.72rem;color:var(--ink-faint);margin-top:.1rem',
      }, gate.note));
      wrap.append(card);
    }
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);
  return { draw };
}

/* --- widget 2: the fold ------------------------------------------------------- */

/**
 * Input space on the left, hidden space on the right.
 *
 * The hidden layer is the classic exact solution:
 *   h₁ = relu(x₁ + x₂)       "how many inputs are on?"
 *   h₂ = relu(x₁ + x₂ − 1)   "how many beyond the first?"
 *
 * The two XOR-true corners, (0,1) and (1,0), both map to (1, 0). They land on
 * top of each other. Once that has happened a line separates the classes
 * trivially — and that collapse is the entire trick.
 */
export function transformPlot(container, opts = {}) {
  const { size = 300, showLine = true } = opts;

  const state = { t: 1, w: [[1, 1], [1, 1]], b: [0, -1] };

  const root = svg('svg', {
    viewBox: `0 0 ${size * 2 + 70} ${size + 40}`,
    width: size * 2 + 70, height: size + 40,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  const PTS = [
    { x: 0, y: 0, label: 0 },
    { x: 0, y: 1, label: 1 },
    { x: 1, y: 0, label: 1 },
    { x: 1, y: 1, label: 0 },
  ];

  const relu = (v) => Math.max(0, v);

  function hidden(p) {
    return [
      relu(state.w[0][0] * p.x + state.w[0][1] * p.y + state.b[0]),
      relu(state.w[1][0] * p.x + state.w[1][1] * p.y + state.b[1]),
    ];
  }

  function draw() {
    root.replaceChildren();
    const faint = token('--ink-faint', '#999');
    const dim = token('--ink-dim', '#555');
    const line = token('--line', '#ddd');
    const ink = token('--ink', '#111');
    const c0 = token('--c6', '#2f72b8');
    const c1 = token('--c2', '#c4801f');
    const accent = token('--accent', '#0d7c74');
    const surface = token('--surface', '#fff');

    const PAD = 44;
    const panelW = size;

    // Shared plot helper for a panel with its own x/y range.
    const panel = (ox, xLo, xHi, yLo, yHi, title, sub) => {
      const X = (v) => ox + PAD + ((v - xLo) / (xHi - xLo)) * (panelW - 2 * PAD);
      const Y = (v) => size - PAD - ((v - yLo) / (yHi - yLo)) * (size - 2 * PAD);

      root.append(svg('text', {
        x: ox + panelW / 2, y: 16, 'text-anchor': 'middle',
        'font-size': 12, 'font-weight': 600, fill: ink,
      }, title));
      root.append(svg('text', {
        x: ox + panelW / 2, y: 31, 'text-anchor': 'middle',
        'font-size': 10, fill: faint,
      }, sub));

      // axes
      root.append(svg('line', {
        x1: X(xLo), y1: Y(yLo), x2: X(xHi), y2: Y(yLo), stroke: line,
      }));
      root.append(svg('line', {
        x1: X(xLo), y1: Y(yLo), x2: X(xLo), y2: Y(yHi), stroke: line,
      }));
      return { X, Y };
    };

    const left = panel(0, -0.25, 1.25, -0.25, 1.25,
      'input space', 'what the perceptron sees');
    const right = panel(panelW + 70, -0.3, 2.3, -0.3, 1.3,
      'hidden space', 'after h = relu(Wx + b)');

    root.append(svg('text', {
      x: 24, y: size - 16, 'font-size': 10, fill: faint,
    }, 'x₁'));
    root.append(svg('text', {
      x: panelW + 94, y: size - 16, 'font-size': 10, fill: faint,
    }, 'h₁'));

    // The separating line in hidden space: h1 - 2*h2 = 0.5
    if (showLine && state.t > 0.85) {
      const y1 = (right.X(0) !== undefined) ? 0 : 0;
      // h1 - 2 h2 = 0.5  ->  h2 = (h1 - 0.5) / 2
      const hx0 = -0.3, hx1 = 2.3;
      root.append(svg('line', {
        x1: right.X(hx0), y1: right.Y((hx0 - 0.5) / 2),
        x2: right.X(hx1), y2: right.Y((hx1 - 0.5) / 2),
        stroke: ink, 'stroke-width': 2.2, opacity: .8 * ((state.t - 0.85) / 0.15),
      }));
    }

    // Interpolate each point from its input position to its hidden position,
    // so the fold is something you watch happen rather than infer.
    const collapsed = new Map();
    for (const p of PTS) {
      const h = hidden(p);
      const key = `${h[0].toFixed(3)},${h[1].toFixed(3)}`;
      collapsed.set(key, (collapsed.get(key) || 0) + 1);
    }

    for (const p of PTS) {
      const h = hidden(p);
      const color = p.label ? c1 : c0;

      // left panel: the original
      root.append(svg('circle', {
        cx: left.X(p.x), cy: left.Y(p.y), r: 11,
        fill: color, stroke: surface, 'stroke-width': 2,
      }));
      root.append(svg('text', {
        x: left.X(p.x), y: left.Y(p.y) + 4, 'text-anchor': 'middle',
        'font-size': 11, fill: '#fff', 'font-weight': 700,
        'font-family': 'ui-monospace, monospace',
      }, String(p.label)));
      root.append(svg('text', {
        x: left.X(p.x), y: left.Y(p.y) - 17, 'text-anchor': 'middle',
        'font-size': 9.5, fill: dim, 'font-family': 'ui-monospace, monospace',
      }, `(${p.x},${p.y})`));

      // right panel: the transformed position, eased in
      const t = state.t;
      const hx = p.x + (h[0] - p.x) * t;
      const hy = p.y + (h[1] - p.y) * t;

      const key = `${h[0].toFixed(3)},${h[1].toFixed(3)}`;
      const isCollapsed = collapsed.get(key) > 1;

      if (isCollapsed && t > 0.9) {
        root.append(svg('circle', {
          cx: right.X(hx), cy: right.Y(hy), r: 17,
          fill: 'none', stroke: color, 'stroke-width': 1.5,
          'stroke-dasharray': '3 3', opacity: .8,
        }));
      }
      root.append(svg('circle', {
        cx: right.X(hx), cy: right.Y(hy), r: 11,
        fill: color, stroke: surface, 'stroke-width': 2, opacity: .92,
      }));
      root.append(svg('text', {
        x: right.X(hx), y: right.Y(hy) + 4, 'text-anchor': 'middle',
        'font-size': 11, fill: '#fff', 'font-weight': 700,
        'font-family': 'ui-monospace, monospace',
      }, String(p.label)));
    }

    // Label the collapse, once it has happened.
    if (state.t > 0.9) {
      const h = hidden(PTS[1]);
      root.append(svg('text', {
        x: right.X(h[0]), y: right.Y(h[1]) + 34, 'text-anchor': 'middle',
        'font-size': 10, fill: accent, 'font-weight': 600,
      }, 'both 1s land here'));
    }

    // arrow between panels
    root.append(svg('line', {
      x1: panelW + 8, y1: size / 2, x2: panelW + 58, y2: size / 2,
      stroke: accent, 'stroke-width': 2,
    }));
    root.append(svg('polygon', {
      points: `${panelW + 62},${size / 2} ${panelW + 52},${size / 2 - 5} ${panelW + 52},${size / 2 + 5}`,
      fill: accent,
    }));

    const rows = PTS.map((p) => {
      const h = hidden(p);
      return `(${p.x},${p.y}) → (${fmt(h[0], 0)},${fmt(h[1], 0)})  label ${p.label}`;
    });
    readout.innerHTML =
      `h₁ = relu(x₁ + x₂)      h₂ = relu(x₁ + x₂ − 1)\n` +
      rows.join('\n') +
      `\n\n<span class="hl">(0,1) and (1,0) both map to (1,0)</span> — the two ` +
      `points a line could never separate are now the same point.`;

    root.setAttribute('aria-label',
      'Two panels. On the left, the four XOR points at the corners of a square, with the ' +
      'two points labelled 1 on opposite diagonals. On the right, the same points after ' +
      'passing through a two-unit hidden layer: the points (0,1) and (1,0) have both moved ' +
      'to the same position (1,0), while (0,0) maps to (0,0) and (1,1) maps to (2,1). In ' +
      'this new space a single straight line separates the classes.');
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  let timer = null;
  return {
    draw,
    set(patch) { Object.assign(state, patch); draw(); },
    /** Animate the fold from input space to hidden space. */
    animate() {
      if (timer) clearInterval(timer);
      state.t = 0;
      draw();
      const start = performance.now();
      timer = setInterval(() => {
        const p = Math.min(1, (performance.now() - start) / 1400);
        // ease-in-out, so the collapse reads as deliberate
        state.t = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
        draw();
        if (p >= 1) { clearInterval(timer); timer = null; }
      }, 1000 / 60);
    },
    stop() { if (timer) { clearInterval(timer); timer = null; } },
  };
}
