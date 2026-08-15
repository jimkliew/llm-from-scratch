/* ---------------------------------------------------------------------------
   Two draggable vectors on a plane.

   This is the first real interaction in the course, and it carries a lot: the
   dot product stops being a formula and becomes "how much do these two arrows
   agree?". Everything later — attention scores, similarity, projections —
   leans on the intuition built here.

   Fully keyboard operable: Tab to a vector, then arrow keys.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

const SIZE = 380;
const RANGE = 4;              // plane spans -RANGE .. +RANGE
const UNIT = SIZE / (RANGE * 2);
const STEP = 0.25;            // keyboard nudge

export function vectorPlane(container, opts = {}) {
  const {
    a = { x: 3, y: 1 },
    b = { x: 1, y: 2.5 },
    labels = ['q', 'k'],
    showProjection = true,
    onChange = null,
  } = opts;

  const state = { a: { ...a }, b: { ...b } };
  const readout = el('div', { class: 'readout' });

  const root = svg('svg', {
    viewBox: `0 0 ${SIZE} ${SIZE}`,
    width: SIZE, height: SIZE,
    class: 'viz-plane',
    style: 'max-width:100%;height:auto;touch-action:none;',
    role: 'group',
    'aria-label': 'Two vectors on a plane. Tab to a vector, then use the arrow keys to move it.',
  });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  /* --- coordinate helpers ------------------------------------------------ */

  const px = (x) => SIZE / 2 + x * UNIT;
  const py = (y) => SIZE / 2 - y * UNIT;
  const ux = (sx) => (sx - SIZE / 2) / UNIT;
  const uy = (sy) => (SIZE / 2 - sy) / UNIT;
  const clampU = (v) => Math.max(-RANGE, Math.min(RANGE, v));

  /* --- static layer ------------------------------------------------------ */

  const gGrid = svg('g');
  const gProj = svg('g');
  const gVecs = svg('g');
  root.append(gGrid, gProj, gVecs);

  function drawGrid() {
    gGrid.replaceChildren();
    const line = token('--line', '#e0e0e0');
    const strong = token('--line-strong', '#bbb');

    for (let i = -RANGE; i <= RANGE; i++) {
      const major = i === 0;
      gGrid.append(svg('line', {
        x1: px(i), y1: 0, x2: px(i), y2: SIZE,
        stroke: major ? strong : line, 'stroke-width': major ? 1.25 : 1,
      }));
      gGrid.append(svg('line', {
        x1: 0, y1: py(i), x2: SIZE, y2: py(i),
        stroke: major ? strong : line, 'stroke-width': major ? 1.25 : 1,
      }));
    }
    // Axis ticks, so the scale is legible without hovering.
    for (const i of [-3, -2, -1, 1, 2, 3]) {
      gGrid.append(svg('text', {
        x: px(i), y: py(0) + 13, 'text-anchor': 'middle',
        'font-size': 9, fill: token('--ink-faint', '#999'),
        'font-family': 'ui-monospace, monospace',
      }, String(i)));
    }
  }

  /* --- vectors ------------------------------------------------------------ */

  function arrow(key, colorToken, label) {
    const color = token(colorToken, '#333');
    const shaft = svg('line', {
      x1: px(0), y1: py(0), x2: 0, y2: 0,
      stroke: color, 'stroke-width': 3, 'stroke-linecap': 'round',
    });
    const head = svg('polygon', { points: '0,0', fill: color });
    const grip = svg('circle', {
      r: 13, fill: color, opacity: .001, cursor: 'grab',
      tabindex: '0', role: 'slider',
      'aria-label': `Vector ${label}`,
    });
    const ring = svg('circle', {
      r: 8, fill: 'none', stroke: color, 'stroke-width': 1.5, opacity: .35,
    });
    const text = svg('text', {
      'font-size': 13, 'font-weight': 700, fill: color,
      'font-family': 'ui-monospace, monospace', 'pointer-events': 'none',
    }, label);

    const g = svg('g', {}, shaft, head, ring, grip, text);
    gVecs.append(g);
    return { shaft, head, grip, ring, text, key, color };
  }

  const vecA = arrow('a', '--c1', labels[0]);
  const vecB = arrow('b', '--c3', labels[1]);

  function placeArrow(v, vec) {
    const x = px(vec.x), y = py(vec.y);
    v.shaft.setAttribute('x2', x);
    v.shaft.setAttribute('y2', y);

    // Arrowhead: a small triangle rotated to point along the vector.
    const ang = Math.atan2(py(0) - y, x - px(0));
    const h = 11, wd = 6.5;
    const tipX = x, tipY = y;
    const bx = x - Math.cos(ang) * h, by = y + Math.sin(ang) * h;
    const nx = Math.sin(ang) * wd, ny = Math.cos(ang) * wd;
    v.head.setAttribute('points',
      `${tipX},${tipY} ${bx + nx},${by + ny} ${bx - nx},${by - ny}`);

    v.grip.setAttribute('cx', x);
    v.grip.setAttribute('cy', y);
    v.ring.setAttribute('cx', x);
    v.ring.setAttribute('cy', y);
    v.text.setAttribute('x', x + (vec.x >= 0 ? 14 : -20));
    v.text.setAttribute('y', y + (vec.y >= 0 ? -10 : 20));
    v.grip.setAttribute('aria-valuetext', `${v.key === 'a' ? labels[0] : labels[1]} equals ${fmt(vec.x, 2)}, ${fmt(vec.y, 2)}`);
  }

  /* --- projection & readout ---------------------------------------------- */

  function drawProjection() {
    gProj.replaceChildren();
    if (!showProjection) return;

    const { a: A, b: B } = state;
    const aa = A.x * A.x + A.y * A.y;
    if (aa < 1e-6) return;

    const t = (B.x * A.x + B.y * A.y) / aa;  // scalar projection factor
    const pxy = { x: A.x * t, y: A.y * t };

    gProj.append(svg('line', {
      x1: px(B.x), y1: py(B.y), x2: px(pxy.x), y2: py(pxy.y),
      stroke: token('--ink-faint', '#999'), 'stroke-width': 1.5,
      'stroke-dasharray': '3 4',
    }));
    gProj.append(svg('line', {
      x1: px(0), y1: py(0), x2: px(pxy.x), y2: py(pxy.y),
      stroke: token('--attn', '#b4530a'), 'stroke-width': 5,
      'stroke-linecap': 'round', opacity: .55,
    }));
  }

  function update(notify = true) {
    const { a: A, b: B } = state;
    const dot = A.x * B.x + A.y * B.y;
    const magA = Math.hypot(A.x, A.y);
    const magB = Math.hypot(B.x, B.y);
    const cos = magA && magB ? dot / (magA * magB) : 0;
    const deg = (Math.acos(Math.max(-1, Math.min(1, cos))) * 180) / Math.PI;

    placeArrow(vecA, A);
    placeArrow(vecB, B);
    drawProjection();

    const [la, lb] = labels;
    readout.innerHTML =
      `${la} = (${fmt(A.x)}, ${fmt(A.y)})   ${lb} = (${fmt(B.x)}, ${fmt(B.y)})\n` +
      `${la}·${lb} = ${fmt(A.x)}×${fmt(B.x)} + ${fmt(A.y)}×${fmt(B.y)} = <span class="hl">${fmt(dot)}</span>` +
      `    angle = <span class="hl2">${fmt(deg, 0)}°</span>   cos = ${fmt(cos)}`;

    if (notify) onChange?.({ ...state, dot, magA, magB, cos, deg });
  }

  /* --- dragging ----------------------------------------------------------- */

  function bindDrag(v) {
    let dragging = false;

    const move = (evt) => {
      if (!dragging) return;
      const pt = root.createSVGPoint();
      pt.x = evt.clientX;
      pt.y = evt.clientY;
      const local = pt.matrixTransform(root.getScreenCTM().inverse());
      state[v.key] = { x: round(clampU(ux(local.x))), y: round(clampU(uy(local.y))) };
      update();
    };

    v.grip.addEventListener('pointerdown', (e) => {
      dragging = true;
      v.grip.setPointerCapture(e.pointerId);
      v.grip.style.cursor = 'grabbing';
      e.preventDefault();
    });
    v.grip.addEventListener('pointermove', move);
    v.grip.addEventListener('pointerup', (e) => {
      dragging = false;
      v.grip.releasePointerCapture(e.pointerId);
      v.grip.style.cursor = 'grab';
    });
    v.grip.addEventListener('pointercancel', () => { dragging = false; });

    v.grip.addEventListener('keydown', (e) => {
      const d = { ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, STEP], ArrowDown: [0, -STEP] }[e.key];
      if (!d) return;
      e.preventDefault();
      const mult = e.shiftKey ? 4 : 1;
      state[v.key] = {
        x: round(clampU(state[v.key].x + d[0] * mult)),
        y: round(clampU(state[v.key].y + d[1] * mult)),
      };
      update();
    });
  }

  const round = (v) => Math.round(v / STEP) * STEP;

  bindDrag(vecA);
  bindDrag(vecB);

  drawGrid();
  update(false);

  const offTheme = onThemeChange(() => {
    // Colours are baked into attributes at draw time, so rebuild on theme flip.
    drawGrid();
    for (const [v, tok] of [[vecA, '--c1'], [vecB, '--c3']]) {
      const c = token(tok, '#333');
      v.shaft.setAttribute('stroke', c);
      v.head.setAttribute('fill', c);
      v.ring.setAttribute('stroke', c);
      v.text.setAttribute('fill', c);
    }
    update(false);
  });
  container.addEventListener('lfs:destroy', offTheme);

  return {
    node: root,
    get state() { return { ...state }; },
    set(which, vec) { state[which] = { ...vec }; update(); },
  };
}
