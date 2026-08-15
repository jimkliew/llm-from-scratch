/* ---------------------------------------------------------------------------
   Loss landscapes.

   Two views of the same idea:

     lossCurve1D   one parameter. The cleanest possible picture of "the slope
                   tells you which way to move, and the learning rate decides
                   how far". Turn the rate up and watch it explode.

     lossSurface2D two parameters, as a contour map with the descent path drawn
                   on it. This is where the interesting pathologies live —
                   zig-zagging down a narrow valley, and getting stuck.

   Real models have billions of parameters and the surface cannot be drawn. The
   arithmetic, however, is identical to what happens here.
   --------------------------------------------------------------------------- */

import { el, svg, token, fmt, onThemeChange } from '../core/dom.js';
import { colorScale } from './palette.js';

/* --- the surfaces ---------------------------------------------------------- */

export const SURFACES = {
  bowl: {
    label: 'Simple bowl',
    note: 'one minimum, gentle — gradient descent handles this easily',
    f: (x, y) => 0.5 * x * x + 0.5 * y * y,
    grad: (x, y) => [x, y],
    start: [-2.4, 2.0],
    min: [0, 0],
  },
  valley: {
    label: 'Narrow valley',
    note: 'steep across, shallow along — the classic slow case',
    f: (x, y) => 0.06 * x * x + 2.2 * y * y,
    grad: (x, y) => [0.12 * x, 4.4 * y],
    start: [-2.7, 1.4],
    min: [0, 0],
  },
  bumpy: {
    label: 'Bumpy',
    note: 'several minima — where you start decides where you land',
    f: (x, y) => 0.35 * (x * x + y * y) + 1.5 * Math.sin(1.8 * x) * Math.cos(1.8 * y),
    grad: (x, y) => [
      0.7 * x + 2.7 * Math.cos(1.8 * x) * Math.cos(1.8 * y),
      0.7 * y - 2.7 * Math.sin(1.8 * x) * Math.sin(1.8 * y),
    ],
    start: [-2.2, 2.2],
    min: null,
  },
  saddle: {
    label: 'Saddle',
    note: 'downhill one way, uphill the other — progress crawls near the centre',
    f: (x, y) => 0.4 * x * x - 0.4 * y * y + 0.05 * y * y * y * y,
    grad: (x, y) => [0.8 * x, -0.8 * y + 0.2 * y * y * y],
    start: [-2.0, 0.12],
    min: null,
  },
};

const EXTENT = 3;   // plot spans -EXTENT..EXTENT in both directions

/* --- 2-D contour view ------------------------------------------------------ */

export function lossSurface2D(container, opts = {}) {
  const {
    surface = 'bowl',
    lr = 0.15,
    size = 380,
    grid = 96,
    maxSteps = 60,
  } = opts;

  const state = { surface, lr, path: [], running: false };

  const canvas = el('canvas', {
    width: size, height: size,
    style: `width:100%;max-width:${size}px;height:auto;border-radius:10px;display:block;cursor:crosshair;`,
    role: 'img',
  });
  const readout = el('div', { class: 'readout' });
  const ctx = canvas.getContext('2d');

  container.replaceChildren();

  if (!ctx) {
    container.append(readout);
    readout.textContent = 'This figure needs a canvas, which this browser did not provide.';
    return { draw() {}, run() {}, reset() {}, set() {} };
  }

  container.append(canvas, readout);

  const field = document.createElement('canvas');
  field.width = grid;
  field.height = grid;

  const toPx = (v) => ((v + EXTENT) / (2 * EXTENT)) * size;
  const toVal = (p) => (p / size) * 2 * EXTENT - EXTENT;

  function resetPath() {
    const s = SURFACES[state.surface];
    state.path = [[...s.start]];
  }
  resetPath();

  /* --- drawing ------------------------------------------------------------- */

  function drawField() {
    const s = SURFACES[state.surface];
    let lo = Infinity, hi = -Infinity;
    const vals = new Float64Array(grid * grid);

    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const x = (gx / (grid - 1)) * 2 * EXTENT - EXTENT;
        const y = EXTENT - (gy / (grid - 1)) * 2 * EXTENT;
        const v = s.f(x, y);
        vals[gy * grid + gx] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }

    // Compress the range so the interesting low region isn't a single flat
    // colour next to a huge peak.
    const color = colorScale(0, 1);
    const img = ctx.createImageData(grid, grid);
    for (let i = 0; i < vals.length; i++) {
      const t = Math.sqrt((vals[i] - lo) / (hi - lo || 1));
      const rgb = color(1 - t).match(/\d+/g).map(Number);
      img.data[i * 4] = rgb[0];
      img.data[i * 4 + 1] = rgb[1];
      img.data[i * 4 + 2] = rgb[2];
      img.data[i * 4 + 3] = 255;
    }
    field.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(field, 0, 0, size, size);

    // Contour rings: where the value crosses evenly spaced levels.
    ctx.strokeStyle = token('--ink', '#111');
    ctx.globalAlpha = 0.14;
    ctx.lineWidth = 1;
    const levels = 9;
    for (let L = 1; L < levels; L++) {
      const target = lo + ((hi - lo) * (L * L)) / (levels * levels);
      for (let gy = 0; gy < grid - 1; gy++) {
        for (let gx = 0; gx < grid - 1; gx++) {
          const a = vals[gy * grid + gx];
          const b = vals[gy * grid + gx + 1];
          if ((a - target) * (b - target) < 0) {
            const px = ((gx + 0.5) / (grid - 1)) * size;
            const py = (gy / (grid - 1)) * size;
            ctx.fillStyle = token('--ink', '#111');
            ctx.fillRect(px, py, 1.1, size / grid + 0.6);
          }
        }
      }
    }
    ctx.globalAlpha = 1;
  }

  function drawPath() {
    const accent = token('--attn', '#b4530a');
    const ink = token('--ink', '#111');

    ctx.lineWidth = 2;
    ctx.strokeStyle = accent;
    ctx.beginPath();
    state.path.forEach(([x, y], i) => {
      const px = toPx(x);
      const py = size - toPx(y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    state.path.forEach(([x, y], i) => {
      const px = toPx(x);
      const py = size - toPx(y);
      const last = i === state.path.length - 1;
      ctx.beginPath();
      ctx.arc(px, py, last ? 6 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = last ? accent : accent;
      ctx.globalAlpha = last ? 1 : 0.55;
      ctx.fill();
      if (last) {
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2;
        ctx.strokeStyle = token('--surface', '#fff');
        ctx.stroke();
      }
    });
    ctx.globalAlpha = 1;

    // Mark the true minimum when the surface has a single obvious one.
    const s = SURFACES[state.surface];
    if (s.min) {
      const mx = toPx(s.min[0]);
      const my = size - toPx(s.min[1]);
      ctx.strokeStyle = ink;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(mx - 6, my); ctx.lineTo(mx + 6, my);
      ctx.moveTo(mx, my - 6); ctx.lineTo(mx, my + 6);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  function draw() {
    ctx.clearRect(0, 0, size, size);
    drawField();
    drawPath();

    const s = SURFACES[state.surface];
    const [x, y] = state.path[state.path.length - 1];
    const loss = s.f(x, y);
    const [gx, gy] = s.grad(x, y);
    const gnorm = Math.hypot(gx, gy);

    const diverged = !Number.isFinite(loss) || Math.abs(x) > 50 || Math.abs(y) > 50;
    readout.innerHTML = diverged
      ? `<span class="hl2">diverged</span> — the steps overshot and the loss is exploding. Lower the learning rate.`
      : `step ${state.path.length - 1}   position (${fmt(x)}, ${fmt(y)})   ` +
        `loss <span class="hl">${fmt(loss, 4)}</span>   ` +
        `slope steepness <span class="hl2">${fmt(gnorm, 3)}</span>`;

    canvas.setAttribute('aria-label',
      `Contour map of a loss surface. After ${state.path.length - 1} steps the ` +
      `current loss is ${fmt(loss, 4)} and the gradient magnitude is ${fmt(gnorm, 3)}. ` +
      `Darker regions are lower loss.`);
  }

  /* --- the descent --------------------------------------------------------- */

  function stepOnce() {
    const s = SURFACES[state.surface];
    const [x, y] = state.path[state.path.length - 1];
    const [gx, gy] = s.grad(x, y);
    // The entire algorithm: move against the gradient, scaled by the rate.
    state.path.push([x - state.lr * gx, y - state.lr * gy]);
    if (state.path.length > maxSteps) state.path.shift();
  }

  let timer = null;
  function run() {
    if (timer) { clearInterval(timer); timer = null; draw(); return; }
    if (state.path.length > maxSteps - 2) resetPath();
    timer = setInterval(() => {
      stepOnce();
      draw();
      const [x, y] = state.path[state.path.length - 1];
      if (state.path.length >= maxSteps || !Number.isFinite(x) || Math.abs(x) > 50 || Math.abs(y) > 50) {
        clearInterval(timer);
        timer = null;
      }
    }, 55);
  }

  // Clicking sets a new starting point — the fastest way to feel what "where
  // you start decides where you land" means on the bumpy surface.
  canvas.addEventListener('click', (e) => {
    const r = canvas.getBoundingClientRect();
    const x = toVal(((e.clientX - r.left) / r.width) * size);
    const y = -toVal(((e.clientY - r.top) / r.height) * size);
    if (timer) { clearInterval(timer); timer = null; }
    state.path = [[x, y]];
    draw();
  });

  draw();
  const offTheme = onThemeChange(draw);
  container.addEventListener('lfs:destroy', () => {
    offTheme();
    if (timer) clearInterval(timer);
  });

  return {
    draw,
    run,
    step: () => { stepOnce(); draw(); },
    reset() { if (timer) { clearInterval(timer); timer = null; } resetPath(); draw(); },
    set(patch) {
      Object.assign(state, patch);
      if (patch.surface) resetPath();
      draw();
    },
    get state() { return { ...state }; },
  };
}

/* --- 1-D view -------------------------------------------------------------- */

export function lossCurve1D(container, opts = {}) {
  const {
    f = (w) => (w - 1.5) * (w - 1.5) + 0.4,
    df = (w) => 2 * (w - 1.5),
    lr = 0.25,
    start = -2.6,
    lo = -3.2,
    hi = 4.2,
    width = 560,
    height = 240,
  } = opts;

  const state = { w: start, lr, history: [start] };
  const readout = el('div', { class: 'readout' });
  const root = svg('svg', {
    viewBox: `0 0 ${width} ${height}`, width, height,
    style: 'max-width:100%;height:auto;', role: 'img',
  });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  const samples = [];
  for (let i = 0; i <= 240; i++) {
    const w = lo + ((hi - lo) * i) / 240;
    samples.push([w, f(w)]);
  }
  const fMax = Math.max(...samples.map((s) => s[1]));
  const fMin = Math.min(...samples.map((s) => s[1]));

  const PAD = { l: 44, r: 16, t: 16, b: 30 };
  const X = (w) => PAD.l + ((w - lo) / (hi - lo)) * (width - PAD.l - PAD.r);
  const Y = (v) => height - PAD.b - ((v - fMin) / (fMax - fMin || 1)) * (height - PAD.t - PAD.b);

  function draw() {
    root.replaceChildren();
    const line = token('--line', '#ddd');
    const faint = token('--ink-faint', '#999');
    const accent = token('--accent', '#0d7c74');
    const attn = token('--attn', '#b4530a');
    const ink = token('--ink', '#111');

    root.append(svg('line', {
      x1: PAD.l, y1: height - PAD.b, x2: width - PAD.r, y2: height - PAD.b,
      stroke: line,
    }));
    root.append(svg('text', {
      x: (width) / 2, y: height - 6, 'text-anchor': 'middle',
      'font-size': 10, fill: faint,
    }, 'the value of one weight'));
    root.append(svg('text', {
      x: 12, y: (height - PAD.b + PAD.t) / 2, 'font-size': 10, fill: faint,
      'text-anchor': 'middle',
      transform: `rotate(-90 12 ${(height - PAD.b + PAD.t) / 2})`,
    }, 'loss'));

    root.append(svg('path', {
      d: samples.map(([w, v], i) => `${i ? 'L' : 'M'}${X(w).toFixed(1)},${Y(v).toFixed(1)}`).join(' '),
      fill: 'none', stroke: accent, 'stroke-width': 2.5, 'stroke-linejoin': 'round',
    }));

    // Every position visited so far, fading into the past.
    state.history.forEach((w, i) => {
      if (!Number.isFinite(w)) return;
      const alpha = 0.15 + 0.85 * (i / Math.max(1, state.history.length - 1));
      root.append(svg('circle', {
        cx: X(w), cy: Y(f(w)), r: 3, fill: attn, opacity: alpha * 0.6,
      }));
    });

    const w = state.w;
    if (Number.isFinite(w) && Math.abs(w) < 1e4) {
      const slope = df(w);
      // The tangent line: the gradient, drawn as the thing it actually is.
      const dx = (hi - lo) * 0.12;
      root.append(svg('line', {
        x1: X(w - dx), y1: Y(f(w) - slope * dx),
        x2: X(w + dx), y2: Y(f(w) + slope * dx),
        stroke: ink, 'stroke-width': 1.5, 'stroke-dasharray': '5 4', opacity: .65,
      }));
      root.append(svg('circle', {
        cx: X(w), cy: Y(f(w)), r: 7, fill: attn,
        stroke: token('--surface', '#fff'), 'stroke-width': 2,
      }));

      readout.innerHTML =
        `weight = <span class="hl">${fmt(w, 3)}</span>   ` +
        `loss = <span class="hl">${fmt(f(w), 4)}</span>   ` +
        `slope = <span class="hl2">${fmt(slope, 3)}</span>   ` +
        `next step: ${fmt(w, 3)} − ${fmt(state.lr, 3)}×${fmt(slope, 3)} = ${fmt(w - state.lr * slope, 3)}`;
    } else {
      readout.innerHTML = `<span class="hl2">diverged</span> — the steps grew instead of shrinking. Lower the learning rate.`;
    }

    root.setAttribute('aria-label',
      `A loss curve with a marker at weight ${fmt(w, 3)}, where the loss is ` +
      `${fmt(f(w), 4)} and the slope is ${fmt(df(w), 3)}. A dashed tangent line shows ` +
      `the slope at that point.`);
  }

  function step() {
    state.w = state.w - state.lr * df(state.w);
    state.history.push(state.w);
    if (state.history.length > 40) state.history.shift();
    draw();
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw, step,
    reset() { state.w = start; state.history = [start]; draw(); },
    set(patch) { Object.assign(state, patch); draw(); },
    get w() { return state.w; },
  };
}
