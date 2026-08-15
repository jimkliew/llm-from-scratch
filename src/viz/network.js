/* ---------------------------------------------------------------------------
   A small multi-layer network, plus the picture of what it has learned.

   Two pieces:

     MLP           a tiny feed-forward network in plain JavaScript, so the
                   decision boundary can redraw at 60fps while someone drags a
                   slider. (The Python cells do the same maths in NumPy — this
                   copy exists purely so the interaction stays instant.)

     boundaryPlot  the classifier's opinion about every point in the plane,
                   drawn as a background wash with the training data on top.

   Watching that wash bend as neurons are added is the moment "depth" stops
   being a word and becomes a thing you have seen.
   --------------------------------------------------------------------------- */

import { el, token, onThemeChange, fmt } from '../core/dom.js';
import { hexToRgb } from './palette.js';

/* --- the network ---------------------------------------------------------- */

const relu = (x) => (x > 0 ? x : 0);
const dRelu = (x) => (x > 0 ? 1 : 0);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** Deterministic RNG so "randomise" is reproducible and demos don't drift. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class MLP {
  /** sizes: [inputs, ...hidden, 1] — e.g. [2, 4, 1] */
  constructor(sizes, seed = 7) {
    this.sizes = sizes;
    this.seed = seed;
    this.randomise(seed);
  }

  randomise(seed = this.seed) {
    this.seed = seed;
    const rnd = mulberry32(seed);
    this.W = [];
    this.b = [];
    for (let l = 0; l < this.sizes.length - 1; l++) {
      const fanIn = this.sizes[l];
      const fanOut = this.sizes[l + 1];
      // He initialisation, uniform variant: draw from U(-a, a) with
      // a = sqrt(6/fanIn). U(-a,a) has variance a²/3, so this gives variance
      // 2/fanIn — He's prescription. (Using sqrt(2/fanIn) as the bound, which
      // is the easy mistake, yields 2/(3·fanIn): a third of the intended
      // variance, and exactly the shrinkage the scheme exists to prevent.)
      const bound = Math.sqrt(6 / fanIn);
      const w = [];
      for (let o = 0; o < fanOut; o++) {
        const row = [];
        for (let i = 0; i < fanIn; i++) row.push((rnd() * 2 - 1) * bound);
        w.push(row);
      }
      this.W.push(w);
      this.b.push(new Array(fanOut).fill(0));
    }
  }

  /** Returns the output plus every intermediate value, which training needs. */
  forwardFull(x) {
    const acts = [x];
    const zs = [];
    let a = x;
    for (let l = 0; l < this.W.length; l++) {
      const last = l === this.W.length - 1;
      const z = this.W[l].map((row, o) =>
        row.reduce((s, w, i) => s + w * a[i], 0) + this.b[l][o]);
      zs.push(z);
      a = last ? z.map(sigmoid) : z.map(relu);
      acts.push(a);
    }
    return { out: a[0], acts, zs };
  }

  forward(x) {
    return this.forwardFull(x).out;
  }

  /** One step of plain SGD on binary cross-entropy over the whole dataset. */
  step(data, lr = 0.5) {
    const gW = this.W.map((m) => m.map((r) => r.map(() => 0)));
    const gb = this.b.map((v) => v.map(() => 0));
    let loss = 0;

    for (const { x, y } of data) {
      const { out, acts, zs } = this.forwardFull(x);
      const p = Math.min(1 - 1e-9, Math.max(1e-9, out));
      loss += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));

      // Cross-entropy paired with a sigmoid gives this very clean starting
      // gradient — the derivation is in chapter 6.
      let delta = [out - y];

      for (let l = this.W.length - 1; l >= 0; l--) {
        const aPrev = acts[l];
        for (let o = 0; o < this.W[l].length; o++) {
          gb[l][o] += delta[o];
          for (let i = 0; i < aPrev.length; i++) gW[l][o][i] += delta[o] * aPrev[i];
        }
        if (l > 0) {
          const prev = new Array(aPrev.length).fill(0);
          for (let i = 0; i < aPrev.length; i++) {
            let s = 0;
            for (let o = 0; o < this.W[l].length; o++) s += this.W[l][o][i] * delta[o];
            prev[i] = s * dRelu(zs[l - 1][i]);
          }
          delta = prev;
        }
      }
    }

    const n = data.length;
    for (let l = 0; l < this.W.length; l++) {
      for (let o = 0; o < this.W[l].length; o++) {
        this.b[l][o] -= (lr * gb[l][o]) / n;
        for (let i = 0; i < this.W[l][o].length; i++) {
          this.W[l][o][i] -= (lr * gW[l][o][i]) / n;
        }
      }
    }
    return loss / n;
  }

  get paramCount() {
    return this.W.reduce((s, m) => s + m.length * m[0].length + m.length, 0);
  }
}

/* --- datasets -------------------------------------------------------------- */

export const DATASETS = {
  xor: {
    label: 'XOR',
    note: 'the classic: no straight line can separate these',
    make: () => {
      const pts = [];
      const rnd = mulberry32(3);
      for (let i = 0; i < 120; i++) {
        const x = rnd() * 2 - 1;
        const y = rnd() * 2 - 1;
        pts.push({ x: [x, y], y: (x > 0) === (y > 0) ? 0 : 1 });
      }
      return pts;
    },
  },
  circle: {
    label: 'Rings',
    note: 'one class surrounds the other',
    make: () => {
      const pts = [];
      const rnd = mulberry32(11);
      for (let i = 0; i < 120; i++) {
        const ang = rnd() * Math.PI * 2;
        const inner = rnd() < 0.5;
        const r = inner ? rnd() * 0.42 : 0.62 + rnd() * 0.34;
        pts.push({ x: [Math.cos(ang) * r, Math.sin(ang) * r], y: inner ? 1 : 0 });
      }
      return pts;
    },
  },
  linear: {
    label: 'Two blobs',
    note: 'a single straight line is enough here',
    make: () => {
      const pts = [];
      const rnd = mulberry32(5);
      for (let i = 0; i < 120; i++) {
        const cls = rnd() < 0.5 ? 0 : 1;
        const cx = cls ? 0.45 : -0.45;
        const cy = cls ? 0.35 : -0.35;
        pts.push({ x: [cx + (rnd() - 0.5) * 0.7, cy + (rnd() - 0.5) * 0.7], y: cls });
      }
      return pts;
    },
  },
  spiral: {
    label: 'Spiral',
    note: 'genuinely hard — needs real capacity',
    make: () => {
      const pts = [];
      const rnd = mulberry32(17);
      for (let c = 0; c < 2; c++) {
        for (let i = 0; i < 60; i++) {
          const r = (i / 60) * 0.95;
          const t = ((i / 60) * 3.2 + c * Math.PI) + (rnd() - 0.5) * 0.25;
          pts.push({ x: [r * Math.cos(t), r * Math.sin(t)], y: c });
        }
      }
      return pts;
    },
  },
};

/* --- the picture ----------------------------------------------------------- */

export function boundaryPlot(container, { mlp, data, size = 340, grid = 84 }) {
  const canvas = el('canvas', {
    width: size, height: size,
    style: `width:100%;max-width:${size}px;height:auto;border-radius:10px;display:block;`,
    role: 'img',
  });
  const ctx = canvas.getContext('2d');
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();

  // Some browsers (and privacy extensions) refuse a 2D context. Rather than
  // throwing and taking the whole chapter down, fall back to the numbers —
  // which is what the picture was communicating anyway.
  if (!ctx) {
    const accuracy = () => {
      const hits = data.filter((p) => (mlp.forward(p.x) > 0.5 ? 1 : 0) === p.y).length;
      return (hits / data.length) * 100;
    };
    const textOnly = () => {
      readout.innerHTML =
        `canvas unavailable — showing numbers instead\n` +
        `hidden layer: <span class="hl">${mlp.sizes.slice(1, -1).join(' → ') || 'none'}</span>` +
        `   parameters: ${mlp.paramCount}` +
        `   accuracy: <span class="hl2">${fmt(accuracy(), 1)}%</span>`;
    };
    container.append(readout);
    textOnly();
    return { canvas: null, draw: textOnly };
  }

  // Reused between frames rather than reallocated on every redraw.
  const scratch = document.createElement('canvas');
  scratch.width = grid;
  scratch.height = grid;

  container.append(canvas, readout);

  function draw() {
    const bgA = hexToRgb(token('--c6', '#2f72b8'));   // class 0
    const bgB = hexToRgb(token('--c2', '#c4801f'));   // class 1
    const paper = hexToRgb(token('--surface', '#ffffff'));

    // Background wash: the model's output at every point on a coarse grid,
    // drawn small and scaled up so the gradient stays smooth and cheap.
    const img = ctx.createImageData(grid, grid);
    for (let gy = 0; gy < grid; gy++) {
      for (let gx = 0; gx < grid; gx++) {
        const x = (gx / (grid - 1)) * 2 - 1;
        const y = 1 - (gy / (grid - 1)) * 2;
        const p = mlp.forward([x, y]);

        // Blend toward whichever class is favoured; confident regions saturate.
        const target = p > 0.5 ? bgB : bgA;
        const strength = Math.abs(p - 0.5) * 2;
        const t = 0.12 + strength * 0.45;
        const idx = (gy * grid + gx) * 4;
        for (let c = 0; c < 3; c++) {
          img.data[idx + c] = Math.round(paper[c] + (target[c] - paper[c]) * t);
        }
        img.data[idx + 3] = 255;
      }
    }

    // Paint the small image, then scale it up to fill the canvas — smooth
    // gradient, a fraction of the work of evaluating every screen pixel.
    scratch.getContext('2d').putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.clearRect(0, 0, size, size);
    ctx.drawImage(scratch, 0, 0, size, size);

    // The decision line itself: where the model is exactly undecided.
    ctx.strokeStyle = token('--ink-dim', '#555');
    ctx.lineWidth = 1.25;
    ctx.globalAlpha = 0.55;
    for (let gy = 0; gy < grid - 1; gy++) {
      for (let gx = 0; gx < grid - 1; gx++) {
        const x = (gx / (grid - 1)) * 2 - 1;
        const y = 1 - (gy / (grid - 1)) * 2;
        const here = mlp.forward([x, y]) > 0.5;
        const right = mlp.forward([((gx + 1) / (grid - 1)) * 2 - 1, y]) > 0.5;
        if (here !== right) {
          const px = ((gx + 1) / (grid - 1)) * size;
          ctx.beginPath();
          ctx.moveTo(px, (gy / (grid - 1)) * size);
          ctx.lineTo(px, ((gy + 1) / (grid - 1)) * size);
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;

    // The data.
    let correct = 0;
    for (const pt of data) {
      const px = ((pt.x[0] + 1) / 2) * size;
      const py = ((1 - pt.x[1]) / 2) * size;
      const p = mlp.forward(pt.x);
      if ((p > 0.5 ? 1 : 0) === pt.y) correct++;

      ctx.beginPath();
      ctx.arc(px, py, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = pt.y ? token('--c2', '#c4801f') : token('--c6', '#2f72b8');
      ctx.fill();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = token('--surface', '#fff');
      ctx.stroke();
    }

    const acc = (correct / data.length) * 100;
    readout.innerHTML =
      `hidden layer: <span class="hl">${mlp.sizes.slice(1, -1).join(' → ') || 'none'}</span>` +
      `   parameters: ${mlp.paramCount}   accuracy: <span class="${acc > 90 ? 'hl' : 'hl2'}">${fmt(acc, 1)}%</span>`;

    canvas.setAttribute('aria-label',
      `Decision boundary plot. The network has ${mlp.paramCount} parameters and ` +
      `currently classifies ${fmt(acc, 1)} percent of the training points correctly. ` +
      `Regions are shaded by which class the model predicts.`);

    return acc;
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return { canvas, draw };
}
