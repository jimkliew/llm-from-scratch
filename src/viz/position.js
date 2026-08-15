/* ---------------------------------------------------------------------------
   Position encodings.

   Attention is permutation-invariant, so position has to be injected. Three
   schemes appear in the chapter and all three are computed here for real:

     sinusoidal  the original — a fixed pattern added to the input
     learned     a lookup table, one row per position
     RoPE        rotate q and k by an angle proportional to position, which
                 makes the resulting dot product depend only on the DISTANCE
                 between two tokens

   The rotation dial is the important one: it shows the RoPE property directly,
   by letting you slide two tokens along the sequence and watch their score
   stay fixed as long as the gap between them does.
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

/* --- sinusoidal ------------------------------------------------------------- */

/**
 * The original transformer's fixed encoding.
 *   PE(pos, 2i)   = sin(pos / 10000^(2i/d))
 *   PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
 * Each dimension is a wave; low dimensions oscillate fast, high ones slowly, so
 * the combination is a positional "binary clock" at many scales.
 */
export function sinusoidalEncoding(seqLen, d, base = 10000) {
  const out = [];
  for (let pos = 0; pos < seqLen; pos++) {
    const row = [];
    for (let i = 0; i < d; i++) {
      const pair = Math.floor(i / 2);
      const freq = 1 / Math.pow(base, (2 * pair) / d);
      row.push(i % 2 === 0 ? Math.sin(pos * freq) : Math.cos(pos * freq));
    }
    out.push(row);
  }
  return out;
}

/* --- rotary (RoPE) ----------------------------------------------------------- */

/**
 * Rotate a vector by an angle proportional to its position.
 *
 * Dimensions are taken in pairs and each pair is rotated in its own plane, at
 * its own frequency. Nothing is added to the vector — it is turned.
 */
export function ropeRotate(vec, pos, base = 10000) {
  const d = vec.length;
  const out = vec.slice();
  for (let i = 0; i < d - 1; i += 2) {
    const freq = 1 / Math.pow(base, i / d);
    const angle = pos * freq;
    const c = Math.cos(angle);
    const s = Math.sin(angle);
    out[i] = vec[i] * c - vec[i + 1] * s;
    out[i + 1] = vec[i] * s + vec[i + 1] * c;
  }
  return out;
}

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

/* --- the rotation dial -------------------------------------------------------- */

/**
 * Two vectors on a circle, each rotated by its position. Shows the RoPE
 * identity: the dot product after rotation depends only on (posA - posB).
 */
export function rotationDial(container, opts = {}) {
  const {
    q = [1.0, 0.35],
    k = [0.8, -0.5],
    maxPos = 16,
    size = 300,
  } = opts;

  const state = { posQ: 5, posB: 2, freq: 0.45 };

  const root = svg('svg', {
    viewBox: `0 0 ${size} ${size}`, width: size, height: size,
    style: 'max-width:100%;height:auto;', role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  const R = size * 0.36;
  const cx = size / 2;
  const cy = size / 2;

  const rot2 = (v, a) => [
    v[0] * Math.cos(a) - v[1] * Math.sin(a),
    v[0] * Math.sin(a) + v[1] * Math.cos(a),
  ];

  function draw() {
    root.replaceChildren();
    const line = token('--line', '#ddd');
    const faint = token('--ink-faint', '#999');
    const c1 = token('--c1', '#218c84');
    const c3 = token('--c3', '#6e5bd0');
    const attn = token('--attn', '#b4530a');

    root.append(svg('circle', {
      cx, cy, r: R, fill: 'none', stroke: line, 'stroke-width': 1.2,
    }));
    root.append(svg('line', { x1: cx - R - 8, y1: cy, x2: cx + R + 8, y2: cy, stroke: line }));
    root.append(svg('line', { x1: cx, y1: cy - R - 8, x2: cx, y2: cy + R + 8, stroke: line }));

    const aQ = state.posQ * state.freq;
    const aK = state.posB * state.freq;
    const rq = rot2(q, aQ);
    const rk = rot2(k, aK);

    const arrow = (v, color, label) => {
      const x = cx + v[0] * R * 0.85;
      const y = cy - v[1] * R * 0.85;
      root.append(svg('line', {
        x1: cx, y1: cy, x2: x, y2: y, stroke: color,
        'stroke-width': 3, 'stroke-linecap': 'round',
      }));
      root.append(svg('circle', { cx: x, cy: y, r: 4.5, fill: color }));
      root.append(svg('text', {
        x: x + (v[0] >= 0 ? 9 : -9), y: y + (v[1] >= 0 ? -7 : 15),
        'text-anchor': v[0] >= 0 ? 'start' : 'end',
        'font-size': 12, 'font-weight': 700, fill: color,
        'font-family': 'ui-monospace, monospace',
      }, label));
    };

    // Faint originals, to make the rotation legible.
    for (const [v, color] of [[q, c1], [k, c3]]) {
      root.append(svg('line', {
        x1: cx, y1: cy, x2: cx + v[0] * R * 0.85, y2: cy - v[1] * R * 0.85,
        stroke: color, 'stroke-width': 1.2, opacity: .3, 'stroke-dasharray': '3 3',
      }));
    }

    arrow(rq, c1, 'q');
    arrow(rk, c3, 'k');

    // The angle between them — the only thing the dot product depends on.
    const angQ = Math.atan2(rq[1], rq[0]);
    const angK = Math.atan2(rk[1], rk[0]);
    root.append(svg('path', {
      d: describeArc(cx, cy, R * 0.3, angK, angQ),
      fill: 'none', stroke: attn, 'stroke-width': 2.5, opacity: .8,
    }));

    const score = dot(rq, rk);
    const plain = dot(q, k);
    const gap = state.posQ - state.posB;

    readout.innerHTML =
      `q at position <span class="hl">${state.posQ}</span>, ` +
      `k at position <span class="hl">${state.posB}</span>  ` +
      `→ gap of <span class="hl2">${gap}</span>\n` +
      `q·k after rotation = <span class="hl">${fmt(score, 4)}</span>` +
      `    (unrotated it would be ${fmt(plain, 4)})`;

    root.setAttribute('aria-label',
      `Two vectors on a circle, q rotated by position ${state.posQ} and k by position ` +
      `${state.posB}. Their dot product after rotation is ${fmt(score, 4)}. Moving both ` +
      `positions together leaves this value unchanged; changing the gap between them ` +
      `changes it.`);
  }

  function describeArc(x, y, r, a0, a1) {
    const p = (a) => [x + r * Math.cos(a), y - r * Math.sin(a)];
    const [x0, y0] = p(a0);
    const [x1, y1] = p(a1);
    let delta = a1 - a0;
    while (delta <= -Math.PI) delta += 2 * Math.PI;
    while (delta > Math.PI) delta -= 2 * Math.PI;
    const large = Math.abs(delta) > Math.PI ? 1 : 0;
    const sweep = delta > 0 ? 0 : 1;
    return `M ${x0} ${y0} A ${r} ${r} 0 ${large} ${sweep} ${x1} ${y1}`;
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    draw,
    set(patch) { Object.assign(state, patch); draw(); },
    get state() { return { ...state }; },
    get score() { return dot(rot2(q, state.posQ * state.freq), rot2(k, state.posB * state.freq)); },
  };
}
