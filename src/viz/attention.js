/* ---------------------------------------------------------------------------
   Attention: the computation, and two ways of seeing it.

   Everything here is the real arithmetic on real (small) vectors — scores are
   dot products, weights come from a softmax, outputs are weighted sums. The
   only simplification is scale: 8 dimensions instead of 4,096, and a sentence
   instead of a document.

   The two views answer different questions:
     the heatmap  — the whole picture at once, every token against every token
     the arcs     — one token's view: where is *this* word looking?
   --------------------------------------------------------------------------- */

import { svg, el, token, fmt, onThemeChange } from '../core/dom.js';

/* --- the maths -------------------------------------------------------------- */

export const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);

export function matmul(A, B) {
  const n = A.length, m = B[0].length, k = B.length;
  const out = [];
  for (let i = 0; i < n; i++) {
    const row = new Array(m).fill(0);
    for (let p = 0; p < k; p++) {
      const a = A[i][p];
      if (a === 0) continue;
      for (let j = 0; j < m; j++) row[j] += a * B[p][j];
    }
    out.push(row);
  }
  return out;
}

export const transpose = (M) => M[0].map((_, j) => M.map((r) => r[j]));

export function softmaxRow(row) {
  const max = Math.max(...row.filter(Number.isFinite));
  const exps = row.map((v) => (Number.isFinite(v) ? Math.exp(v - max) : 0));
  const sum = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sum);
}

/**
 * Scaled dot-product attention.
 *
 *   scores  = Q Kᵀ / √d
 *   weights = softmax(scores)      (row-wise)
 *   output  = weights V
 *
 * @param {boolean} causal  mask out every position after the current one
 */
export function attention(Q, K, V, { causal = false, scale = true } = {}) {
  const d = K[0].length;
  const raw = matmul(Q, transpose(K));
  const factor = scale ? Math.sqrt(d) : 1;

  const scores = raw.map((row, i) =>
    row.map((v, j) => (causal && j > i ? -Infinity : v / factor)));

  const weights = scores.map(softmaxRow);
  const output = matmul(weights, V);

  return { raw, scores, weights, output };
}

/* --- a small worked example -------------------------------------------------- */

/*
 * Eight hand-written dimensions, so every number in the chapter means
 * something. Real models learn these; here they are legible on purpose.
 *
 *   0 animal   1 person   2 vehicle   3 action
 *   4 plural   5 past     6 object    7 place
 */
export const DIMS = ['animal', 'person', 'vehicle', 'verb', 'determiner', 'past', 'thing', 'place'];

/*
 * Magnitudes matter here. Vectors this size give dot products of roughly 6–10,
 * which after dividing by √8 land in a range where softmax produces visible
 * structure. Halve them and every row comes out almost uniform — which is,
 * incidentally, a good demonstration of why the scaling factor is worth caring
 * about.
 */
export const LEXICON = {
  the:     [0, 0, 0, 0, 2.2, 0, 0, 0],
  a:       [0, 0, 0, 0, 2.2, 0, 0, 0],
  cat:     [2.4, 0, 0, 0, 0, 0, 0.8, 0],
  cats:    [2.4, 0, 0, 0, 0, 0, 0.8, 0],
  dog:     [2.3, 0, 0, 0, 0, 0, 0.8, 0],
  mouse:   [2.3, 0, 0, 0, 0, 0, 0.8, 0],
  bird:    [2.2, 0, 0, 0, 0, 0, 0.8, 0],
  child:   [0, 2.4, 0, 0, 0, 0, 0.8, 0],
  car:     [0, 0, 2.4, 0, 0, 0, 1.0, 0],
  sat:     [0, 0, 0, 2.4, 0, 2.0, 0, 0],
  chased:  [0, 0, 0, 2.5, 0, 2.0, 0, 0],
  drove:   [0, 0, 0, 2.4, 0, 2.0, 0, 0],
  ate:     [0, 0, 0, 2.4, 0, 2.0, 0, 0],
  slept:   [0, 0, 0, 2.3, 0, 2.0, 0, 0],
  on:      [0, 0, 0, 0, 0, 0, 0, 1.8],
  in:      [0, 0, 0, 0, 0, 0, 0, 1.8],
  mat:     [0, 0, 0, 0, 0, 0, 2.2, 1.4],
  rug:     [0, 0, 0, 0, 0, 0, 2.2, 1.4],
  park:    [0, 0, 0, 0, 0, 0, 0.6, 2.4],
  it:      [1.1, 1.1, 0.6, 0, 0, 0, 1.0, 0],
  was:     [0, 0, 0, 1.0, 0, 2.2, 0, 0],
  tired:   [0, 0, 0, 0, 0, 0, 1.4, 0],
};

export function embed(tokens) {
  return tokens.map((t) => LEXICON[t] || new Array(DIMS.length).fill(0.05));
}

/** Identity, so Q = K = X and attention becomes plain semantic similarity. */
export const identity = (n) =>
  Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));

/**
 * A projection that keeps only certain dimensions and zeroes the rest.
 *
 * This is how the multi-head demo gives each head a different job without
 * pretending to have trained anything: head 0's W_Q and W_K look only at the
 * entity dimensions, head 1's look only at the verb dimensions, and so on. A
 * real model learns projections that do something similar but messier — no
 * dimension is that cleanly labelled — yet the mechanism is identical: the
 * projection decides what question the head is asking.
 */
export function dimensionHead(keep, n = DIMS.length) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j && keep.includes(i) ? 1 : 0)));
}

/** The four heads used in chapter 11, each attending on a different basis. */
export const DEMO_HEADS = [
  { name: 'entities', keep: [0, 1, 2], asks: 'which things are being talked about?' },
  { name: 'verbs', keep: [3, 5], asks: 'where is the action?' },
  { name: 'determiners', keep: [4], asks: 'where are the "the"s?' },
  { name: 'places & objects', keep: [6, 7], asks: 'what and where?' },
];

/**
 * A random projection matrix, seeded so a demo looks the same on every visit.
 * Stands in for the W_Q / W_K a real model would learn.
 */
export function randomProjection(inDim, outDim, seed = 1) {
  let a = seed >>> 0;
  const rnd = () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  const scale = Math.sqrt(2 / inDim);
  return Array.from({ length: inDim }, () =>
    Array.from({ length: outDim }, () => rnd() * 2 * scale));
}

/* --- the arc view ------------------------------------------------------------- */

/**
 * One row of the attention matrix, drawn as arcs from the focused token back to
 * the tokens it draws from. Thickness is weight.
 */
export function attentionFlow(container, opts = {}) {
  const {
    tokens = [],
    focus = tokens.length - 1,
    height = 190,
    onFocus = null,
  } = opts;

  // Mutable, so setWeights() actually affects what draw() reads.
  let weights = opts.weights || [];

  const pad = 26;
  const boxH = 30;
  const gap = 10;

  // Width each token needs, then positions.
  const widths = tokens.map((t) => Math.max(38, t.length * 9 + 18));
  const totalW = widths.reduce((s, w) => s + w + gap, 0) - gap + pad * 2;
  const xs = [];
  let cursor = pad;
  for (const w of widths) {
    xs.push(cursor + w / 2);
    cursor += w + gap;
  }

  const root = svg('svg', {
    viewBox: `0 0 ${totalW} ${height}`,
    width: totalW, height,
    style: 'max-width:100%;height:auto;',
    role: 'img',
  });
  const readout = el('div', { class: 'readout' });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), readout);

  let current = focus;

  function draw() {
    root.replaceChildren();
    const ink = token('--ink', '#111');
    const faint = token('--ink-faint', '#999');
    const line = token('--line', '#ddd');
    const surface = token('--surface', '#fff');
    const accent = token('--accent', '#0d7c74');
    const attn = token('--attn', '#b4530a');

    const baseY = height - 34;
    const row = weights[current] || [];

    // Arcs from the focused token back to each source.
    row.forEach((w, j) => {
      if (!(w > 0.005)) return;
      const x1 = xs[current];
      const x2 = xs[j];
      if (j === current) return;
      const lift = Math.min(baseY - 24, 30 + Math.abs(x1 - x2) * 0.32);
      root.append(svg('path', {
        d: `M ${x1} ${baseY - boxH / 2 - 2} Q ${(x1 + x2) / 2} ${baseY - boxH / 2 - lift} ${x2} ${baseY - boxH / 2 - 2}`,
        fill: 'none',
        stroke: accent,
        'stroke-width': Math.max(0.8, w * 14),
        opacity: 0.25 + w * 0.6,
        'stroke-linecap': 'round',
      }));
    });

    // Self-attention shown as a loop above the token itself.
    const selfW = row[current];
    if (selfW > 0.005) {
      const x = xs[current];
      root.append(svg('path', {
        d: `M ${x - 9} ${baseY - boxH / 2 - 2} A 9 12 0 1 1 ${x + 9} ${baseY - boxH / 2 - 2}`,
        fill: 'none', stroke: accent,
        'stroke-width': Math.max(0.8, selfW * 14),
        opacity: 0.25 + selfW * 0.6,
      }));
    }

    // The tokens.
    tokens.forEach((t, i) => {
      const w = widths[i];
      const isFocus = i === current;
      const weight = row[i] ?? 0;

      const g = svg('g', {
        style: 'cursor:pointer', role: 'button', tabindex: '0',
        'aria-label': `${t}${isFocus ? ' (selected)' : `, receives ${fmt(weight * 100, 0)} percent of attention`}`,
      });
      g.append(svg('rect', {
        x: xs[i] - w / 2, y: baseY - boxH / 2, width: w, height: boxH, rx: 7,
        fill: isFocus ? accent : surface,
        stroke: isFocus ? accent : line,
        'stroke-width': isFocus ? 2 : 1.2,
      }));
      g.append(svg('text', {
        x: xs[i], y: baseY + 5, 'text-anchor': 'middle', 'font-size': 13,
        fill: isFocus ? token('--accent-ink', '#fff') : ink,
        'font-family': 'ui-monospace, monospace',
      }, t));

      if (!isFocus && weight > 0.005) {
        root.append(svg('text', {
          x: xs[i], y: baseY + boxH / 2 + 15, 'text-anchor': 'middle',
          'font-size': 10, fill: attn, 'font-family': 'ui-monospace, monospace',
        }, fmt(weight * 100, 0) + '%'));
      }

      const pick = () => { current = i; draw(); onFocus?.(i); };
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
      });
      root.append(g);
    });

    root.append(svg('text', {
      x: pad, y: 16, 'font-size': 11, fill: faint,
    }, `"${tokens[current]}" is looking at:`));

    const ranked = row
      .map((w, j) => ({ w, t: tokens[j] }))
      .sort((a, b) => b.w - a.w)
      .filter((r) => r.w > 0.005)
      .slice(0, 5);
    readout.innerHTML = ranked.length
      ? ranked.map((r, i) =>
          `${i === 0 ? '<span class="hl">' : ''}${r.t} ${fmt(r.w * 100, 1)}%${i === 0 ? '</span>' : ''}`
        ).join('   ')
      : 'no attention weight anywhere';
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return {
    node: root,
    setFocus(i) { current = i; draw(); },
    setWeights(w) { weights = w; draw(); },
    get focus() { return current; },
  };
}
