/* ---------------------------------------------------------------------------
   The transformer block, drawn as the residual stream it actually is.

   The usual box-and-arrow diagram hides the most important structural fact:
   there is one vector per token running straight up the page, and each
   sub-layer *reads* from it, computes something, and *adds the result back*.
   Nothing ever replaces the stream. That is what the highway down the middle
   is meant to make obvious.

   Clicking a component explains what it does and why it is there.
   --------------------------------------------------------------------------- */

import { svg, el, token, onThemeChange } from '../core/dom.js';

export const COMPONENTS = {
  norm1: {
    label: 'RMSNorm',
    tex: '\\hat{x} = \\frac{x}{\\sqrt{\\frac{1}{d}\\sum_i x_i^2 + \\epsilon}} \\odot g',
    what: 'Rescales the vector to a consistent magnitude before it is used.',
    why:
      'The residual stream grows as every layer adds to it. Without renormalising, later ' +
      'layers receive inputs of wildly varying scale and training becomes unstable. RMSNorm ' +
      'divides by the root-mean-square and applies one learned gain per dimension — it does ' +
      'not subtract the mean, which LayerNorm does and which turns out not to matter.',
  },
  attn: {
    label: 'Multi-head attention',
    tex: '\\text{Concat}(\\text{head}_1 \\ldots \\text{head}_h) W_O',
    what: 'The only place where information moves BETWEEN tokens.',
    why:
      'Every other operation in the block treats each token independently. If two tokens ' +
      'need to share anything — a pronoun finding its referent, a verb finding its subject ' +
      '— it happens here, and nowhere else.',
  },
  add1: {
    label: 'Add (residual)',
    tex: 'x \\leftarrow x + \\text{Attention}(\\hat{x})',
    what: 'Adds the sub-layer\'s output back onto the stream.',
    why:
      'Two jobs. It gives gradient a path with local derivative exactly 1, so the signal ' +
      'reaches early layers undiminished (chapter 6). And it makes each sub-layer a ' +
      'correction to the running representation rather than a replacement — a layer that ' +
      'has nothing to contribute can output roughly zero and do no harm.',
  },
  norm2: {
    label: 'RMSNorm',
    tex: '\\hat{x} = \\frac{x}{\\text{RMS}(x)} \\odot g',
    what: 'The same normalisation again, before the feed-forward layer.',
    why: 'Each sub-layer gets its input normalised. This is the "pre-norm" arrangement.',
  },
  ffn: {
    label: 'Feed-forward',
    tex: '\\text{FFN}(x) = W_2\\,\\phi(W_1 x)',
    what: 'A two-layer MLP applied to each token separately — chapter 4, verbatim.',
    why:
      'Attention decides what information a token should have; the feed-forward layer is ' +
      'where it is processed. The hidden layer is typically 4× wider than the model, and ' +
      'these two matrices hold roughly two-thirds of all the parameters in the model. ' +
      'There is good evidence they act as a key-value memory of learned facts.',
  },
  add2: {
    label: 'Add (residual)',
    tex: 'x \\leftarrow x + \\text{FFN}(\\hat{x})',
    what: 'Adds the feed-forward output back onto the stream.',
    why: 'Same reasoning as the first residual: preserve gradient, and stay additive.',
  },
};

export function blockDiagram(container, { onSelect = null } = {}) {
  const W = 420;
  const H = 470;

  const root = svg('svg', {
    viewBox: `0 0 ${W} ${H}`, width: W, height: H,
    style: 'max-width:100%;height:auto;', role: 'img',
    'aria-label':
      'A transformer block drawn as a vertical residual stream. The input vector enters at ' +
      'the bottom and travels straight up. It branches into a normalisation followed by ' +
      'multi-head attention, whose output is added back onto the stream. It then branches ' +
      'again into a second normalisation followed by a feed-forward network, whose output ' +
      'is also added back. The result leaves at the top and is fed into the next identical ' +
      'block.',
  });

  const detail = el('div', { class: 'readout', style: 'white-space:normal' });
  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root), detail);

  let selected = 'attn';

  function draw() {
    root.replaceChildren();
    const ink = token('--ink', '#111');
    const dim = token('--ink-dim', '#555');
    const faint = token('--ink-faint', '#999');
    const line = token('--line-strong', '#bbb');
    const surface = token('--surface', '#fff');
    const accent = token('--accent', '#0d7c74');
    const attnC = token('--attn', '#b4530a');

    const defs = svg('defs');
    defs.append(svg('marker', {
      id: 'blk-arrow', viewBox: '0 0 10 10', refX: 9, refY: 5,
      markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse',
    }, svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: accent })));
    root.append(defs);

    const streamX = 88;

    // The residual stream: one thick line straight up the page.
    root.append(svg('line', {
      x1: streamX, y1: H - 18, x2: streamX, y2: 22,
      stroke: accent, 'stroke-width': 7, opacity: .22, 'stroke-linecap': 'round',
    }));
    root.append(svg('text', {
      x: streamX - 12, y: H / 2, 'text-anchor': 'middle', 'font-size': 10,
      fill: accent, 'font-weight': 600,
      transform: `rotate(-90 ${streamX - 12} ${H / 2})`,
    }, 'the residual stream'));

    root.append(svg('text', {
      x: streamX, y: H - 4, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
    }, 'x in'));
    root.append(svg('text', {
      x: streamX, y: 14, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
    }, 'x out → next block'));

    const box = (id, y, h = 40) => {
      const c = COMPONENTS[id];
      const isSel = id === selected;
      const g = svg('g', {
        style: 'cursor:pointer', role: 'button', tabindex: '0',
        'aria-label': `${c.label}: ${c.what}`,
      });
      g.append(svg('rect', {
        x: 168, y, width: 216, height: h, rx: 8,
        fill: isSel ? accent : surface,
        stroke: isSel ? accent : line,
        'stroke-width': isSel ? 2 : 1.3,
      }));
      g.append(svg('text', {
        x: 276, y: y + h / 2 + 4.5, 'text-anchor': 'middle', 'font-size': 12.5,
        fill: isSel ? token('--accent-ink', '#fff') : ink, 'font-weight': 550,
      }, c.label));

      const pick = () => { selected = id; draw(); onSelect?.(id); };
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
      });
      root.append(g);
      return { y, h };
    };

    // A branch: leave the stream, go through a box, come back to a + node.
    const branch = (normId, opId, yTop) => {
      const nb = box(normId, yTop, 32);
      const ob = box(opId, yTop + 46, 44);
      const plusY = yTop + 46 + 44 + 34;

      // out of the stream
      root.append(svg('path', {
        d: `M ${streamX} ${plusY + 26} L ${streamX} ${yTop + 16} L 164 ${yTop + 16}`,
        fill: 'none', stroke: accent, 'stroke-width': 1.6, 'marker-end': 'url(#blk-arrow)',
      }));
      // norm -> op
      root.append(svg('line', {
        x1: 276, y1: yTop + 32, x2: 276, y2: yTop + 42,
        stroke: accent, 'stroke-width': 1.6, 'marker-end': 'url(#blk-arrow)',
      }));
      // op -> plus
      root.append(svg('path', {
        d: `M 276 ${yTop + 90} L 276 ${plusY} L ${streamX + 12} ${plusY}`,
        fill: 'none', stroke: accent, 'stroke-width': 1.6, 'marker-end': 'url(#blk-arrow)',
      }));

      // the + node
      const addId = normId === 'norm1' ? 'add1' : 'add2';
      const isSel = addId === selected;
      const g = svg('g', {
        style: 'cursor:pointer', role: 'button', tabindex: '0',
        'aria-label': `${COMPONENTS[addId].label}: ${COMPONENTS[addId].what}`,
      });
      g.append(svg('circle', {
        cx: streamX, cy: plusY, r: 13,
        fill: isSel ? attnC : surface,
        stroke: isSel ? attnC : line, 'stroke-width': isSel ? 2 : 1.4,
      }));
      g.append(svg('text', {
        x: streamX, y: plusY + 5, 'text-anchor': 'middle', 'font-size': 15,
        fill: isSel ? '#fff' : ink,
      }, '+'));
      const pick = () => { selected = addId; draw(); onSelect?.(addId); };
      g.addEventListener('click', pick);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); }
      });
      root.append(g);

      return plusY;
    };

    branch('norm1', 'attn', 262);
    branch('norm2', 'ffn', 58);

    root.append(svg('text', {
      x: 276, y: 250, 'text-anchor': 'middle', 'font-size': 10, fill: faint,
    }, 'mixes information across tokens'));
    root.append(svg('text', {
      x: 276, y: 46, 'text-anchor': 'middle', 'font-size': 10, fill: faint,
    }, 'processes each token on its own'));

    const c = COMPONENTS[selected];
    detail.innerHTML =
      `<strong style="color:var(--ink)">${c.label}</strong> — ${c.what}` +
      `<div style="margin-top:.45rem" data-tex-block="${c.tex.replace(/"/g, '&quot;')}"></div>` +
      `<div style="margin-top:.45rem">${c.why}</div>`;

    // Typeset the formula that was just injected.
    import('../core/katex.js').then(({ typeset }) => typeset(detail));
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return { root, select(id) { selected = id; draw(); } };
}
