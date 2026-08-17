/* ---------------------------------------------------------------------------
   The contribution card.

   Every chapter that introduces a genuine innovation gets one of these, and it
   answers the same four questions in the same order:

       what was impossible before        ->  the wall
       what the idea actually was        ->  the move
       what it made possible             ->  the unlock
       who, when, and where to read it   ->  the credit

   Sameness is the point. Once a learner has read two of these they know where
   to look, and the shape of progress in the field starts to feel legible rather
   than like a list of names. Each panel carries a small original glyph, drawn
   here in SVG, so the idea has a picture and not only a paragraph.
   --------------------------------------------------------------------------- */

import { el, svg, token, onThemeChange } from '../core/dom.js';
import { figure } from '../core/chapter.js';

/* --- the glyphs ---------------------------------------------------------------- */

/*
 * Small schematic drawings, chosen by name from a chapter's spec. They are
 * deliberately crude — a glyph should read in half a second at thumbnail size,
 * and anything more detailed competes with the real figures in the chapter.
 */
const GLYPHS = {
  /** Four points, one straight cut, one point on the wrong side. */
  'one-line-fails': (g, c) => {
    const pts = [[18, 46, c.cold], [46, 18, c.warm], [18, 18, c.warm], [46, 46, c.cold]];
    g.append(svg('line', { x1: 8, y1: 54, x2: 56, y2: 6, stroke: c.ink, 'stroke-width': 1.6 }));
    for (const [x, y, f] of pts) g.append(svg('circle', { cx: x, cy: y, r: 4.4, fill: f }));
    g.append(svg('circle', { cx: 18, cy: 18, r: 8, fill: 'none', stroke: c.neg, 'stroke-width': 1.6 }));
  },

  /** Two lines, and the answer living in the band between them. */
  'two-lines': (g, c) => {
    g.append(svg('path', { d: 'M 4 44 L 60 8', stroke: c.accent, 'stroke-width': 1.6, fill: 'none' }));
    g.append(svg('path', { d: 'M 4 58 L 60 22', stroke: c.accent, 'stroke-width': 1.6, fill: 'none' }));
    g.append(svg('path', { d: 'M 4 44 L 60 8 L 60 22 L 4 58 Z', fill: c.accent, opacity: 0.16 }));
    for (const [x, y, f] of [[18, 46, c.warm], [44, 20, c.warm], [16, 16, c.cold], [48, 50, c.cold]]) {
      g.append(svg('circle', { cx: x, cy: y, r: 4.2, fill: f }));
    }
  },

  /** A stack of layers, signal flowing forward. */
  'layers': (g, c) => {
    [10, 24, 38, 52].forEach((y, i) => {
      const n = [3, 4, 4, 2][i];
      for (let j = 0; j < n; j++) {
        g.append(svg('circle', {
          cx: 12 + j * 13, cy: y, r: 3.2,
          fill: i === 0 ? c.cold : i === 3 ? c.warm : c.accent, opacity: 0.9,
        }));
      }
    });
    g.append(svg('path', {
      d: 'M 58 12 L 58 50', stroke: c.ink, 'stroke-width': 1.2,
      'marker-end': '', opacity: 0.5,
    }));
  },

  /** Gradient flowing backwards through a chain. */
  'backward-flow': (g, c) => {
    for (let i = 0; i < 4; i++) {
      g.append(svg('circle', { cx: 10 + i * 14, cy: 32, r: 4.4, fill: c.accent, opacity: 0.85 }));
      if (i < 3) {
        g.append(svg('line', {
          x1: 14.5 + i * 14, y1: 32, x2: 19.5 + i * 14, y2: 32,
          stroke: c.ink, 'stroke-width': 1.2, opacity: 0.4,
        }));
      }
    }
    g.append(svg('path', {
      d: 'M 56 46 C 40 54, 22 54, 8 46',
      fill: 'none', stroke: c.attn, 'stroke-width': 2, 'stroke-linecap': 'round',
    }));
    g.append(svg('path', { d: 'M 8 46 l 6 -1.5 l -1 5 z', fill: c.attn }));
  },

  /** A steep cliff: the loss that would not go down. */
  'stuck-loss': (g, c) => {
    g.append(svg('polyline', {
      points: '6,14 18,26 30,32 42,33 56,33',
      fill: 'none', stroke: c.neg, 'stroke-width': 2, 'stroke-dasharray': '4 3',
    }));
    g.append(svg('line', { x1: 6, y1: 50, x2: 58, y2: 50, stroke: c.ink, 'stroke-width': 1, opacity: .4 }));
  },

  /** A loss that keeps going down. */
  'falling-loss': (g, c) => {
    g.append(svg('polyline', {
      points: '6,12 16,24 26,32 36,39 46,44 58,47',
      fill: 'none', stroke: c.pos, 'stroke-width': 2.2,
    }));
    g.append(svg('line', { x1: 6, y1: 52, x2: 58, y2: 52, stroke: c.ink, 'stroke-width': 1, opacity: .4 }));
  },

  /** Words as points in space, related ones clustered. */
  'word-space': (g, c) => {
    const cluster = [[16, 20], [22, 15], [13, 27]];
    const other = [[46, 44], [52, 38], [42, 51]];
    for (const [x, y] of cluster) g.append(svg('circle', { cx: x, cy: y, r: 3.6, fill: c.accent }));
    for (const [x, y] of other) g.append(svg('circle', { cx: x, cy: y, r: 3.6, fill: c.warm }));
    g.append(svg('line', {
      x1: 22, y1: 15, x2: 52, y2: 38, stroke: c.ink,
      'stroke-width': 1.1, 'stroke-dasharray': '3 3', opacity: .55,
    }));
  },

  /** A sequence squeezed through one narrow slot — the bottleneck. */
  'bottleneck': (g, c) => {
    for (let i = 0; i < 4; i++) {
      g.append(svg('rect', { x: 5, y: 8 + i * 11, width: 13, height: 8, rx: 2, fill: c.cold, opacity: .85 }));
    }
    g.append(svg('path', { d: 'M 20 12 L 34 30 L 20 48', fill: 'none', stroke: c.ink, 'stroke-width': 1.1, opacity: .45 }));
    g.append(svg('circle', { cx: 38, cy: 30, r: 6, fill: c.neg }));
    g.append(svg('path', { d: 'M 46 30 L 58 30', stroke: c.ink, 'stroke-width': 1.2, opacity: .45 }));
  },

  /** Every token reaching every token: attention. */
  'all-to-all': (g, c) => {
    const xs = [12, 26, 40, 54];
    for (const x of xs) {
      g.append(svg('circle', { cx: x, cy: 50, r: 3.8, fill: c.cold }));
      g.append(svg('circle', { cx: x, cy: 14, r: 3.8, fill: c.warm }));
    }
    for (const a of xs) {
      for (const b of xs) {
        g.append(svg('line', {
          x1: a, y1: 46, x2: b, y2: 18,
          stroke: c.accent, 'stroke-width': a === b ? 1.5 : 0.7,
          opacity: a === b ? 0.9 : 0.28,
        }));
      }
    }
  },

  /** Several parallel lookups. */
  'heads': (g, c) => {
    const cols = [c.accent, c.c3, c.warm];
    cols.forEach((col, i) => {
      g.append(svg('rect', {
        x: 6 + i * 18, y: 12, width: 14, height: 38, rx: 3,
        fill: col, opacity: 0.22, stroke: col, 'stroke-width': 1.2,
      }));
      for (let j = 0; j < 3; j++) {
        g.append(svg('circle', { cx: 13 + i * 18, cy: 20 + j * 12, r: 2.6, fill: col }));
      }
    });
  },

  /** A rotation. */
  'rotation': (g, c) => {
    g.append(svg('circle', { cx: 32, cy: 32, r: 20, fill: 'none', stroke: c.ink, 'stroke-width': 1, opacity: .35, 'stroke-dasharray': '3 3' }));
    g.append(svg('line', { x1: 32, y1: 32, x2: 52, y2: 32, stroke: c.cold, 'stroke-width': 2 }));
    g.append(svg('line', { x1: 32, y1: 32, x2: 46, y2: 18, stroke: c.warm, 'stroke-width': 2 }));
    g.append(svg('path', { d: 'M 45 32 A 13 13 0 0 0 41.5 23', fill: 'none', stroke: c.attn, 'stroke-width': 1.5 }));
  },

  /** A shortcut around a block: the residual. */
  'residual': (g, c) => {
    g.append(svg('rect', { x: 20, y: 20, width: 24, height: 24, rx: 4, fill: c.accent, opacity: .2, stroke: c.accent, 'stroke-width': 1.3 }));
    g.append(svg('line', { x1: 6, y1: 32, x2: 20, y2: 32, stroke: c.ink, 'stroke-width': 1.4, opacity: .6 }));
    g.append(svg('line', { x1: 44, y1: 32, x2: 58, y2: 32, stroke: c.ink, 'stroke-width': 1.4, opacity: .6 }));
    g.append(svg('path', {
      d: 'M 10 32 C 10 8, 54 8, 54 32',
      fill: 'none', stroke: c.attn, 'stroke-width': 2, 'stroke-linecap': 'round',
    }));
  },

  /** A curve on log axes: the scaling law. */
  'scaling-curve': (g, c) => {
    g.append(svg('line', { x1: 8, y1: 52, x2: 58, y2: 52, stroke: c.ink, 'stroke-width': 1, opacity: .4 }));
    g.append(svg('line', { x1: 8, y1: 52, x2: 8, y2: 8, stroke: c.ink, 'stroke-width': 1, opacity: .4 }));
    g.append(svg('polyline', {
      points: '10,14 20,24 30,31 40,37 50,41 58,44',
      fill: 'none', stroke: c.accent, 'stroke-width': 2.2,
    }));
    for (const [x, y] of [[20, 24], [30, 31], [40, 37], [50, 41]]) {
      g.append(svg('circle', { cx: x, cy: y, r: 2.4, fill: c.warm }));
    }
  },

  /** A preference: this one, not that one. */
  'preference': (g, c) => {
    g.append(svg('rect', { x: 6, y: 14, width: 22, height: 16, rx: 3, fill: c.pos, opacity: .28, stroke: c.pos, 'stroke-width': 1.3 }));
    g.append(svg('path', { d: 'M 11 22 l 4 4 l 8 -9', fill: 'none', stroke: c.pos, 'stroke-width': 2, 'stroke-linecap': 'round' }));
    g.append(svg('rect', { x: 6, y: 36, width: 22, height: 16, rx: 3, fill: c.neg, opacity: .2, stroke: c.neg, 'stroke-width': 1.3 }));
    g.append(svg('path', { d: 'M 12 41 l 10 10 M 22 41 l -10 10', fill: 'none', stroke: c.neg, 'stroke-width': 1.8, 'stroke-linecap': 'round' }));
    g.append(svg('path', { d: 'M 34 33 L 56 33', stroke: c.ink, 'stroke-width': 1.3, opacity: .5 }));
    g.append(svg('circle', { cx: 56, cy: 33, r: 4, fill: c.accent }));
  },

  /** A cache: work done once, reused. */
  'cache': (g, c) => {
    for (let i = 0; i < 4; i++) {
      g.append(svg('rect', {
        x: 8 + i * 12, y: 22, width: 9, height: 20, rx: 2,
        fill: i < 3 ? c.accent : c.warm, opacity: i < 3 ? .35 : .95,
        stroke: i < 3 ? c.accent : c.warm, 'stroke-width': 1.1,
      }));
    }
    g.append(svg('text', {
      x: 32, y: 15, 'text-anchor': 'middle', 'font-size': 9, fill: c.ink, opacity: .6,
    }, 'reuse'));
  },

  /** A loop with a tool hanging off it. */
  'agent-loop': (g, c) => {
    g.append(svg('path', {
      d: 'M 32 12 A 18 18 0 1 1 31 12',
      fill: 'none', stroke: c.accent, 'stroke-width': 2.2, 'stroke-linecap': 'round',
    }));
    g.append(svg('path', { d: 'M 31 12 l 6 -4 l 0 8 z', fill: c.accent }));
    g.append(svg('rect', { x: 44, y: 42, width: 14, height: 12, rx: 2.5, fill: c.warm, opacity: .9 }));
    g.append(svg('line', { x1: 42, y1: 40, x2: 47, y2: 44, stroke: c.ink, 'stroke-width': 1.2, opacity: .5 }));
  },

  /** Subword pieces assembling a word. */
  'subword': (g, c) => {
    const parts = [['low', c.accent, 6, 18], ['est', c.warm, 32, 18]];
    for (const [txt, col, x, w] of parts) {
      g.append(svg('rect', { x, y: 24, width: txt.length * 7 + 6, height: 16, rx: 3, fill: col, opacity: .3, stroke: col, 'stroke-width': 1.2 }));
      g.append(svg('text', {
        x: x + (txt.length * 7 + 6) / 2, y: 35, 'text-anchor': 'middle',
        'font-size': 9, fill: c.ink, 'font-family': 'ui-monospace, monospace',
      }, txt));
    }
  },

  /** A distribution being reshaped. */
  'reshape-dist': (g, c) => {
    const tall = [8, 30, 14, 5, 3];
    const flat = [14, 18, 15, 11, 9];
    tall.forEach((h, i) => {
      g.append(svg('rect', { x: 7 + i * 6, y: 46 - h, width: 4.5, height: h, fill: c.accent, opacity: .85 }));
    });
    flat.forEach((h, i) => {
      g.append(svg('rect', { x: 38 + i * 6, y: 46 - h, width: 4.5, height: h, fill: c.warm, opacity: .85 }));
    });
    g.append(svg('line', { x1: 6, y1: 47, x2: 58, y2: 47, stroke: c.ink, 'stroke-width': 1, opacity: .4 }));
  },
};

function glyph(name, size = 64) {
  const root = svg('svg', {
    viewBox: '0 0 64 64', width: size, height: size,
    class: 'bt-glyph', 'aria-hidden': 'true', focusable: 'false',
  });
  const g = svg('g');
  root.append(g);

  const paint = () => {
    g.replaceChildren();
    const c = {
      ink: token('--ink', '#111'),
      accent: token('--accent', '#0d7c74'),
      attn: token('--attn', '#b4530a'),
      warm: token('--c2', '#c4801f'),
      cold: token('--c6', '#2f72b8'),
      c3: token('--c3', '#6e5bd0'),
      pos: token('--pos', '#1c7a3e'),
      neg: token('--neg', '#b3261e'),
    };
    (GLYPHS[name] || GLYPHS.layers)(g, c);
  };
  paint();
  root.__repaint = paint;
  return root;
}

/* --- the card ------------------------------------------------------------------ */

/**
 * Render a contribution card.
 *
 * spec = {
 *   year, who, what,          the headline: who did it, and the one-line idea
 *   wall:   { text, glyph },  what was impossible before
 *   move:   { text, glyph },  the idea itself
 *   unlock: { text, glyph },  what it made possible
 *   unlocked: [string],       concrete things that followed
 *   paper:  { title, url },
 *   legacy: string            where it still shows up today
 * }
 */
export function breakthroughCard(container, spec) {
  container.replaceChildren();
  const glyphs = [];

  const stage = (kind, label, data) => {
    const gl = glyph(data.glyph);
    glyphs.push(gl);
    return el('div', { class: `bt-stage bt-${kind}` },
      el('div', { class: 'bt-stage-head' },
        gl,
        el('span', { class: 'bt-stage-label' }, label)),
      el('p', { class: 'bt-stage-text' }, data.text));
  };

  const arrow = () => el('div', { class: 'bt-arrow', 'aria-hidden': 'true' }, '→');

  const head = el('div', { class: 'bt-head' },
    el('span', { class: 'bt-year' }, String(spec.year)),
    el('div', {},
      el('div', { class: 'bt-what' }, spec.what),
      el('div', { class: 'bt-who' }, spec.who)));

  const body = el('div', { class: 'bt-stages' },
    stage('wall', 'the wall', spec.wall),
    arrow(),
    stage('move', 'the idea', spec.move),
    arrow(),
    stage('unlock', 'what it unlocked', spec.unlock));

  const foot = el('div', { class: 'bt-foot' });
  if (spec.unlocked?.length) {
    foot.append(el('div', { class: 'bt-unlocked' },
      el('span', { class: 'bt-foot-label' }, 'made possible'),
      el('ul', {}, ...spec.unlocked.map((u) => el('li', {}, u)))));
  }
  if (spec.legacy) {
    foot.append(el('div', { class: 'bt-legacy' },
      el('span', { class: 'bt-foot-label' }, 'still here'),
      el('span', {}, spec.legacy)));
  }
  if (spec.paper) {
    foot.append(el('a', {
      class: 'bt-paper', href: spec.paper.url, target: '_blank', rel: 'noopener noreferrer',
    }, `read the original: ${spec.paper.title} ↗`));
  }

  container.append(el('div', { class: 'bt-card' }, head, body, foot));

  const off = onThemeChange(() => glyphs.forEach((g) => g.__repaint?.()));
  container.addEventListener('lfs:destroy', off);
  return { spec };
}

/**
 * A compact figure wrapper, so chapters get consistent alt text for free.
 * Returns the alt text alongside, since the caller owns the <figure>.
 */
export function breakthroughAlt(spec) {
  return (
    `A contribution card for ${spec.who}, ${spec.year}: ${spec.what}. ` +
    `Before it, ${lower(spec.wall.text)} The idea: ${lower(spec.move.text)} ` +
    `It unlocked: ${lower(spec.unlock.text)}` +
    (spec.unlocked?.length ? ` Specifically: ${spec.unlocked.join('; ')}.` : '') +
    (spec.legacy ? ` It survives today in ${lower(spec.legacy)}` : '')
  );
}

const lower = (s) => (s ? s.charAt(0).toLowerCase() + s.slice(1) : '');

/**
 * A ready-to-mount <figure> containing the card, with the alt text derived from
 * the spec so no chapter can accidentally ship one without a text alternative.
 */
export function breakthroughFigure(spec, opts = {}) {
  const fig = figure({
    title: opts.title || `The contribution: ${spec.headline || spec.what}`,
    hint: opts.hint || `${spec.who.split('—')[0].trim()}, ${spec.year}`,
    caption: opts.caption || spec.caption || null,
    alt: breakthroughAlt(spec),
  });
  breakthroughCard(fig.querySelector('.fig-body'), spec);
  return fig;
}
