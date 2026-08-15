/* ---------------------------------------------------------------------------
   The whole system in one diagram.

   Two nested loops, which is genuinely the shape of the thing:

     inner — the model: text becomes tokens becomes vectors, runs through the
             stack, and produces a distribution over the next token. Sample
             one, append it, go again.

     outer — the harness: the model's turn may end in a tool call rather than
             an answer. The harness runs the tool, appends the result, and
             calls the model again.

   Every box is a link into the chapter that explains it.
   --------------------------------------------------------------------------- */

import { svg, el, token, onThemeChange } from '../core/dom.js';

const W = 900;
const H = 470;

export function systemMap(container, { onNavigate } = {}) {
  const root = svg('svg', {
    viewBox: `0 0 ${W} ${H}`,
    width: W, height: H,
    style: 'max-width:100%;height:auto;',
    role: 'img',
    'aria-label':
      'Diagram of a language model inside an agent harness. Text is split into ' +
      'tokens, tokens become vectors, vectors pass through a stack of transformer ' +
      'blocks, and the model produces a probability for every possible next token. ' +
      'One is sampled and appended, and the loop repeats. Around that inner loop, ' +
      'the harness supplies a system prompt, messages and tool definitions, runs ' +
      'any tool the model calls, and feeds the result back in.',
  });

  container.replaceChildren();
  container.append(el('div', { class: 'scroll-x' }, root));

  function draw() {
    root.replaceChildren();

    const ink = token('--ink', '#111');
    const dim = token('--ink-dim', '#555');
    const faint = token('--ink-faint', '#888');
    const line = token('--line-strong', '#bbb');
    const surface = token('--surface', '#fff');
    const surface2 = token('--surface-2', '#eee');
    const accent = token('--accent', '#0d7c74');
    const attn = token('--attn', '#b4530a');

    // Arrowhead marker, defined once.
    const defs = svg('defs');
    for (const [id, color] of [['am-a', accent], ['am-b', attn], ['am-d', faint]]) {
      defs.append(svg('marker', {
        id, viewBox: '0 0 10 10', refX: 9, refY: 5,
        markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse',
      }, svg('path', { d: 'M 0 0 L 10 5 L 0 10 z', fill: color })));
    }
    root.append(defs);

    /* --- harness frame --------------------------------------------------- */

    root.append(svg('rect', {
      x: 14, y: 14, width: W - 28, height: H - 28, rx: 18,
      fill: 'none', stroke: attn, 'stroke-width': 1.5, 'stroke-dasharray': '7 5', opacity: .8,
    }));
    root.append(svg('text', {
      x: 32, y: 38, fill: attn, 'font-size': 12, 'font-weight': 700,
      'letter-spacing': '.08em',
    }, 'THE HARNESS'));
    root.append(svg('text', {
      x: 32, y: 54, fill: faint, 'font-size': 11,
    }, 'your code: prompt, tools, the loop, and what to do with the answer'));

    /* --- model frame ------------------------------------------------------ */

    root.append(svg('rect', {
      x: 40, y: 128, width: W - 80, height: 196, rx: 14,
      fill: surface2, stroke: line, 'stroke-width': 1,
    }));
    root.append(svg('text', {
      x: 58, y: 150, fill: accent, 'font-size': 12, 'font-weight': 700,
      'letter-spacing': '.08em',
    }, 'THE MODEL'));

    /* --- pipeline boxes --------------------------------------------------- */

    const boxes = [
      { slug: 'tokenization',   x: 62,  label: 'Tokens',      sub: '"cat" → 9246' },
      { slug: 'embeddings',     x: 210, label: 'Vectors',     sub: 'meaning as geometry' },
      { slug: 'attention',      x: 358, label: 'Attention',   sub: 'who looks at whom' },
      { slug: 'block',          x: 506, label: 'Feed-forward', sub: '× N layers' },
      { slug: 'language-model', x: 654, label: 'Probabilities', sub: 'one per token' },
    ];

    for (const b of boxes) {
      const g = svg('g', {
        class: 'map-node',
        role: 'link', tabindex: '0',
        'aria-label': `${b.label} — open chapter`,
        style: 'cursor:pointer',
      });
      g.append(svg('rect', {
        x: b.x, y: 176, width: 130, height: 74, rx: 10,
        fill: surface, stroke: line, 'stroke-width': 1.2,
      }));
      g.append(svg('text', {
        x: b.x + 65, y: 206, 'text-anchor': 'middle',
        'font-size': 14, 'font-weight': 600, fill: ink,
      }, b.label));
      g.append(svg('text', {
        x: b.x + 65, y: 226, 'text-anchor': 'middle',
        'font-size': 10.5, fill: faint,
      }, b.sub));

      const activate = () => onNavigate?.(b.slug);
      g.addEventListener('click', activate);
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); activate(); }
      });
      root.append(g);
    }

    // Arrows between the boxes.
    for (let i = 0; i < boxes.length - 1; i++) {
      root.append(svg('line', {
        x1: boxes[i].x + 132, y1: 213, x2: boxes[i + 1].x - 4, y2: 213,
        stroke: accent, 'stroke-width': 1.6, 'marker-end': 'url(#am-a)',
      }));
    }

    /* --- inner loop: sample and append ------------------------------------ */

    const sample = svg('g', {
      class: 'map-node', role: 'link', tabindex: '0',
      'aria-label': 'Sampling — open chapter', style: 'cursor:pointer',
    });
    sample.append(svg('rect', {
      x: 802, y: 176, width: 60, height: 74, rx: 10,
      fill: surface, stroke: accent, 'stroke-width': 1.4,
    }));
    sample.append(svg('text', {
      x: 832, y: 208, 'text-anchor': 'middle', 'font-size': 12,
      'font-weight': 600, fill: ink,
    }, 'pick'));
    sample.append(svg('text', {
      x: 832, y: 224, 'text-anchor': 'middle', 'font-size': 10, fill: faint,
    }, 'one'));
    sample.addEventListener('click', () => onNavigate?.('sampling'));
    sample.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onNavigate?.('sampling'); }
    });
    root.append(sample);

    root.append(svg('line', {
      x1: 786, y1: 213, x2: 798, y2: 213,
      stroke: accent, 'stroke-width': 1.6, 'marker-end': 'url(#am-a)',
    }));

    // The feedback arrow — the single most important line in the diagram.
    root.append(svg('path', {
      d: `M 832 254 L 832 296 Q 832 306 822 306 L 137 306 Q 127 306 127 296 L 127 258`,
      fill: 'none', stroke: accent, 'stroke-width': 1.6,
      'stroke-dasharray': '5 4', 'marker-end': 'url(#am-a)',
    }));
    root.append(svg('text', {
      x: 480, y: 300, 'text-anchor': 'middle', 'font-size': 11, fill: accent,
      'font-weight': 600,
    }, 'append the new token and run the whole thing again'));

    /* --- harness pieces --------------------------------------------------- */

    const chips = [
      { slug: 'protocol',  x: 40,  label: 'system prompt + messages', color: attn },
      { slug: 'agent-loop', x: 300, label: 'tool definitions',        color: attn },
      { slug: 'inference', x: 500, label: 'context window',           color: attn },
    ];
    for (const c of chips) {
      const g = svg('g', {
        class: 'map-node', role: 'link', tabindex: '0',
        'aria-label': `${c.label} — open chapter`, style: 'cursor:pointer',
      });
      const w = c.label.length * 6.6 + 26;
      g.append(svg('rect', {
        x: c.x, y: 76, width: w, height: 30, rx: 15,
        fill: surface, stroke: c.color, 'stroke-width': 1.2,
      }));
      g.append(svg('text', {
        x: c.x + w / 2, y: 96, 'text-anchor': 'middle',
        'font-size': 11.5, fill: dim,
      }, c.label));
      g.addEventListener('click', () => onNavigate?.(c.slug));
      g.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onNavigate?.(c.slug); }
      });
      root.append(g);
    }

    root.append(svg('line', {
      x1: 120, y1: 108, x2: 120, y2: 172,
      stroke: attn, 'stroke-width': 1.5, 'marker-end': 'url(#am-b)',
    }));

    /* --- tool loop -------------------------------------------------------- */

    const tool = svg('g', {
      class: 'map-node', role: 'link', tabindex: '0',
      'aria-label': 'The agent loop — open chapter', style: 'cursor:pointer',
    });
    tool.append(svg('rect', {
      x: 330, y: 372, width: 240, height: 58, rx: 12,
      fill: surface, stroke: attn, 'stroke-width': 1.4,
    }));
    tool.append(svg('text', {
      x: 450, y: 396, 'text-anchor': 'middle', 'font-size': 13,
      'font-weight': 600, fill: ink,
    }, 'run the tool it asked for'));
    tool.append(svg('text', {
      x: 450, y: 414, 'text-anchor': 'middle', 'font-size': 10.5, fill: faint,
    }, 'read a file, search, edit, run a command'));
    tool.addEventListener('click', () => onNavigate?.('agent-loop'));
    tool.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onNavigate?.('agent-loop'); }
    });
    root.append(tool);

    root.append(svg('path', {
      d: 'M 700 326 L 700 352 Q 700 372 680 372 L 574 372',
      fill: 'none', stroke: attn, 'stroke-width': 1.5, 'marker-end': 'url(#am-b)',
    }));
    root.append(svg('text', {
      x: 706, y: 346, 'font-size': 11, fill: attn,
    }, 'model asks for a tool'));

    root.append(svg('path', {
      d: 'M 326 372 L 220 372 Q 200 372 200 352 L 200 326',
      fill: 'none', stroke: attn, 'stroke-width': 1.5, 'marker-end': 'url(#am-b)',
    }));
    root.append(svg('text', {
      x: 92, y: 350, 'font-size': 11, fill: attn,
    }, 'result goes back in'));
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);

  return { node: root, redraw: draw };
}
