/* ---------------------------------------------------------------------------
   An illustrated timeline of the perceptron era.

   The portraits are ORIGINAL STYLISED DRAWINGS, generated from a small spec
   per person — not photographs. That is deliberate: photographs of these
   people exist but their licensing varies, and hotlinking them would break the
   site's promise of working offline from its own files. Each entry links out
   to a real photograph for anyone who wants one.

   They are drawn as flat illustration rather than attempted likeness, so
   nobody mistakes them for documentary images of a real person's face.
   --------------------------------------------------------------------------- */

import { svg, el, token, onThemeChange } from '../core/dom.js';

/* --- who ------------------------------------------------------------------- */

export const FIGURES = [
  {
    year: '1958',
    name: 'Frank Rosenblatt',
    life: '1928–1971',
    role: 'Built the Perceptron',
    blurb:
      'A Cornell psychologist. Built the first machine that learned from examples ' +
      'rather than being programmed — 400 photocells and motor-driven dials in a ' +
      'cabinet the size of a wardrobe. Died in a boating accident on his 43rd ' +
      'birthday, before the field recovered.',
    look: { hair: 'short', hairColor: '#3B3128', glasses: false, beard: false, collar: 'suit', skin: '#E8C4A0' },
    link: 'https://en.wikipedia.org/wiki/Frank_Rosenblatt',
    tone: 'hope',
  },
  {
    year: '1969',
    name: 'Marvin Minsky',
    life: '1927–2016',
    role: 'Co-wrote Perceptrons',
    blurb:
      'Co-founder of the MIT AI Lab. With Papert, proved exactly what a ' +
      'single-layer perceptron could and could not compute — including that it ' +
      'cannot do XOR, and cannot tell whether a shape is connected.',
    look: { hair: 'bald', hairColor: '#4A4038', glasses: true, beard: false, collar: 'shirt', skin: '#EBD0B4' },
    link: 'https://en.wikipedia.org/wiki/Marvin_Minsky',
    tone: 'winter',
  },
  {
    year: '1969',
    name: 'Seymour Papert',
    life: '1928–2016',
    role: 'Co-wrote Perceptrons',
    blurb:
      'Mathematician and educator who also created Logo, the first programming ' +
      'language designed for children. The book he co-wrote is remembered for ' +
      'stopping a field; he spent his career trying to start curiosity in others.',
    look: { hair: 'thin', hairColor: '#8A8078', glasses: true, beard: false, collar: 'shirt', skin: '#D9B48F' },
    link: 'https://en.wikipedia.org/wiki/Seymour_Papert',
    tone: 'winter',
  },
  {
    year: '1974',
    name: 'Paul Werbos',
    life: 'b. 1947',
    role: 'Backpropagation, in a thesis nobody read',
    blurb:
      'Described applying reverse-mode differentiation to multi-layer networks in ' +
      'his Harvard PhD thesis — the missing learning algorithm, twelve years ' +
      'early. Almost nobody noticed at the time.',
    look: { hair: 'short', hairColor: '#5A4A3A', glasses: true, beard: false, collar: 'shirt', skin: '#EAC9A6' },
    link: 'https://en.wikipedia.org/wiki/Paul_Werbos',
    tone: 'winter',
  },
  {
    year: '1986',
    name: 'David Rumelhart',
    life: '1942–2011',
    role: 'Made backprop matter',
    blurb:
      'A cognitive psychologist who cared about how minds represent things. The ' +
      '1986 paper he led put backpropagation in front of a field that was finally ' +
      'ready to hear it.',
    look: { hair: 'wavy', hairColor: '#6B5B4A', glasses: false, beard: false, collar: 'suit', skin: '#E6C6A4' },
    link: 'https://en.wikipedia.org/wiki/David_Rumelhart',
    tone: 'thaw',
  },
  {
    year: '1986',
    name: 'Geoffrey Hinton',
    life: 'b. 1947',
    role: 'Co-author, and kept going',
    blurb:
      'Co-authored the 1986 paper and then spent decades on neural networks while ' +
      'they were unfashionable. That persistence is a large part of why the field ' +
      'exists in its current form.',
    look: { hair: 'wavy', hairColor: '#7A7068', glasses: true, beard: false, collar: 'shirt', skin: '#EFD5BC' },
    link: 'https://en.wikipedia.org/wiki/Geoffrey_Hinton',
    tone: 'thaw',
  },
  {
    year: '1986',
    name: 'Ronald Williams',
    life: 'b. 1945',
    role: 'Co-author',
    blurb:
      'The third author of the 1986 paper, and a foundational figure in ' +
      'reinforcement learning — the ideas behind how models are tuned to be ' +
      'assistants, which chapter 19 covers.',
    look: { hair: 'short', hairColor: '#4A4038', glasses: false, beard: true, collar: 'shirt', skin: '#C99A6E' },
    link: 'https://en.wikipedia.org/wiki/Ronald_J._Williams',
    tone: 'thaw',
  },
];

/* --- drawing a stylised figure --------------------------------------------- */

/**
 * A flat-illustration head and shoulders, built from a spec.
 *
 * Deliberately schematic — same geometry for everyone, varying only in hair,
 * glasses, facial hair and collar. It reads as "a person from this era",
 * which is what a timeline needs, without pretending to be a likeness.
 */
export function portrait(look, size = 96) {
  const g = svg('g');
  const line = token('--line-strong', '#bbb');
  const ink = token('--ink', '#111');
  const surface = token('--surface', '#fff');
  const cx = size / 2;

  // shoulders
  g.append(svg('path', {
    d: `M ${cx - size * 0.34} ${size}
        Q ${cx - size * 0.32} ${size * 0.68} ${cx} ${size * 0.66}
        Q ${cx + size * 0.32} ${size * 0.68} ${cx + size * 0.34} ${size}  Z`,
    fill: look.collar === 'suit' ? token('--surface-3', '#ddd') : token('--surface-2', '#eee'),
    stroke: line, 'stroke-width': 1.2,
  }));
  if (look.collar === 'suit') {
    g.append(svg('path', {
      d: `M ${cx - size * 0.1} ${size * 0.7} L ${cx} ${size * 0.86} L ${cx + size * 0.1} ${size * 0.7}`,
      fill: 'none', stroke: line, 'stroke-width': 1.2,
    }));
  } else {
    g.append(svg('path', {
      d: `M ${cx - size * 0.11} ${size * 0.69} L ${cx} ${size * 0.8} L ${cx + size * 0.11} ${size * 0.69}`,
      fill: 'none', stroke: line, 'stroke-width': 1.2,
    }));
  }

  // neck + head
  g.append(svg('rect', {
    x: cx - size * 0.08, y: size * 0.55, width: size * 0.16, height: size * 0.16,
    fill: look.skin, stroke: line, 'stroke-width': 1,
  }));
  g.append(svg('ellipse', {
    cx, cy: size * 0.42, rx: size * 0.21, ry: size * 0.25,
    fill: look.skin, stroke: line, 'stroke-width': 1.2,
  }));

  // hair
  const hairFill = look.hairColor;
  if (look.hair === 'short') {
    g.append(svg('path', {
      d: `M ${cx - size * 0.215} ${size * 0.38}
          Q ${cx - size * 0.2} ${size * 0.15} ${cx} ${size * 0.16}
          Q ${cx + size * 0.2} ${size * 0.15} ${cx + size * 0.215} ${size * 0.38}
          Q ${cx + size * 0.16} ${size * 0.26} ${cx} ${size * 0.25}
          Q ${cx - size * 0.16} ${size * 0.26} ${cx - size * 0.215} ${size * 0.38} Z`,
      fill: hairFill,
    }));
  } else if (look.hair === 'wavy') {
    g.append(svg('path', {
      d: `M ${cx - size * 0.23} ${size * 0.42}
          Q ${cx - size * 0.26} ${size * 0.13} ${cx} ${size * 0.15}
          Q ${cx + size * 0.26} ${size * 0.13} ${cx + size * 0.23} ${size * 0.42}
          Q ${cx + size * 0.2} ${size * 0.3} ${cx + size * 0.1} ${size * 0.27}
          Q ${cx} ${size * 0.23} ${cx - size * 0.1} ${size * 0.27}
          Q ${cx - size * 0.2} ${size * 0.3} ${cx - size * 0.23} ${size * 0.42} Z`,
      fill: hairFill,
    }));
  } else if (look.hair === 'thin') {
    g.append(svg('path', {
      d: `M ${cx - size * 0.215} ${size * 0.4}
          Q ${cx - size * 0.19} ${size * 0.24} ${cx - size * 0.06} ${size * 0.22}
          Q ${cx - size * 0.12} ${size * 0.3} ${cx - size * 0.2} ${size * 0.42} Z`,
      fill: hairFill,
    }));
    g.append(svg('path', {
      d: `M ${cx + size * 0.215} ${size * 0.4}
          Q ${cx + size * 0.19} ${size * 0.24} ${cx + size * 0.06} ${size * 0.22}
          Q ${cx + size * 0.12} ${size * 0.3} ${cx + size * 0.2} ${size * 0.42} Z`,
      fill: hairFill,
    }));
  } else if (look.hair === 'bald') {
    g.append(svg('path', {
      d: `M ${cx - size * 0.215} ${size * 0.44}
          Q ${cx - size * 0.2} ${size * 0.33} ${cx - size * 0.12} ${size * 0.3}
          Q ${cx - size * 0.16} ${size * 0.4} ${cx - size * 0.2} ${size * 0.46} Z`,
      fill: hairFill,
    }));
    g.append(svg('path', {
      d: `M ${cx + size * 0.215} ${size * 0.44}
          Q ${cx + size * 0.2} ${size * 0.33} ${cx + size * 0.12} ${size * 0.3}
          Q ${cx + size * 0.16} ${size * 0.4} ${cx + size * 0.2} ${size * 0.46} Z`,
      fill: hairFill,
    }));
  }

  // eyes
  const eyeY = size * 0.4;
  for (const s of [-1, 1]) {
    g.append(svg('circle', { cx: cx + s * size * 0.08, cy: eyeY, r: size * 0.019, fill: ink }));
  }

  // glasses
  if (look.glasses) {
    for (const s of [-1, 1]) {
      g.append(svg('circle', {
        cx: cx + s * size * 0.085, cy: eyeY, r: size * 0.058,
        fill: 'none', stroke: ink, 'stroke-width': 1.4, opacity: .8,
      }));
    }
    g.append(svg('line', {
      x1: cx - size * 0.027, y1: eyeY, x2: cx + size * 0.027, y2: eyeY,
      stroke: ink, 'stroke-width': 1.4, opacity: .8,
    }));
  }

  // mouth + optional beard
  if (look.beard) {
    g.append(svg('path', {
      d: `M ${cx - size * 0.13} ${size * 0.46}
          Q ${cx} ${size * 0.68} ${cx + size * 0.13} ${size * 0.46}
          Q ${cx} ${size * 0.56} ${cx - size * 0.13} ${size * 0.46} Z`,
      fill: hairFill, opacity: .85,
    }));
  }
  g.append(svg('path', {
    d: `M ${cx - size * 0.05} ${size * 0.52} Q ${cx} ${size * 0.55} ${cx + size * 0.05} ${size * 0.52}`,
    fill: 'none', stroke: ink, 'stroke-width': 1.2, opacity: .65,
  }));

  return g;
}

/* --- the timeline ----------------------------------------------------------- */

export function historyTimeline(container) {
  const wrap = el('div');
  container.replaceChildren();
  container.append(wrap);

  function draw() {
    const accent = token('--accent', '#0d7c74');
    const attn = token('--attn', '#b4530a');
    const neg = token('--neg', '#b3261e');
    const faint = token('--ink-faint', '#999');

    const toneColor = { hope: accent, winter: neg, thaw: attn };

    wrap.replaceChildren();

    // The era bar: hope, winter, thaw.
    const bar = svg('svg', {
      viewBox: '0 0 900 74', width: 900, height: 74,
      style: 'max-width:100%;height:auto;margin-bottom:1rem;',
      role: 'img',
      'aria-label':
        'A timeline from 1958 to 1986. 1958 to 1969 is marked as optimism, ' +
        '1969 to 1986 as the first AI winter, and 1986 onward as the revival.',
    });
    const spans = [
      { x: 0, w: 300, label: '1958 – 1969   optimism', color: accent },
      { x: 300, w: 420, label: '1969 – 1986   the first AI winter', color: neg },
      { x: 720, w: 180, label: '1986 –   revival', color: attn },
    ];
    for (const s of spans) {
      bar.append(svg('rect', {
        x: s.x + 2, y: 22, width: s.w - 4, height: 26, rx: 6,
        fill: s.color, opacity: .16, stroke: s.color, 'stroke-width': 1.2,
      }));
      bar.append(svg('text', {
        x: s.x + s.w / 2, y: 39, 'text-anchor': 'middle', 'font-size': 12,
        fill: s.color, 'font-weight': 600,
      }, s.label));
    }
    bar.append(svg('text', {
      x: 450, y: 66, 'text-anchor': 'middle', 'font-size': 11, fill: faint,
    }, 'seventeen years passed between the problem being proved and the fix being noticed'));
    wrap.append(el('div', { class: 'scroll-x' }, bar));

    // The people.
    const grid = el('div', {
      style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem',
    });

    for (const f of FIGURES) {
      const card = el('div', {
        class: 'card',
        style: `border-left:3px solid ${toneColor[f.tone]}`,
      });

      const head = el('div', { style: 'display:flex;gap:.7rem;align-items:flex-start' });
      const pic = svg('svg', {
        viewBox: '0 0 96 96', width: 72, height: 72,
        style: 'flex:none;border-radius:8px;background:var(--surface-2)',
        role: 'img',
        'aria-label': `Stylised illustration of ${f.name}`,
      }, portrait(f.look, 96));
      head.append(pic);

      head.append(el('div', {},
        el('div', {
          style: `font-family:var(--font-mono);font-size:.74rem;color:${toneColor[f.tone]};font-weight:700`,
        }, f.year),
        el('h4', { style: 'margin:.1rem 0 .05rem' }, f.name),
        el('div', { style: 'font-size:.72rem;color:var(--ink-faint)' }, f.life),
        el('div', { style: 'font-size:.78rem;color:var(--ink-dim);margin-top:.15rem' }, f.role),
      ));

      card.append(head);
      card.append(el('p', { style: 'margin-top:.6rem;font-size:.84rem' }, f.blurb));
      card.append(el('a', {
        href: f.link, target: '_blank', rel: 'noopener noreferrer',
        style: 'font-size:.76rem;display:inline-block;margin-top:.4rem',
      }, 'photograph and biography →'));
      grid.append(card);
    }

    wrap.append(grid);
    wrap.append(el('p', {
      class: 'fig-caption',
      style: 'margin-top:.9rem',
    }, 'Portraits are original stylised illustrations drawn in code, not photographs — ' +
       'follow the links for real images.'));
  }

  draw();
  const off = onThemeChange(draw);
  container.addEventListener('lfs:destroy', off);
  return { draw };
}
