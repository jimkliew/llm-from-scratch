/* ---------------------------------------------------------------------------
   Token strip.

   Shows text after tokenization: every token as its own box, colour-cycled so
   the boundaries are obvious, with the integer id underneath when there is one.
   Whitespace is made visible, because "where does the space go?" is the single
   most common question people have about tokenizers.
   --------------------------------------------------------------------------- */

import { el } from '../core/dom.js';
import { series } from './palette.js';

export function tokenStrip(container, opts = {}) {
  const { items = [], title = null, caption = null } = opts;

  container.replaceChildren();
  if (title) container.append(el('p', { class: 'fig-hint', style: 'margin-bottom:.5rem' }, title));

  const strip = el('div', { class: 'tokenstrip' });

  items.forEach((item, i) => {
    const [text, id] = Array.isArray(item) ? item : [item, null];
    const shown = String(text)
      .replace(/ /g, '␣')
      .replace(/\n/g, '⏎')
      .replace(/\t/g, '⇥');

    const color = series(i % 6);
    const box = el('span', {
      class: 'token-box',
      style: `--tok: ${color}`,
      title: id !== null ? `id ${id}` : undefined,
    },
      el('span', { class: 'token-text' }, shown),
      id !== null ? el('span', { class: 'token-id' }, String(id)) : null,
    );
    strip.append(box);
  });

  container.append(strip);

  const summary = el('p', { class: 'fig-caption' },
    `${items.length} token${items.length === 1 ? '' : 's'}. ` +
    `␣ marks a space, ⏎ a newline — spaces usually belong to the token that follows them.`);
  container.append(summary);

  if (caption) container.append(el('p', { class: 'fig-caption' }, caption));
}
