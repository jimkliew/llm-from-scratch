/* ---------------------------------------------------------------------------
   Chapter authoring kit.

   Chapters are written as template-literal HTML with `data-mount` placeholders,
   then interactive pieces are slotted into those placeholders. That keeps the
   prose readable as prose and the widgets separate from it.
   --------------------------------------------------------------------------- */

import { el, html, esc, qs } from './dom.js';
import { typeset } from './katex.js';
import { isComplete, setComplete, onProgressChange } from './progress.js';

/**
 * Build a chapter <article>.
 *
 * @param {object} chapter  the registry entry
 * @param {string} body     markup for the chapter body
 */
export function chapterShell(chapter, body) {
  const article = el('article', { class: 'chapter' });
  article.append(html`
    <p class="kicker">${esc(chapter.nav)}</p>
    <h1>${esc(chapter.title)}</h1>
    <p class="dek">${esc(chapter.blurb)}</p>
    ${body}`);
  return article;
}

/** Slot a live element into a `data-mount="name"` placeholder. */
export function mount(root, name, node) {
  const slot = qs(`[data-mount="${name}"]`, root);
  if (!slot) {
    console.warn(`no mount point named "${name}"`);
    return null;
  }
  slot.replaceWith(node);
  return node;
}

/**
 * A figure: titled card with a body, an optional caption, and — always — a
 * text alternative, so the figure works for someone who can't see it.
 */
export function figure({ title, hint, caption, alt, body = null, id = null }) {
  const bodyEl = el('div', { class: 'fig-body' });
  if (body) bodyEl.append(body);

  return el('figure', { class: 'fig', id: id || undefined },
    (title || hint)
      ? el('div', { class: 'fig-head' },
          title ? el('h3', { class: 'fig-title' }, title) : el('span'),
          hint ? el('span', { class: 'fig-hint' }, hint) : null)
      : null,
    bodyEl,
    caption ? el('figcaption', { class: 'fig-caption' }, html`${caption}`) : null,
    alt
      ? el('details', { class: 'fig-alt' },
          el('summary', {}, 'Describe this figure in words'),
          el('div', { class: 'fig-alt-body' }, html`${alt}`))
      : null,
  );
}

/** The papers box at the foot of a chapter. */
export function papers(list, { title = 'Read the originals' } = {}) {
  return el('section', { class: 'papers' },
    el('h3', {}, title),
    el('ul', { class: 'paper-list' },
      ...list.map((p) => el('li', {},
        el('a', { href: p.url, target: '_blank', rel: 'noopener noreferrer' },
          el('span', { class: 'paper-year' }, String(p.year)),
          el('span', {},
            el('span', {}, p.title),
            el('br'),
            el('span', { class: 'paper-authors' }, p.authors)),
        ))),
    ));
}

/** "Under the hood" — the optional deeper-math panel. */
export function underTheHood(summary, bodyMarkup) {
  const d = el('details', { class: 'hood' },
    el('summary', {}, summary),
    el('div', { class: 'hood-body' }, html`${bodyMarkup}`));
  return d;
}

/** Mark-as-complete control at the end of every chapter. */
export function completionBar(slug, nextChapter) {
  const bar = el('div', { class: 'chapter-done' });

  function paint() {
    const done = isComplete(slug);
    bar.replaceChildren(
      el('span', {}, done ? '✓ Marked complete.' : 'Finished this chapter?'),
      el('button', {
        class: `btn ${done ? 'ghost' : 'primary'} small`,
        type: 'button',
        onclick: () => setComplete(slug, !done),
      }, done ? 'Mark as unread' : 'Mark complete'),
      nextChapter
        ? el('a', { class: 'btn small', href: `#/${nextChapter.slug}` }, `Next: ${nextChapter.nav} →`)
        : null,
    );
  }

  paint();
  const off = onProgressChange(paint);
  bar.addEventListener('lfs:destroy', off);
  return bar;
}

/**
 * Finish a chapter: typeset any math and return a cleanup function that fires
 * the destroy event widgets listen for.
 */
export function finalize(root, cleanups = []) {
  typeset(root);
  return () => {
    root.querySelectorAll('*').forEach((n) => n.dispatchEvent(new CustomEvent('lfs:destroy')));
    for (const fn of cleanups) {
      try { fn(); } catch (err) { console.error(err); }
    }
  };
}
