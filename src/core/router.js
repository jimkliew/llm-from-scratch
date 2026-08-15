/* ---------------------------------------------------------------------------
   Hash routing + the two-level tab bar.

   Every chapter is one tab on one page. The URL carries the chapter slug
   (#/attention) so any chapter is directly linkable and the back button works.

   A chapter module exports:  render(host) -> optional cleanup function
   --------------------------------------------------------------------------- */

import { CHAPTERS, PARTS, bySlug, DEFAULT_SLUG, neighbours } from '../chapters/index.js';
import { html, qs, esc } from './dom.js';
import { isComplete, setLastVisited, onProgressChange } from './progress.js';

let currentSlug = null;
let cleanupCurrent = null;
let activePart = null;

/* --- reading the URL ---------------------------------------------------- */

function slugFromHash() {
  const raw = location.hash.replace(/^#\/?/, '').trim();
  return bySlug[raw] ? raw : DEFAULT_SLUG;
}

export function go(slug) {
  if (location.hash === `#/${slug}`) render();
  else location.hash = `#/${slug}`;
}

/* --- navigation chrome -------------------------------------------------- */

function renderPartBar() {
  const bar = qs('#partbar');
  bar.replaceChildren(
    html`${PARTS.map((p) => `
      <button class="part-tab" type="button" role="tab"
              data-part="${esc(p.id)}"
              aria-selected="${p.id === activePart}">
        ${p.num ? `<span class="part-num">${esc(p.num)}</span>` : ''}${esc(p.label)}
      </button>`)}`
  );

  bar.querySelectorAll('.part-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      // Selecting a part jumps to its first chapter.
      const first = CHAPTERS.find((c) => c.part === btn.dataset.part);
      if (first) go(first.slug);
    });
  });
}

function renderChapterBar() {
  const bar = qs('#chapterbar');
  const chapters = CHAPTERS.filter((c) => c.part === activePart);

  bar.replaceChildren(
    html`${chapters.map((c) => `
      <button class="chapter-tab" type="button"
              data-slug="${esc(c.slug)}"
              title="${esc(c.blurb)}"
              ${c.slug === currentSlug ? 'aria-current="page"' : ''}>
        ${isComplete(c.slug) ? '<span class="done-tick" aria-label="completed">✓</span>' : ''}
        ${esc(c.nav)}${c.ready ? '' : ' <span class="tag">soon</span>'}
      </button>`)}`
  );

  bar.querySelectorAll('.chapter-tab').forEach((btn) => {
    btn.addEventListener('click', () => go(btn.dataset.slug));
  });

  const active = bar.querySelector('[aria-current="page"]');
  if (active) active.scrollIntoView({ inline: 'nearest', block: 'nearest' });
}

function renderPager(slug) {
  const { prev, next } = neighbours(slug);
  const pager = qs('#chapter-pager');
  pager.replaceChildren(
    html`
      ${prev ? `<a class="pager-link prev" href="#/${esc(prev.slug)}">
                  <span class="pager-dir">← Previous</span>
                  <span class="pager-title">${esc(prev.title)}</span>
                </a>` : '<span></span>'}
      ${next ? `<a class="pager-link next" href="#/${esc(next.slug)}">
                  <span class="pager-dir">Next →</span>
                  <span class="pager-title">${esc(next.title)}</span>
                </a>` : ''}`
  );
}

/* --- chapter rendering --------------------------------------------------- */

function placeholder(chapter) {
  return html`
    <article class="chapter">
      <p class="kicker">${esc(chapter.nav)}</p>
      <h1>${esc(chapter.title)}</h1>
      <p class="dek">${esc(chapter.blurb)}</p>
      <div class="note warn">
        <span class="note-title">Being written</span>
        <p>This chapter isn't ready yet. The course is built in order, so
        everything before it is complete and worth reading first.</p>
      </div>
    </article>`;
}

async function render() {
  const slug = slugFromHash();
  const chapter = bySlug[slug];
  const host = qs('#chapter-host');

  // Tear down whatever the previous chapter set up (animation frames,
  // listeners, observers) before replacing the DOM it was attached to.
  if (typeof cleanupCurrent === 'function') {
    try { cleanupCurrent(); } catch (err) { console.error('chapter cleanup failed', err); }
  }
  cleanupCurrent = null;

  currentSlug = slug;
  activePart = chapter.part;
  setLastVisited(slug);

  renderPartBar();
  renderChapterBar();
  renderPager(slug);
  document.title = `${chapter.title} — LLMs from Scratch`;

  if (!chapter.ready) {
    host.replaceChildren(placeholder(chapter));
  } else {
    host.replaceChildren(html`<div class="boot-note">Loading ${esc(chapter.nav)}…</div>`);
    try {
      const mod = await chapter.load();
      // Guard against a fast second navigation resolving out of order.
      if (currentSlug !== slug) return;
      host.replaceChildren();
      cleanupCurrent = (await mod.render(host, { chapter })) || null;
    } catch (err) {
      console.error(err);
      host.replaceChildren(html`
        <article class="chapter">
          <h1>${esc(chapter.title)}</h1>
          <div class="note warn">
            <span class="note-title">This chapter failed to load</span>
            <p>${esc(err.message || String(err))}</p>
            <p>A reload usually fixes it. If not, the chapter has a bug —
            please open an issue.</p>
          </div>
        </article>`);
    }
  }

  // Land at the top of the new chapter, and move focus there so keyboard and
  // screen-reader users are taken to the new content rather than left behind
  // in the tab bar.
  window.scrollTo({ top: 0, behavior: 'instant' in window ? 'instant' : 'auto' });
  qs('#chapter-main').focus({ preventScroll: true });
}

export function startRouter() {
  window.addEventListener('hashchange', render);
  onProgressChange(() => {
    if (currentSlug) renderChapterBar();
  });
  render();
}

export function currentChapter() {
  return bySlug[currentSlug] || null;
}
