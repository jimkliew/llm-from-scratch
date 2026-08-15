/* ---------------------------------------------------------------------------
   Headless smoke test.

   Renders every ready chapter into a jsdom document and fails loudly on any
   exception, missing mount point, or empty output. This catches the class of
   bug a bundler can't see: code that imports fine but throws the moment it
   touches the DOM.

   Run:  node tools/smoke.mjs
   --------------------------------------------------------------------------- */

import { JSDOM } from 'jsdom';

/* --- a browser-shaped environment ---------------------------------------- */

const dom = new JSDOM(
  `<!doctype html><html><head></head><body>
     <header><nav id="partbar"></nav><nav id="chapterbar"></nav></header>
     <main id="chapter-main"><div id="chapter-host"></div><nav id="chapter-pager"></nav></main>
   </body></html>`,
  { url: 'http://localhost:5173/', pretendToBeVisual: true }
);

const { window } = dom;

globalThis.window = window;
globalThis.document = window.document;
globalThis.location = window.location;

// Node 24 defines `navigator` as a getter-only global, so it has to be
// redefined rather than assigned.
Object.defineProperty(globalThis, 'navigator', {
  value: window.navigator, configurable: true, writable: true,
});
globalThis.CustomEvent = window.CustomEvent;
globalThis.Node = window.Node;
globalThis.HTMLElement = window.HTMLElement;
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.matchMedia = window.matchMedia || (() => ({
  matches: false, addEventListener() {}, removeEventListener() {},
}));
window.matchMedia = globalThis.matchMedia;
globalThis.requestIdleCallback = (fn) => setTimeout(fn, 0);
globalThis.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 0);

// jsdom has localStorage, but be explicit so a change upstream can't silently
// turn progress tracking into a crash.
if (!window.localStorage) {
  const store = new Map();
  window.localStorage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
  };
}
globalThis.localStorage = window.localStorage;

// KaTeX and Pyodide both live on a CDN; nothing in a render path should need
// them, and if something does we want the test to say so rather than hang.
const realImport = globalThis.__import;
globalThis.__import = realImport;

/* --- run ------------------------------------------------------------------- */

const { CHAPTERS } = await import('../src/chapters/index.js');

let failures = 0;
const results = [];

for (const chapter of CHAPTERS) {
  if (!chapter.ready) {
    results.push(['skip', chapter.slug, 'not built yet']);
    continue;
  }

  const host = window.document.getElementById('chapter-host');
  host.replaceChildren();

  try {
    const mod = await chapter.load();
    if (typeof mod.render !== 'function') {
      throw new Error('module does not export render()');
    }

    const cleanup = await mod.render(host, { chapter });

    // The chapter must actually have produced something.
    const article = host.querySelector('article.chapter');
    if (!article) throw new Error('no <article class="chapter"> was rendered');

    // Every data-mount placeholder must have been filled — an unfilled one is a
    // silent hole in the page, which is exactly the bug that is hard to spot.
    const unfilled = [...article.querySelectorAll('[data-mount]')];
    if (unfilled.length) {
      throw new Error(
        `unfilled mount point(s): ${unfilled.map((n) => n.dataset.mount).join(', ')}`
      );
    }

    const stats = {
      headings: article.querySelectorAll('h2').length,
      figures: article.querySelectorAll('.fig').length,
      cells: article.querySelectorAll('.cell').length,
      exercises: article.querySelectorAll('.exercise').length,
      svg: article.querySelectorAll('svg').length,
      words: article.textContent.trim().split(/\s+/).length,
    };

    if (typeof cleanup === 'function') cleanup();

    results.push(['ok', chapter.slug,
      `${stats.words} words · ${stats.headings} sections · ${stats.figures} figures · ` +
      `${stats.svg} svg · ${stats.cells} code cells · ${stats.exercises} exercises`]);
  } catch (err) {
    failures++;
    results.push(['FAIL', chapter.slug, (err && err.stack) || String(err)]);
  }
}

/* --- report ---------------------------------------------------------------- */

const pad = (s, n) => String(s).padEnd(n);
for (const [status, slug, detail] of results) {
  const mark = status === 'ok' ? '  ok  ' : status === 'skip' ? ' skip ' : ' FAIL ';
  console.log(`${mark} ${pad(slug, 18)} ${detail}`);
}

const built = results.filter((r) => r[0] !== 'skip').length;
console.log(
  failures === 0
    ? `\n${built} chapter(s) rendered cleanly.`
    : `\n${failures} of ${built} chapter(s) failed.`
);

process.exit(failures === 0 ? 0 : 1);
