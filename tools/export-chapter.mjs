/* ---------------------------------------------------------------------------
   Export every chapter as a learner transcript.

   Renders the real chapter modules and writes out what a reader actually
   encounters, in order: the prose, each figure with its caption and text
   alternative, the starting contents of every code cell, and every exercise
   including the feedback shown for each answer.

   This is what the persona reviewers read. It is generated from the same code
   that builds the page, so their feedback lands on the real thing rather than
   on a summary of it.

   Run:  node tools/export-chapter.mjs [outdir]     default: personas/_course
   --------------------------------------------------------------------------- */

import { JSDOM, VirtualConsole } from 'jsdom';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const outDir = process.argv[2] || join(here, '..', 'personas', '_course');

const quiet = new VirtualConsole();
quiet.on('jsdomError', () => {});

const dom = new JSDOM(
  `<!doctype html><html><body>
     <nav id="partbar"></nav><nav id="chapterbar"></nav>
     <main id="chapter-main"><div id="chapter-host"></div><nav id="chapter-pager"></nav></main>
   </body></html>`,
  { url: 'http://localhost:5173/', pretendToBeVisual: true, virtualConsole: quiet }
);
const { window } = dom;
globalThis.window = window;
globalThis.document = window.document;
globalThis.location = window.location;
Object.defineProperty(globalThis, 'navigator', { value: window.navigator, configurable: true, writable: true });
globalThis.CustomEvent = window.CustomEvent;
globalThis.Node = window.Node;
globalThis.HTMLElement = window.HTMLElement;
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.matchMedia = window.matchMedia || (() => ({ matches: false, addEventListener() {}, removeEventListener() {} }));
window.matchMedia = globalThis.matchMedia;
globalThis.requestIdleCallback = (fn) => setTimeout(fn, 0);
globalThis.requestAnimationFrame = (fn) => setTimeout(() => fn(Date.now()), 0);
globalThis.localStorage = window.localStorage;

const { CHAPTERS, PARTS } = await import('../src/chapters/index.js');

const text = (node) => (node?.textContent || '').replace(/\s+/g, ' ').trim();

/** Walk a chapter's DOM in document order and emit markdown. */
function transcribe(article) {
  const out = [];
  let exerciseNo = 0;

  const walk = (node) => {
    if (node.nodeType !== 1) return;
    const cls = node.classList;

    if (cls.contains('fig')) {
      const title = text(node.querySelector('.fig-title'));
      const hint = text(node.querySelector('.fig-hint'));
      const caption = text(node.querySelector('figcaption'));
      const alt = text(node.querySelector('.fig-alt-body'));
      const controls = [...node.querySelectorAll('.control-label > span:first-child, .seg button, .btn')]
        .map((c) => text(c)).filter(Boolean);

      out.push(`\n> **[FIGURE: ${title || 'untitled'}]**${hint ? ` _(${hint})_` : ''}`);
      if (alt) out.push(`> *What you see:* ${alt}`);
      if (caption) out.push(`> *Caption:* ${caption}`);
      if (controls.length) out.push(`> *You can interact with:* ${[...new Set(controls)].join(' · ')}`);
      out.push('');
      return;
    }

    if (cls.contains('cell')) {
      const title = text(node.querySelector('.cell-title'));
      const code = node.querySelector('.ed-ta')?.value || '';
      const runnable = !!node.querySelector('.cell-actions');
      out.push(`\n**[${runnable ? 'RUNNABLE CODE CELL' : 'CODE (read-only)'}${title ? ': ' + title : ''}]**`);
      out.push('```python');
      out.push(code.trimEnd());
      out.push('```\n');
      return;
    }

    if (cls.contains('exercise')) {
      exerciseNo++;
      out.push(`\n**[EXERCISE ${exerciseNo}]** ${text(node.querySelector('.ex-prompt'))}`);
      const choices = [...node.querySelectorAll('.ex-choice')];
      if (choices.length) {
        choices.forEach((c, i) => out.push(`  ${String.fromCharCode(97 + i)}. ${text(c).replace(/^[a-z]\.\s*/, '')}`));
      }
      const starter = node.querySelector('.ed-ta')?.value;
      if (starter) {
        out.push('  Starter code:');
        out.push('  ```python');
        out.push(starter.trimEnd().split('\n').map((l) => '  ' + l).join('\n'));
        out.push('  ```');
      }
      out.push('');
      return;
    }

    if (cls.contains('hood')) {
      out.push(`\n<details: ${text(node.querySelector('summary'))}>`);
      out.push(text(node.querySelector('.hood-body')));
      out.push('</details>\n');
      return;
    }

    if (cls.contains('note')) {
      const t = text(node.querySelector('.note-title'));
      out.push(`\n> **${t || 'Note'}:** ${text(node).replace(t, '').trim()}\n`);
      return;
    }

    if (cls.contains('papers')) {
      out.push('\n**Papers linked:**');
      for (const a of node.querySelectorAll('.paper-list a')) {
        out.push(`  - ${text(a)}`);
      }
      out.push('');
      return;
    }

    if (cls.contains('two-col')) {
      for (const card of node.querySelectorAll('.card')) {
        out.push(`- **${text(card.querySelector('h4'))}** — ${text(card.querySelector('p'))}`);
      }
      out.push('');
      return;
    }

    switch (node.tagName) {
      case 'H1': out.push(`\n# ${text(node)}\n`); return;
      case 'H2': out.push(`\n## ${text(node)}\n`); return;
      case 'H3': out.push(`\n### ${text(node)}\n`); return;
      case 'P': {
        const t = text(node);
        if (t) out.push(t + '\n');
        return;
      }
      case 'UL': case 'OL': {
        for (const li of node.children) out.push(`  - ${text(li)}`);
        out.push('');
        return;
      }
      case 'BLOCKQUOTE': out.push(`\n> ${text(node)}\n`); return;
      default: break;
    }

    if (node.dataset?.texBlock) {
      out.push(`\n    [FORMULA]  ${node.dataset.texBlock}\n`);
      return;
    }

    for (const child of node.children) walk(child);
  };

  for (const child of article.children) walk(child);
  return out.join('\n').replace(/\n{3,}/g, '\n\n');
}

await mkdir(outDir, { recursive: true });

const host = window.document.getElementById('chapter-host');
const index = [];

for (const chapter of CHAPTERS) {
  if (!chapter.ready) {
    index.push(`- ${chapter.slug} — NOT YET WRITTEN`);
    continue;
  }
  host.replaceChildren();
  const mod = await chapter.load();
  const cleanup = await mod.render(host, { chapter });
  const article = host.querySelector('article.chapter');

  const part = PARTS.find((p) => p.id === chapter.part);
  const body =
    `<!-- generated by tools/export-chapter.mjs — do not edit -->\n` +
    `Part: ${part?.label ?? chapter.part}\n` +
    `URL: http://localhost:5173/#/${chapter.slug}\n\n` +
    transcribe(article) + '\n';

  const file = `${String(CHAPTERS.indexOf(chapter) + 1).padStart(2, '0')}-${chapter.slug}.md`;
  await writeFile(join(outDir, file), body);
  index.push(`- [${chapter.title}](${file}) — ${chapter.blurb}`);
  if (typeof cleanup === 'function') cleanup();
  console.log(`  ${file}  (${body.split(/\s+/).length} words)`);
}

await writeFile(join(outDir, 'README.md'),
  `# The course, as a learner reads it\n\n` +
  `Generated from the real chapter modules by \`tools/export-chapter.mjs\`.\n` +
  `Figures appear as their text alternatives — the same description a screen\n` +
  `reader gives — because the reviewers cannot see images.\n\n` +
  index.join('\n') + '\n');

console.log(`\nExported to ${outDir}`);
