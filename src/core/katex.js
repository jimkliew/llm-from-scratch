/* ---------------------------------------------------------------------------
   Math typesetting.

   KaTeX is loaded lazily and only if a chapter actually asks for a formula.
   If the CDN is unreachable the formula degrades to readable monospace TeX
   rather than an empty box — the course must never depend on a formula
   rendering in order to make sense.
   --------------------------------------------------------------------------- */

import { el } from './dom.js';

const KATEX_URL = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.mjs';

let katexPromise = null;

function loadKatex() {
  if (!katexPromise) {
    katexPromise = import(/* @vite-ignore */ KATEX_URL)
      .then((m) => m.default || m)
      .catch((err) => {
        console.warn('KaTeX unavailable; showing raw TeX', err);
        return null;
      });
  }
  return katexPromise;
}

/**
 * Inline math: math`e^{i\pi}` or math('e^{i\\pi}').
 * Returns an element that fills itself in once KaTeX arrives.
 */
export function math(tex, { display = false } = {}) {
  const source = Array.isArray(tex) ? tex.join('') : String(tex);
  const node = el(display ? 'div' : 'span', {
    class: display ? 'math-block' : 'math-inline',
  }, el('span', { class: 'math-fallback' }, source));

  loadKatex().then((katex) => {
    if (!katex) return;
    try {
      node.replaceChildren();
      katex.render(source, node, {
        displayMode: display,
        throwOnError: false,
        output: 'html',
      });
    } catch (err) {
      console.warn('KaTeX could not render:', source, err);
    }
  });

  return node;
}

/** Display-mode helper, since most course formulas are block-level. */
export function mathBlock(tex) {
  return math(tex, { display: true });
}

/**
 * Typeset every `data-tex` element inside a chapter after it renders — lets
 * chapters write formulas straight into their template-literal HTML:
 *
 *   <span data-tex="\alpha"></span>
 *   <div data-tex-block="q \cdot k = \sum_i q_i k_i"></div>
 */
export function typeset(root) {
  const inline = [...root.querySelectorAll('[data-tex]')];
  const block = [...root.querySelectorAll('[data-tex-block]')];
  if (!inline.length && !block.length) return;

  // Show the raw TeX immediately so nothing is blank while KaTeX loads.
  for (const node of inline) {
    if (!node.textContent.trim()) {
      node.append(el('span', { class: 'math-fallback' }, node.dataset.tex));
    }
  }
  for (const node of block) {
    node.classList.add('math-block');
    if (!node.textContent.trim()) {
      node.append(el('span', { class: 'math-fallback' }, node.dataset.texBlock));
    }
  }

  loadKatex().then((katex) => {
    if (!katex) return;
    for (const node of inline) {
      node.replaceChildren();
      katex.render(node.dataset.tex, node, { throwOnError: false, output: 'html' });
    }
    for (const node of block) {
      node.replaceChildren();
      katex.render(node.dataset.texBlock, node, {
        displayMode: true, throwOnError: false, output: 'html',
      });
    }
  });
}
