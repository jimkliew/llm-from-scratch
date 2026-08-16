/* ---------------------------------------------------------------------------
   A runnable code cell: editor + Run + output + a drawing panel.

   This is the workhorse of the course. Everything a learner edits and runs
   goes through here, and the Python that runs is exactly the Python they see —
   no hidden preamble beyond the imports named in the cell header.
   --------------------------------------------------------------------------- */

import { el } from './dom.js';
import { createEditor } from './editor.js';
import { runPython, getPyodide, isReady, onPyodideStatus, captureViz, makeNamespace } from './pyodide.js';
import { makeVizSink, releaseVizSink } from './viz-bridge.js';

/*
 * Shared Python sessions, keyed by name.
 *
 * Some chapters are notebooks: cell 4 uses what cell 1 defined. Those cells
 * pass the same `nsKey` and get the same namespace. It is created on the first
 * Run — never at render time, so opening a chapter still costs nothing.
 */
const namespaces = new Map();

function sharedNamespace(key) {
  if (!namespaces.has(key)) namespaces.set(key, makeNamespace());
  return namespaces.get(key);
}

/** Forget a chapter's session, so "start over" really starts over. */
export function resetNamespace(key) {
  namespaces.delete(key);
}

/**
 * @param {object} opts
 *   code       initial source
 *   title      short description shown in the cell header
 *   nsKey      share a Python session with other cells using the same key
 *   autorun    run once as soon as Python is available
 *   hint       small text under the header
 */
export function codeCell(opts = {}) {
  const {
    code = '',
    title = '',
    nsKey = null,
    autorun = false,
    solution = null,
  } = opts;

  const out = el('div', { class: 'cell-out' });
  const vizPanel = el('div', { class: 'cell-viz' });

  const runBtn = el('button', { class: 'btn primary small', type: 'button' }, 'Run');
  const resetBtn = el('button', { class: 'btn ghost small', type: 'button' }, 'Reset');
  const solveBtn = solution
    ? el('button', { class: 'btn ghost small', type: 'button' }, 'Show solution')
    : null;

  const editor = createEditor(code, { onRun: () => run() });

  const cell = el('div', {
    class: 'cell',
    // Cells that share a namespace must be run in order, and the offline
    // checker needs to know that so it doesn't run cell 4 in an empty world.
    ...(nsKey ? { dataset: { ns: nsKey } } : {}),
  },
    el('div', { class: 'cell-head' },
      el('span', { class: 'cell-lang' }, 'python'),
      el('span', { class: 'cell-title' }, title),
      el('div', { class: 'cell-actions' },
        solveBtn,
        resetBtn,
        runBtn),
    ),
    editor.node,
    vizPanel,
    out,
  );

  let running = false;

  async function run() {
    if (running) return;
    running = true;
    runBtn.disabled = true;
    runBtn.textContent = isReady() ? 'Running…' : 'Starting Python…';
    out.className = 'cell-out';
    out.textContent = '';

    const sink = makeVizSink(vizPanel);
    const restoreViz = captureViz(sink);

    try {
      // Touch the runtime first so the button label can reflect the download.
      if (!isReady()) {
        const stop = onPyodideStatus(({ state, detail }) => {
          if (state === 'loading' && detail) runBtn.textContent = detail;
        });
        try { await getPyodide(); } finally { stop(); }
        runBtn.textContent = 'Running…';
      }

      const ns = nsKey ? await sharedNamespace(nsKey) : undefined;
      const result = await runPython(editor.getValue(), { namespace: ns });

      if (result.ok) {
        const text = [result.stdout, result.repr && result.repr !== 'None' ? result.repr : '']
          .filter(Boolean)
          .join('\n')
          .replace(/\n+$/, '');
        if (text) {
          out.className = 'cell-out';
          out.replaceChildren(el('span', { class: 'out-label' }, 'output'), document.createTextNode(text));
        }
      } else {
        out.className = 'cell-out error';
        out.replaceChildren(
          el('span', { class: 'out-label' }, 'error'),
          document.createTextNode(result.stdout ? result.stdout + '\n' + result.error : result.error),
        );
      }
    } catch (err) {
      out.className = 'cell-out error';
      out.textContent = err.message || String(err);
    } finally {
      restoreViz();
      running = false;
      runBtn.disabled = false;
      runBtn.textContent = 'Run';
    }
  }

  runBtn.addEventListener('click', run);
  resetBtn.addEventListener('click', () => {
    editor.setValue(code);
    out.textContent = '';
    out.className = 'cell-out';
    vizPanel.replaceChildren();
  });
  solveBtn?.addEventListener('click', () => {
    editor.setValue(solution);
    solveBtn.textContent = 'Solution shown';
    solveBtn.disabled = true;
  });

  if (autorun) {
    // Only once Python is genuinely ready — never force the download.
    const stop = onPyodideStatus(({ state }) => {
      if (state === 'ready') { stop(); run(); }
    });
  }

  cell.addEventListener('lfs:destroy', () => releaseVizSink(vizPanel));

  return { node: cell, run, editor, vizPanel };
}

/** Convenience: a cell with no editing affordances, for read-only listings. */
export function codeBlock(code, { title = '' } = {}) {
  const editor = createEditor(code, {});
  editor.node.querySelector('.ed-ta')?.setAttribute('readonly', '');
  return el('div', { class: 'cell' },
    el('div', { class: 'cell-head' },
      el('span', { class: 'cell-lang' }, 'python'),
      el('span', { class: 'cell-title' }, title)),
    editor.node);
}
