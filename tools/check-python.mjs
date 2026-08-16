/* ---------------------------------------------------------------------------
   Run every piece of Python in the course, in the real runtime.

   This loads the same Pyodide the browser loads and executes:

     · every editable code cell, exactly as a learner first sees it
     · every code exercise's model solution, against its own assertions
     · every code exercise's *starter*, which must FAIL — otherwise the
       exercise is already solved and teaches nothing

   A broken code cell is a broken lesson, so this is the most important check
   in the repo.

   Run:  node tools/check-python.mjs [chapter-slug ...]
   --------------------------------------------------------------------------- */

import { JSDOM } from 'jsdom';
import { loadPyodide } from 'pyodide';

/* --- browser-shaped environment (same shims as the render smoke test) ------ */

// jsdom has no canvas and can't fetch the KaTeX CDN. Both are expected here and
// both are handled gracefully by the site, so keep them out of the report.
const quiet = new (await import('jsdom')).VirtualConsole();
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

/* --- Python ---------------------------------------------------------------- */

process.stdout.write('booting Python + NumPy… ');
const py = await loadPyodide({ stdout: () => {}, stderr: () => {} });
await py.loadPackage('numpy');

const { BRIDGE_PY } = await import('../src/core/pyodide.js');

// The viz bridge, stubbed: record the calls so we can report what each cell
// drew, and assert the payloads are at least well-formed.
const vizCalls = [];
py.registerJsModule('_viz_js', {
  emit(kind, payloadJson) {
    try {
      vizCalls.push({ kind, payload: JSON.parse(payloadJson) });
    } catch (err) {
      vizCalls.push({ kind, error: 'payload was not valid JSON: ' + err.message });
    }
  },
});
await py.runPythonAsync(BRIDGE_PY);
console.log('ready.\n');

/** Run a snippet in a fresh namespace. Returns {ok, error, stdout}. */
async function run(code, { namespace } = {}) {
  // batched drops the newline; rejoin with one (same as src/core/pyodide.js)
  const chunks = [];
  py.setStdout({ batched: (s) => chunks.push(s) });
  py.setStderr({ batched: (s) => chunks.push(s) });
  try {
    await py.runPythonAsync(code, { globals: namespace || py.globals.get('dict')() });
    return { ok: true, stdout: chunks.join('\n') };
  } catch (err) {
    return { ok: false, stdout: chunks.join('\n'), error: String(err.message || err).split('\n').slice(-6).join('\n') };
  } finally {
    py.setStdout({});
    py.setStderr({});
  }
}

/* --- preflight: stdout must preserve line breaks ----------------------------

   Pyodide's batched writer calls back once per line and does NOT include the
   newline. Join those with '' and every print() in every cell runs together on
   a single line — which no pass/fail check would ever notice, because the code
   still runs perfectly. So assert it directly.                              */

{
  const probe = await run('print("a")\nprint("b")\nprint("c")');
  if (probe.stdout !== 'a\nb\nc') {
    console.error('PREFLIGHT FAILED — stdout line breaks are being lost.');
    console.error('  expected: ' + JSON.stringify('a\nb\nc'));
    console.error('  got:      ' + JSON.stringify(probe.stdout));
    process.exit(1);
  }
  console.log('  preflight ok: stdout preserves line breaks\n');
}

/* --- walk the chapters ------------------------------------------------------ */

const { CHAPTERS } = await import('../src/chapters/index.js');
const only = process.argv.slice(2);
const host = window.document.getElementById('chapter-host');

let pass = 0;
let fail = 0;
const problems = [];

for (const chapter of CHAPTERS) {
  if (!chapter.ready) continue;
  if (only.length && !only.includes(chapter.slug)) continue;

  host.replaceChildren();
  const mod = await chapter.load();
  const cleanup = await mod.render(host, { chapter });
  const article = host.querySelector('article.chapter');

  console.log(`\x1b[1m${chapter.slug}\x1b[0m`);

  /* --- editable code cells ------------------------------------------------- */

  const cells = [...article.querySelectorAll('.cell')].filter(
    // Read-only listings (previews of code not yet explained) have no Run button.
    (c) => c.querySelector('.cell-actions')
  );

  // Cells tagged with the same data-ns share a Python namespace and are meant
  // to be run in order, notebook-style. Give each such group one namespace so
  // later cells can see what earlier ones defined.
  const shared = new Map();

  for (const [i, cell] of cells.entries()) {
    const title = cell.querySelector('.cell-title')?.textContent || `cell ${i + 1}`;
    const code = cell.querySelector('.ed-ta')?.value ?? '';
    if (!code.trim()) continue;

    const nsKey = cell.dataset.ns;
    if (nsKey && !shared.has(nsKey)) shared.set(nsKey, py.globals.get('dict')());

    vizCalls.length = 0;
    const r = await run(code, nsKey ? { namespace: shared.get(nsKey) } : {});
    const drew = vizCalls.length ? `  (drew ${vizCalls.map((v) => v.kind).join(', ')})` : '';
    const badPayload = vizCalls.find((v) => v.error);

    if (r.ok && !badPayload) {
      pass++;
      console.log(`   ok   cell: ${title}${drew}`);
    } else {
      fail++;
      const why = badPayload ? badPayload.error : r.error;
      console.log(`   \x1b[31mFAIL\x1b[0m cell: ${title}`);
      problems.push({ chapter: chapter.slug, what: `cell "${title}"`, why });
    }
  }

  /* --- code exercises ------------------------------------------------------- */

  const sets = [...article.querySelectorAll('.exercise-set')];
  const items = sets.flatMap((s) => s.__items || []);

  for (const ex of items.filter((e) => e.type === 'code')) {
    const setup = ex.starterSetup || '';

    // 1. The published solution must satisfy the assertions.
    const nsSolution = py.globals.get('dict')();
    const solved = await run(setup + '\n' + (ex.solution || ex.starter), { namespace: nsSolution });
    let verdict = solved.ok ? await run(ex.check, { namespace: nsSolution }) : solved;
    nsSolution.destroy?.();

    if (verdict.ok) {
      pass++;
      console.log(`   ok   exercise solution: ${ex.id}`);
    } else {
      fail++;
      console.log(`   \x1b[31mFAIL\x1b[0m exercise solution: ${ex.id}`);
      problems.push({ chapter: chapter.slug, what: `exercise "${ex.id}" solution`, why: verdict.error });
    }

    // 2. The starter must NOT satisfy them — otherwise there's nothing to do.
    const nsStarter = py.globals.get('dict')();
    const started = await run(setup + '\n' + ex.starter, { namespace: nsStarter });
    const starterVerdict = started.ok ? await run(ex.check, { namespace: nsStarter }) : started;
    nsStarter.destroy?.();

    if (starterVerdict.ok) {
      fail++;
      console.log(`   \x1b[31mFAIL\x1b[0m exercise starter passes already: ${ex.id}`);
      problems.push({
        chapter: chapter.slug,
        what: `exercise "${ex.id}"`,
        why: 'the starter code already passes the check — the exercise asks the learner to do nothing',
      });
    } else {
      pass++;
      console.log(`   ok   exercise starts unsolved: ${ex.id}`);
    }

    // 3. Declared wrong answers must be REJECTED.
    //
    //    A grader that passes the model solution proves nothing about whether it
    //    catches plausible mistakes. Every hole found in review gets pinned here
    //    as a `wrong` entry, so it can never silently reopen.
    for (const w of ex.wrong || []) {
      const ns = py.globals.get('dict')();
      const ran = await run(setup + '\n' + w.code, { namespace: ns });
      const verdictW = ran.ok ? await run(ex.check, { namespace: ns }) : ran;
      ns.destroy?.();

      if (verdictW.ok) {
        fail++;
        console.log(`   \x1b[31mFAIL\x1b[0m grader accepts a wrong answer: ${ex.id} — ${w.label}`);
        problems.push({
          chapter: chapter.slug,
          what: `exercise "${ex.id}" grader`,
          why: `it accepts a known-wrong answer: ${w.label}`,
        });
      } else {
        pass++;
        console.log(`   ok   grader rejects: ${ex.id} — ${w.label}`);
      }
    }
  }

  if (typeof cleanup === 'function') cleanup();
}

/* --- report ------------------------------------------------------------------ */

console.log('');
if (problems.length) {
  console.log('\x1b[1mProblems\x1b[0m');
  for (const p of problems) {
    console.log(`\n  ${p.chapter} — ${p.what}`);
    console.log('    ' + String(p.why).split('\n').join('\n    '));
  }
  console.log('');
}
console.log(
  fail === 0
    ? `\x1b[32m${pass} Python checks passed.\x1b[0m`
    : `\x1b[31m${fail} failed\x1b[0m, ${pass} passed.`
);

process.exit(fail === 0 ? 0 : 1);
