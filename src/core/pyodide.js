/* ---------------------------------------------------------------------------
   The Python runtime.

   Pyodide is real CPython compiled to WebAssembly — about 16 MB with NumPy.
   That is the single biggest cost on this site, so the rules are:

     1. Never load it during page boot. The page must be readable instantly.
     2. Start fetching it once the browser goes idle, so by the time anyone
        clicks "Run" it is usually already there.
     3. If it isn't ready, say so plainly and keep the page usable.

   After the first visit the browser's HTTP cache serves it, so the wait
   happens at most once per learner.
   --------------------------------------------------------------------------- */

/*
 * Where to load Python from, in order of preference.
 *
 * First choice is our own origin: `tools/copy-pyodide.mjs` stages the runtime
 * into public/pyodide/ at build time. Self-hosting means the version can never
 * drift out from under us and the site works offline.
 *
 * The CDN entries are a fallback for someone who opens the source without
 * having run a build. Note the version scheme: Pyodide's npm releases now track
 * CPython (314.x = Python 3.14), *not* the old 0.2x numbering — a range pinned
 * to the old scheme resolves to a stale build whose package wheels 404.
 */
function runtimeCandidates() {
  const bases = [];
  // Resolved lazily: this module is also imported by the offline tooling,
  // where there is no document to resolve against.
  if (typeof document !== 'undefined' && document.baseURI) {
    bases.push(new URL('pyodide/', document.baseURI).href);
  }
  bases.push('https://cdn.jsdelivr.net/npm/pyodide@314/');
  bases.push('https://cdn.jsdelivr.net/npm/pyodide/');
  return bases;
}

const PACKAGES = ['numpy'];

let loadPromise = null;
let pyodide = null;
let prefetchTimer = null;

/* --- status broadcasting ------------------------------------------------- */

const statusListeners = new Set();
let lastStatus = { state: 'idle', detail: '' };

export function onPyodideStatus(fn) {
  statusListeners.add(fn);
  fn(lastStatus);
  return () => statusListeners.delete(fn);
}

function setStatus(state, detail = '') {
  lastStatus = { state, detail };
  for (const fn of statusListeners) {
    try { fn(lastStatus); } catch (err) { console.error(err); }
  }
}

export function isReady() {
  return pyodide !== null;
}

/* --- loading -------------------------------------------------------------- */

async function loadFrom(base) {
  const { loadPyodide } = await import(/* @vite-ignore */ `${base}pyodide.mjs`);
  return loadPyodide({ indexURL: base });
}

async function boot() {
  setStatus('loading', 'Downloading Python…');

  let py = null;
  for (const base of runtimeCandidates()) {
    try {
      py = await loadFrom(base);
      // Loading the interpreter is not enough — the packages have to come from
      // the same place. A base that serves pyodide.mjs but 404s on the NumPy
      // wheel is worse than useless, so prove it works before accepting it.
      setStatus('loading', 'Loading NumPy…');
      await py.loadPackage(PACKAGES);
      break;
    } catch (err) {
      console.warn(`Pyodide unusable from ${base}:`, err);
      py = null;
    }
  }

  if (!py) {
    setStatus('error');
    throw new Error(
      'Could not load the Python runtime. If you are running this locally, ' +
      '`npm install` then `npm run dev` will stage it. Everything else on the ' +
      'page still works.'
    );
  }

  setStatus('loading', 'Preparing…');
  await installBridge(py);

  pyodide = py;
  setStatus('ready');
  return py;
}

/** Load (or return the in-flight load of) the Python runtime. */
export function getPyodide() {
  if (!loadPromise) loadPromise = boot();
  return loadPromise;
}

/**
 * Hand in an already-booted runtime instead of loading one.
 *
 * The offline checkers boot Pyodide themselves from the npm package, so this
 * lets them exercise the very same code paths the browser uses — including the
 * agent's test runner — rather than a parallel implementation that could drift.
 */
export function adoptPyodide(py) {
  pyodide = py;
  loadPromise = Promise.resolve(py);
  setStatus('ready');
  return py;
}

/**
 * Begin loading in the background after the page settles. Safe to call more
 * than once; only the first call does anything.
 */
export function schedulePrefetch(delayMs = 1200) {
  if (loadPromise || prefetchTimer) return;

  // Respect a metered or explicitly data-saving connection: on those, wait for
  // an actual click rather than spending 16 MB of someone's allowance.
  const conn = navigator.connection;
  if (conn && (conn.saveData || /^(slow-)?2g$/.test(conn.effectiveType || ''))) return;

  const start = () => {
    prefetchTimer = null;
    getPyodide().catch(() => { /* surfaced when a cell is actually run */ });
  };

  prefetchTimer = setTimeout(() => {
    if ('requestIdleCallback' in window) requestIdleCallback(start, { timeout: 4000 });
    else start();
  }, delayMs);
}

/* --- the viz bridge ------------------------------------------------------- */

/*
 * Python computes; JavaScript draws. Rather than ship matplotlib (huge, static,
 * and ugly), a small `viz` module inside Python hands plain data across to the
 * canvas renderers on this side. Payloads cross as JSON, which keeps the
 * boundary obvious and avoids leaking proxy objects that need manual freeing.
 */

let vizSink = null;

/** Point subsequent viz.* calls at a renderer. Returns a restore function. */
export function captureViz(sink) {
  const previous = vizSink;
  vizSink = sink;
  return () => { vizSink = previous; };
}

/* Exported so the offline Python checker can install the identical bridge and
   the two can never drift apart. */
export const BRIDGE_PY = `
import json as _json
import types as _types
import sys as _sys
import _viz_js

def _plain(value):
    """NumPy arrays, scalars and nested containers -> JSON-safe Python."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item") and getattr(value, "shape", None) == ():
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value

def _emit(kind, **payload):
    _viz_js.emit(kind, _json.dumps(_plain(payload)))

_viz = _types.ModuleType("viz")
_viz.__doc__ = "Draw into the panel above this code cell."

def heatmap(matrix, rows=None, cols=None, title=None, scale=None):
    """Show a matrix as a colour grid. rows/cols are optional axis labels."""
    _emit("heatmap", matrix=matrix, rows=rows, cols=cols, title=title, scale=scale)

def line(series, label=None, title=None, xlabel=None, ylabel=None, reset=False):
    """Plot one or more series. Pass reset=True to clear previous lines."""
    _emit("line", series=series, label=label, title=title,
          xlabel=xlabel, ylabel=ylabel, reset=reset)

def bars(values, labels=None, title=None, highlight=None):
    """Bar chart — used throughout for probability distributions."""
    _emit("bars", values=values, labels=labels, title=title, highlight=highlight)

def scatter(points, labels=None, title=None, colors=None):
    """2-D scatter, for embedding projections."""
    _emit("scatter", points=points, labels=labels, title=title, colors=colors)

def tokens(items, title=None):
    """Render a token strip: list of strings, or (text, id) pairs."""
    _emit("tokens", items=items, title=title)

def table(rows, header=None, title=None):
    """A small table, for when numbers read better than a picture."""
    _emit("table", rows=rows, header=header, title=title)

def text(value, title=None):
    """Monospace text panel."""
    _emit("text", value=str(value), title=title)

def clear():
    """Erase the panel."""
    _emit("clear")

for _f in (heatmap, line, bars, scatter, tokens, table, text, clear):
    setattr(_viz, _f.__name__, _f)

_sys.modules["viz"] = _viz
`;

async function installBridge(py) {
  py.registerJsModule('_viz_js', {
    emit(kind, payloadJson) {
      if (!vizSink) return;
      let payload;
      try {
        payload = JSON.parse(payloadJson);
      } catch (err) {
        console.error('viz payload was not valid JSON', err);
        return;
      }
      try {
        vizSink(kind, payload);
      } catch (err) {
        console.error('viz renderer failed', err);
      }
    },
  });
  await py.runPythonAsync(BRIDGE_PY);
}

/* --- running code --------------------------------------------------------- */

/**
 * Run a snippet.
 *
 * `namespace` lets a chapter keep state across cells (define a helper in one
 * cell, use it in the next) — pass the same object to both.
 */
export async function runPython(code, { onStdout, namespace } = {}) {
  const py = await getPyodide();

  // Pyodide's `batched` writer calls back once per line and does NOT include
  // the trailing newline, so these have to be rejoined with one. Concatenating
  // directly runs every print() together on a single line.
  const lines = [];
  const push = (s) => {
    lines.push(s);
    if (onStdout) onStdout(s);
  };
  py.setStdout({ batched: push });
  py.setStderr({ batched: push });

  try {
    const globals = namespace || py.globals;
    const result = await py.runPythonAsync(code, { globals });
    let repr = '';
    if (result !== undefined && result !== null) {
      // Show the final expression the way a notebook would, then release any
      // proxy so the WebAssembly heap doesn't grow across runs.
      repr = py.globals.get('repr')(result);
      if (result && typeof result.destroy === 'function') result.destroy();
    }
    return { ok: true, stdout: lines.join('\n'), repr };
  } catch (err) {
    return { ok: false, stdout: lines.join('\n'), error: formatPythonError(err) };
  } finally {
    py.setStdout({});
    py.setStderr({});
  }
}

/** Create a namespace a chapter's cells can share. */
export async function makeNamespace(setup = '') {
  const py = await getPyodide();
  const ns = py.globals.get('dict')();
  if (setup) await py.runPythonAsync(setup, { globals: ns });
  return ns;
}

/**
 * Pyodide tracebacks include a lot of internal frames from the loader. Learners
 * only need their own code and the error itself.
 */
function formatPythonError(err) {
  const text = String(err && err.message ? err.message : err);
  const lines = text.split('\n');
  const keep = [];
  let seenUser = false;

  for (const line of lines) {
    if (/File "<exec>"/.test(line) || /File "<string>"/.test(line)) { seenUser = true; keep.push(line); continue; }
    if (/pyodide|_pyodide|importlib|\/lib\/python/.test(line) && !seenUser) continue;
    keep.push(line);
  }
  return keep.join('\n').replace(/File "<exec>", /g, '').replace(/File "<string>", /g, '').trim();
}
