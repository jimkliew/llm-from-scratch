/* Run a .py file in the same Pyodide the site uses and print its output,
   exactly as a code cell would render it.

   Handy when you want to see what a cell actually produces rather than only
   whether it throws.

   Usage:  node tools/run-python.mjs path/to/snippet.py                       */

import { readFile } from 'node:fs/promises';
import { loadPyodide } from 'pyodide';

const file = process.argv[2];
if (!file) {
  console.error('usage: node tools/run-python.mjs <file.py>');
  process.exit(2);
}

let source;
try {
  source = await readFile(file, 'utf8');
} catch (err) {
  console.error(`cannot read ${file}: ${err.message}`);
  process.exit(2);
}

const lines = [];

const py = await loadPyodide({ stdout: () => {}, stderr: () => {} });
await py.loadPackage('numpy');

// A no-op viz bridge, so cells that draw don't blow up here.
py.registerJsModule('_viz_js', {
  emit(kind) { lines.push(`[viz: ${kind}]`); },
});
const { BRIDGE_PY } = await import('../src/core/pyodide.js');
await py.runPythonAsync(BRIDGE_PY);

// Pyodide's batched writer omits the trailing newline, so rejoin with one —
// the same rule the site's runtime uses.
py.setStdout({ batched: (s) => lines.push(s) });
py.setStderr({ batched: (s) => lines.push(s) });

try {
  await py.runPythonAsync(source);
  console.log(lines.join('\n'));
} catch (err) {
  console.log(lines.join('\n'));
  console.error('\n--- raised ---');
  console.error(String(err.message || err).split('\n').slice(-8).join('\n'));
  process.exit(1);
}
