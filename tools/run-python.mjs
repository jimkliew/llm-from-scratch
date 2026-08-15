/* Run a single .py file in the same Pyodide the site uses, and print its
   output. Handy when you want to see what a code cell actually produces.

   Usage:  node tools/run-python.mjs path/to/snippet.py           */

import { loadPyodide } from 'pyodide';
const py = await loadPyodide({stdout:()=>{},stderr:()=>{}});
const out=[];
py.setStdout({batched:s=>out.push(s)});
const code = process.argv[2];
await py.runPythonAsync(await (await import('fs/promises')).readFile(code,'utf8'));
console.log(out.join('\n'));
