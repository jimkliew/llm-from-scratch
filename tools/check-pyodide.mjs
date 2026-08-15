/* Verify the staged Pyodide runtime is actually complete and self-consistent.

   The failure this guards against is nasty and silent: the loader downloads
   fine, then loadPackage('numpy') 404s because the lock file names a wheel the
   host doesn't serve. Everything looks healthy until a learner clicks Run.

   Usage:  node tools/check-pyodide.mjs [base-url]        default: dev server  */

const base = (process.argv[2] || 'http://localhost:5173/pyodide/').replace(/\/?$/, '/');

async function head(url) {
  try {
    const r = await fetch(url, { method: 'GET', headers: { Range: 'bytes=0-0' } });
    return r.status;
  } catch (err) {
    return `unreachable (${err.message})`;
  }
}

const CORE = ['pyodide.mjs', 'pyodide.asm.mjs', 'pyodide.asm.wasm', 'python_stdlib.zip', 'pyodide-lock.json'];
let bad = 0;

for (const f of CORE) {
  const s = await head(base + f);
  const ok = s === 200 || s === 206;
  if (!ok) bad++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${f}  ${s}`);
}

// The packages the site actually asks for, resolved through the lock file.
const WANTED = ['numpy'];
try {
  const lock = await (await fetch(base + 'pyodide-lock.json')).json();
  console.log(`\n  lock file version: ${lock.info?.version ?? '?'}`);

  const seen = new Set();
  const queue = [...WANTED];
  while (queue.length) {
    const name = queue.shift();
    if (seen.has(name)) continue;
    seen.add(name);
    const pkg = lock.packages?.[name];
    if (!pkg) { console.log(`  FAIL ${name} is not in the lock file`); bad++; continue; }
    const s = await head(base + (pkg.file_name.startsWith('http') ? '' : '') + pkg.file_name);
    const ok = s === 200 || s === 206;
    if (!ok) bad++;
    console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name} -> ${pkg.file_name}  ${s}`);
    for (const dep of pkg.depends || []) queue.push(dep);
  }
} catch (err) {
  console.log(`  FAIL could not read the lock file: ${err.message}`);
  bad++;
}

console.log(bad === 0
  ? `\nPyodide is complete at ${base}`
  : `\n${bad} problem(s) — clicking Run would fail.`);
process.exit(bad ? 1 : 0);
