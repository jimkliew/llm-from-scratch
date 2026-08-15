/* ---------------------------------------------------------------------------
   Copy the Pyodide runtime out of node_modules and into public/, so the built
   site serves Python from its own origin.

   Why bother, when there is a perfectly good CDN?

     · Version drift. Pyodide's npm versions now track CPython (314.x), not the
       old 0.2x scheme. A semver range pinned to the old scheme resolves to a
       stale release whose package wheels 404 at runtime — which is exactly the
       bug this replaced.
     · Offline. `npm run dev` on a plane should still run Python.
     · Self-contained. The whole point of the site is that it is one directory
       you can host anywhere.

   The copy is gitignored: `npm install` fetches Pyodide, this script stages it.

   Run:  node tools/copy-pyodide.mjs
   --------------------------------------------------------------------------- */

import { readdir, mkdir, copyFile, stat, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, '..');
const dest = join(root, 'public', 'pyodide');

const require = createRequire(import.meta.url);

let src;
try {
  src = dirname(require.resolve('pyodide/package.json'));
} catch {
  console.error(
    'Could not find the pyodide package. Run `npm install` first.\n' +
    'The site will fall back to a CDN, but self-hosting is preferred.'
  );
  process.exit(1);
}

// Source maps, TypeScript definitions and the bundled REPL pages are all dead
// weight in a deployment — everything else Pyodide might fetch at runtime stays.
const SKIP = /\.(map|d\.ts)$|^console.*\.html$/;

const version = require(join(src, 'package.json')).version;

await mkdir(dest, { recursive: true });

let copied = 0;
let bytes = 0;
for (const name of await readdir(src)) {
  if (SKIP.test(name)) continue;
  const from = join(src, name);
  if (!(await stat(from)).isFile()) continue;
  await copyFile(from, join(dest, name));
  copied++;
  bytes += (await stat(from)).size;
}

// A stamp the app can fetch to confirm which build it is serving, and which
// this script staged.
await writeFile(
  join(dest, 'staged.json'),
  JSON.stringify({ version, files: copied, stagedAt: null }, null, 2) + '\n'
);

const mb = (bytes / 1024 / 1024).toFixed(1);
console.log(`pyodide ${version}: staged ${copied} files (${mb} MB) -> public/pyodide/`);

if (!existsSync(join(dest, 'pyodide.mjs'))) {
  console.error('pyodide.mjs missing after copy — something is wrong with the package.');
  process.exit(1);
}
