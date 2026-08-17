/* ---------------------------------------------------------------------------
   Drive the whole agent loop headlessly, with real Python.

   The claim chapter 21 makes is strong: the tools are real, the repository is
   real, and the tests genuinely run. That claim is only worth making if it is
   checked, so this runs the entire scripted loop end to end and asserts:

     · the repo starts broken, with exactly the failures the README describes
     · every tool call the agent makes succeeds
     · the edit actually lands, and lands exactly once
     · the tests genuinely pass afterwards
     · the loop terminates on its own
     · the error paths (bad path, ambiguous edit) return usable messages
       rather than throwing

   Run:  node tools/check-agent.mjs
   --------------------------------------------------------------------------- */

import { JSDOM, VirtualConsole } from 'jsdom';
import { loadPyodide } from 'pyodide';

const quiet = new VirtualConsole();
quiet.on('jsdomError', () => {});
const dom = new JSDOM('<!doctype html><body><div id="host"></div>', {
  url: 'http://localhost:5173/', pretendToBeVisual: true, virtualConsole: quiet,
});
const { window } = dom;
globalThis.window = window;
globalThis.document = window.document;
globalThis.location = window.location;
Object.defineProperty(globalThis, 'navigator', { value: window.navigator, configurable: true, writable: true });
globalThis.CustomEvent = window.CustomEvent;
globalThis.Node = window.Node;
globalThis.HTMLElement = window.HTMLElement;
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.matchMedia = globalThis.matchMedia;
globalThis.localStorage = window.localStorage;

let failures = 0;
function report(name, ok, detail) {
  if (!ok) failures++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? '  — ' + detail : ''}`);
  return ok;
}

process.stdout.write('booting Python… ');
const py = await loadPyodide({ stdout: () => {}, stderr: () => {} });
const { adoptPyodide } = await import('../src/core/pyodide.js');
adoptPyodide(py);
console.log('ready.\n');

const { FakeFS } = await import('../src/agent/fakefs.js');
const { makeTools, callTool, TOOL_SCHEMAS } = await import('../src/agent/tools.js');
const { AgentRun } = await import('../src/agent/simulator.js');

/* --- the tools, individually -------------------------------------------------- */

{
  const fs = new FakeFS();
  const tools = makeTools(fs);

  const ls = await callTool(tools, 'list_dir', { path: '.' });
  report('list_dir shows the top level', !ls.is_error && ls.content.includes('src/'), ls.content.replace(/\n/g, ' '));

  const read = await callTool(tools, 'read_file', { path: 'src/cart.py' });
  report('read_file numbers the lines', !read.is_error && /^\s*1\s+"""/.test(read.content));

  const grep = await callTool(tools, 'grep', { pattern: 'discount', glob: '*.py' });
  report('grep finds the discount code', !grep.is_error && grep.content.includes('src/cart.py:'));

  // Error paths must be legible, not thrown.
  const missing = await callTool(tools, 'read_file', { path: 'src/nope.py' });
  report('missing file returns an error, not a crash', missing.is_error && /No such file/.test(missing.content));

  const noMatch = await callTool(tools, 'edit_file', {
    path: 'src/cart.py', old_text: 'this text is not present', new_text: 'x',
  });
  report('edit with no match is rejected', noMatch.is_error && /not found/.test(noMatch.content));

  const ambiguous = await callTool(tools, 'edit_file', {
    path: 'src/cart.py', old_text: 'self', new_text: 'x',
  });
  report('ambiguous edit is rejected', ambiguous.is_error && /appears \d+ times/.test(ambiguous.content));
  report('a rejected edit changes nothing', fs.read('src/cart.py').includes('self.items'));

  const unknown = await callTool(tools, 'no_such_tool', {});
  report('unknown tool returns an error naming the real ones',
    unknown.is_error && unknown.content.includes('read_file'));
}

/* --- the repo really is broken to start with ---------------------------------- */

let before;
{
  const fs = new FakeFS();
  const tools = makeTools(fs);
  before = await callTool(tools, 'run_tests', {});
  report('tests run at all', !before.is_error, before.content.split('\n').pop());
  report('the repo starts with exactly 2 failures', /2 passed, 2 failed/.test(before.content),
    before.content.split('\n').pop());
  report('the failing tests are the discount ones',
    /FAIL\s+test_total_with_discount/.test(before.content)
    && /FAIL\s+test_full_discount_is_free/.test(before.content));
}

/* --- the whole loop ------------------------------------------------------------ */

{
  const run = new AgentRun();
  const steps = [];
  let guardRan = false;

  while (!run.done && steps.length < 25) {
    // eslint-disable-next-line no-await-in-loop
    const res = await run.step();
    steps.push(res);
    if (res.passedGuard !== null && res.passedGuard !== undefined) {
      guardRan = true;
      report('the final test run genuinely passes', res.passedGuard === true);
    }
  }

  report('the loop terminates on its own', run.done, `${steps.length} steps`);
  report('the guard on the last test run was evaluated', guardRan);

  const errors = run.messages.flatMap((m) =>
    (m.content || []).filter((b) => b.type === 'tool_result' && b.is_error));
  report('no tool call errored during the run', errors.length === 0,
    errors.map((e) => String(e.content).slice(0, 60)).join(' | '));

  // Every tool_use must be answered by exactly one matching tool_result.
  const uses = run.messages.flatMap((m) => (m.content || []).filter((b) => b.type === 'tool_use'));
  const results = run.messages.flatMap((m) => (m.content || []).filter((b) => b.type === 'tool_result'));
  const idsMatch = uses.length === results.length
    && uses.every((u, i) => results[i].tool_use_id === u.id);
  report('every tool_use has exactly one matching tool_result', idsMatch,
    `${uses.length} uses, ${results.length} results`);

  // The API rejects a conversation where those do not pair up, so this is the
  // protocol invariant the chapter is teaching. Worth asserting.
  report('the transcript alternates assistant / user correctly',
    run.messages.every((m, i) => (i % 2 === 0 ? m.role === 'user' : m.role === 'assistant')),
    run.messages.map((m) => m.role[0]).join(''));

  const src = run.fs.read('src/cart.py');
  report('the fix landed in the source', src.includes('subtotal * (1 - percent_off / 100)'));
  report('the old buggy line is gone', !src.includes('return subtotal * (percent_off / 100)'));
  report('exactly one file was changed', run.fs.diff().length === 1,
    run.fs.diff().map((d) => d.path).join(', '));

  const after = await callTool(makeTools(run.fs), 'run_tests', {});
  report('all four tests pass afterwards', /4 passed, 0 failed/.test(after.content),
    after.content.split('\n').pop());

  const last = run.messages[run.messages.length - 1];
  report('it ends with a plain text answer, no tool_use',
    last.role === 'assistant' && last.content.every((b) => b.type === 'text'));

  report('context grew as the transcript grew', run.contextChars > 1500,
    `${run.contextChars} chars`);

  // Reset must genuinely restore the broken state, or the demo only works once.
  run.reset();
  report('reset restores the bug', run.fs.read('src/cart.py').includes('return subtotal * (percent_off / 100)'));
  report('reset clears the transcript', run.messages.length === 1);
}

/* --- the schemas ---------------------------------------------------------------- */

{
  const names = new Set();
  for (const t of TOOL_SCHEMAS) {
    const okShape = t.name && t.description && t.input_schema?.type === 'object';
    report(`schema "${t.name}" is well-formed`, !!okShape);
    for (const req of t.input_schema.required || []) {
      report(`schema "${t.name}" documents its required param "${req}"`,
        !!t.input_schema.properties?.[req]?.description);
    }
    names.add(t.name);
  }
  const impl = Object.keys(makeTools(new FakeFS()));
  report('every schema has an implementation', impl.every((n) => names.has(n)) && impl.length === names.size,
    `schemas: ${[...names].join(',')} | impl: ${impl.join(',')}`);
}

console.log(failures === 0
  ? '\nThe agent harness behaves.'
  : `\n${failures} agent check(s) failed.`);
process.exit(failures ? 1 : 0);
