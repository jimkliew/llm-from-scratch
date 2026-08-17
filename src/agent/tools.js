/* ---------------------------------------------------------------------------
   The tools an agent is given, as schema + implementation.

   Two things matter here pedagogically:

   1. The SCHEMA is the entire interface. The model never sees this code — it
      sees the JSON below and nothing else. Every bit of a tool's usability
      lives in its name, its description, and its parameter descriptions. That
      is why chapter 21 lets the learner edit a description and watch behaviour
      change.

   2. The IMPLEMENTATIONS are real. read_file really reads, edit really edits,
      grep really searches, and run_tests really executes Python. Only the
      model's decisions are scripted.
   --------------------------------------------------------------------------- */

import { FsError } from './fakefs.js';
import { getPyodide } from '../core/pyodide.js';

/**
 * Tool definitions in the exact shape the Anthropic Messages API expects:
 * `{ name, description, input_schema }`. Shown verbatim to the learner.
 */
export const TOOL_SCHEMAS = [
  {
    name: 'list_dir',
    description:
      'List the files and subdirectories at a path in the repository. ' +
      'Use this first to find your way around. Directories end with a slash.',
    input_schema: {
      type: 'object',
      properties: {
        path: {
          type: 'string',
          description: 'Directory to list, relative to the repository root. Use "." for the root.',
        },
      },
      required: ['path'],
    },
  },
  {
    name: 'read_file',
    description:
      'Read the full contents of a file. Returns the text with line numbers, ' +
      'so you can refer to specific lines when editing.',
    input_schema: {
      type: 'object',
      properties: {
        path: {
          type: 'string',
          description: 'File path relative to the repository root, e.g. "src/cart.py".',
        },
      },
      required: ['path'],
    },
  },
  {
    name: 'grep',
    description:
      'Search every file in the repository for a string. Returns matching ' +
      'lines as path:line:text. Much faster than reading files one by one when ' +
      'you are looking for where something is defined or used.',
    input_schema: {
      type: 'object',
      properties: {
        pattern: { type: 'string', description: 'The text to search for.' },
        glob: {
          type: 'string',
          description: 'Optional filter, e.g. "*.py" to search only Python files.',
        },
      },
      required: ['pattern'],
    },
  },
  {
    name: 'edit_file',
    description:
      'Replace an exact string in a file with new text. The old_text must ' +
      'appear EXACTLY once in the file — if it appears zero times or more than ' +
      'once the edit is rejected, so include enough surrounding context to be ' +
      'unambiguous.',
    input_schema: {
      type: 'object',
      properties: {
        path: { type: 'string', description: 'File to edit.' },
        old_text: { type: 'string', description: 'The exact text to replace.' },
        new_text: { type: 'string', description: 'What to replace it with.' },
      },
      required: ['path', 'old_text', 'new_text'],
    },
  },
  {
    name: 'run_tests',
    description:
      'Run the test suite and return which tests passed and failed, with the ' +
      'assertion error for each failure. Run this before you start, to see the ' +
      'problem, and after every edit, to check you fixed it.',
    input_schema: { type: 'object', properties: {}, required: [] },
  },
];

/* --- implementations ---------------------------------------------------------- */

/**
 * Build the executable tool set over a given filesystem.
 * Each returns { content, is_error } — the same shape a tool_result block has.
 */
export function makeTools(fs) {
  return {
    list_dir({ path = '.' }) {
      const entries = fs.list(path);
      if (!entries.length) return ok('(empty directory)');
      return ok(entries.join('\n'));
    },

    read_file({ path }) {
      const text = fs.read(path);
      const width = String(text.split('\n').length).length;
      return ok(
        text.split('\n')
          .map((l, i) => `${String(i + 1).padStart(width, ' ')}  ${l}`)
          .join('\n'),
      );
    },

    grep({ pattern, glob = null }) {
      const hits = fs.grep(pattern, { glob });
      if (!hits.length) return ok(`No matches for "${pattern}".`);
      return ok(hits.map((h) => `${h.path}:${h.line}: ${h.text.trim()}`).join('\n'));
    },

    edit_file({ path, old_text, new_text }) {
      const text = fs.read(path);
      const count = occurrences(text, old_text);

      // The uniqueness rule is the whole safety story for a blind edit: an
      // agent that cannot see the file after editing must be certain it changed
      // the one place it meant to.
      if (count === 0) {
        return err(
          `old_text was not found in ${path}. Nothing was changed.\n` +
          'Read the file again — whitespace and indentation must match exactly.',
        );
      }
      if (count > 1) {
        return err(
          `old_text appears ${count} times in ${path}, so the edit is ambiguous. ` +
          'Nothing was changed. Include more surrounding lines to make it unique.',
        );
      }

      fs.write(path, text.replace(old_text, new_text));
      return ok(`Edited ${path}. 1 replacement made.`);
    },

    async run_tests() {
      return runTests(fs);
    },
  };
}

const ok = (content) => ({ content, is_error: false });
const err = (content) => ({ content, is_error: true });

function occurrences(haystack, needle) {
  if (!needle) return 0;
  let n = 0;
  let i = haystack.indexOf(needle);
  while (i !== -1) {
    n++;
    i = haystack.indexOf(needle, i + needle.length);
  }
  return n;
}

/* --- the test runner ---------------------------------------------------------- */

/*
 * A tiny pytest stand-in, executed in real Python.
 *
 * The repository's Python files are written into Pyodide's filesystem and the
 * tests are actually run, so the pass/fail the learner sees is a genuine
 * consequence of whatever the code currently says. Rewrite the file by hand in
 * the editor and the result changes accordingly.
 */
const RUNNER_PY = `
import sys, os, io, traceback, importlib, types

def _run(files):
    root = "/agentrepo"
    # Rebuild from scratch each run so a deleted or renamed file cannot linger.
    if os.path.isdir(root):
        for dirpath, _dirs, names in os.walk(root, topdown=False):
            for n in names:
                os.remove(os.path.join(dirpath, n))
    for path, text in files.items():
        full = os.path.join(root, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w") as fh:
            fh.write(text)

    for p in (os.path.join(root, "src"), os.path.join(root, "tests")):
        if p not in sys.path:
            sys.path.insert(0, p)

    # Drop cached modules so an edit to cart.py is actually picked up.
    for name in list(sys.modules):
        if name in ("cart", "test_cart"):
            del sys.modules[name]

    results = []
    try:
        mod = importlib.import_module("test_cart")
    except Exception:
        return {"ok": False, "output": "Could not import the tests:\\n" + traceback.format_exc()}

    names = sorted(n for n in dir(mod) if n.startswith("test_"))
    passed = failed = 0
    for name in names:
        fn = getattr(mod, name)
        try:
            fn()
            results.append("PASS  " + name)
            passed += 1
        except AssertionError as e:
            tb = traceback.extract_tb(sys.exc_info()[2])
            line = tb[-1].line if tb else ""
            results.append("FAIL  " + name + "\\n        " + line.strip() +
                           ("\\n        AssertionError: " + str(e) if str(e) else ""))
            failed += 1
        except Exception as e:
            results.append("ERROR " + name + "\\n        " +
                           type(e).__name__ + ": " + str(e))
            failed += 1

    summary = "%d passed, %d failed" % (passed, failed)
    return {"ok": failed == 0, "output": "\\n".join(results) + "\\n\\n" + summary,
            "passed": passed, "failed": failed}
`;

async function runTests(fs) {
  let py;
  try {
    py = await getPyodide();
  } catch {
    return err(
      'The Python runtime could not be loaded, so the tests could not be run.\n' +
      'Everything else in this chapter still works — the other tools do not need Python.',
    );
  }

  const pyFiles = {};
  for (const path of fs.paths()) {
    if (path.endsWith('.py')) pyFiles[path] = fs.read(path);
  }

  try {
    py.runPython(RUNNER_PY);
    const runner = py.globals.get('_run');
    const arg = py.toPy(pyFiles);
    const res = runner(arg);
    const out = res.toJs ? res.toJs({ dict_converter: Object.fromEntries }) : res;
    arg.destroy?.();
    res.destroy?.();
    runner.destroy?.();
    // A failing test suite is a normal, informative result — not a tool error.
    return { content: out.output, is_error: false, meta: { ok: out.ok } };
  } catch (e) {
    return err(`The test runner itself crashed:\n${e.message}`);
  }
}

/** Dispatch a tool call, turning any throw into a tool_result the model can read. */
export async function callTool(tools, name, input) {
  const fn = tools[name];
  if (!fn) {
    return err(
      `Unknown tool "${name}". Available tools: ${Object.keys(tools).join(', ')}.`,
    );
  }
  try {
    return await fn(input || {});
  } catch (e) {
    // An agent recovers from a legible error and stalls on a stack trace.
    if (e instanceof FsError) return err(e.message);
    return err(`${e.name}: ${e.message}`);
  }
}
