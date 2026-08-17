/* ---------------------------------------------------------------------------
   The agent loop.

   This is the whole harness, and it is smaller than people expect:

       messages = [user request]
       loop:
           reply = model(messages, tools)
           append reply to messages
           if reply.stop_reason != "tool_use": stop
           for each tool_use block in reply:
               result = run that tool
               append a tool_result block to messages

   That is it. Everything else an agent framework offers — retries, budgets,
   permissions, compaction, subagents — is scaffolding around this loop.

   Here the `model` is scripted, so the demonstration is deterministic, free,
   and works forever with no key. The TOOLS are real (tools.js), so the results
   flowing back are genuinely computed from the repository's current state. If
   the learner edits the file by hand first, the agent sees that.
   --------------------------------------------------------------------------- */

import { FakeFS } from './fakefs.js';
import { makeTools, callTool, TOOL_SCHEMAS } from './tools.js';

export const SYSTEM_PROMPT =
  'You are a coding assistant working in a small Python repository. ' +
  'Investigate before you edit: read the failing test and the code it exercises, ' +
  'so you fix the cause rather than the symptom. ' +
  'Make the smallest change that fixes the bug, then run the tests again to confirm.';

export const USER_REQUEST =
  'Two tests are failing in this repo. Find out why and fix it.';

/*
 * The scripted decisions.
 *
 * Each entry is one assistant turn: what it says, and which tool it calls.
 * `guard` lets a turn adapt to what actually happened — the final turn checks
 * the real test output rather than assuming success.
 */
const SCRIPT = [
  {
    text:
      "I'll start by looking at the repository layout, so I know what I'm working with.",
    tool: { name: 'list_dir', input: { path: '.' } },
    teach:
      'Orientation first. The model has been told nothing about this repo — not ' +
      'even that it is Python. Its first move is always to find out where it is.',
  },
  {
    text:
      "Now let me run the tests. The failure message will tell me what's actually wrong, " +
      "which is a much better starting point than guessing from the source.",
    tool: { name: 'run_tests', input: {} },
    teach:
      'Reproduce before you diagnose. This is real execution: the two failures below ' +
      'are produced by actually running the code that is in the editor right now.',
  },
  {
    text:
      'Both failures are about discounts, and both are off in the same direction — the ' +
      "total came back as the discount amount instead of the reduced price. Let me read the test " +
      'to see exactly what is expected.',
    tool: { name: 'read_file', input: { path: 'tests/test_cart.py' } },
    teach:
      'Note what it did NOT do: jump straight to editing. It is building a case. The ' +
      'test file is the specification — it states what the right answer is.',
  },
  {
    text:
      "The tests are unambiguous: 20% off 100.00 should be 80.00, and 100% off should be 0.00. " +
      "Let me find where the discount is calculated.",
    tool: { name: 'grep', input: { pattern: 'discount', glob: '*.py' } },
    teach:
      'grep instead of reading every file. On a repo of four files this hardly matters; ' +
      'on a repo of forty thousand it is the difference between working and not.',
  },
  {
    text: 'Found it. Let me read the implementation.',
    tool: { name: 'read_file', input: { path: 'src/cart.py' } },
    teach:
      'It reads the file before editing it. It has to: the edit tool requires an exact ' +
      'string match, so it needs the precise text including indentation.',
  },
  {
    text:
      'There it is. `apply_discount` returns `subtotal * (percent_off / 100)` — that is the ' +
      'discount *amount*, not the price after the discount. For 20% off 100.00 it returns ' +
      '20.00 instead of 80.00. The fix is to subtract that fraction from 1.',
    tool: {
      name: 'edit_file',
      input: {
        path: 'src/cart.py',
        old_text: '        return subtotal * (percent_off / 100)',
        new_text: '        return subtotal * (1 - percent_off / 100)',
      },
    },
    teach:
      'One line. The diagnosis took five tool calls and the fix took one — which is the ' +
      'usual ratio, and the reason "just let it write code" misses the point of an agent.',
  },
  {
    text: 'Now let me confirm the fix by running the tests again.',
    tool: { name: 'run_tests', input: {} },
    teach:
      'Never trust an edit you have not verified. The agent cannot see the file after ' +
      'writing it — running the tests is how it closes the loop.',
    guard: (result) => /0 failed/.test(result.content),
  },
];

const FINAL_OK =
  'All four tests pass. The bug was in `Cart.apply_discount` in `src/cart.py`: it returned ' +
  'the discount amount rather than the discounted total, so a 20% discount charged 20% of ' +
  'the price instead of 80% of it. Changing `percent_off / 100` to `1 - percent_off / 100` ' +
  'fixes both failing tests, and the 100%-off case now correctly comes to 0.00.';

const FINAL_BAD =
  'The tests are still failing after my edit. The source no longer matches what I expected — ' +
  'if you changed `src/cart.py` by hand, my one-line fix may have been applied on top of a ' +
  'different version. I would re-read the file and start again from the failure output.';

/**
 * Drive the loop one step at a time.
 *
 * Each `step()` advances exactly one assistant turn plus its tool result, so
 * the UI can pause between them and let the learner inspect every frame.
 */
export class AgentRun {
  constructor({ fs = new FakeFS(), onChange = null } = {}) {
    this.fs = fs;
    this.tools = makeTools(this.fs);
    this.onChange = onChange;
    this.reset();
  }

  reset() {
    this.fs.reset();
    this.messages = [{ role: 'user', content: [{ type: 'text', text: USER_REQUEST }] }];
    this.turn = 0;
    this.done = false;
    this.pendingTeach = null;
    this.onChange?.(this);
  }

  get finished() { return this.done; }

  /** Total characters in the transcript — a stand-in for context growth. */
  get contextChars() {
    return JSON.stringify(this.messages).length + SYSTEM_PROMPT.length
      + JSON.stringify(TOOL_SCHEMAS).length;
  }

  /**
   * Advance one turn. Returns { assistant, toolResult, teach, done }.
   */
  async step() {
    if (this.done) return { done: true };

    if (this.turn >= SCRIPT.length) {
      // No tool call this time: the model just answers, and the loop exits.
      const lastResult = this.lastToolResultText();
      const good = /0 failed/.test(lastResult || '');
      const msg = { role: 'assistant', content: [{ type: 'text', text: good ? FINAL_OK : FINAL_BAD }] };
      this.messages.push(msg);
      this.done = true;
      this.onChange?.(this);
      return {
        assistant: msg,
        toolResult: null,
        done: true,
        teach:
          'The reply contains no tool_use block, so stop_reason is "end_turn" and the ' +
          'loop ends. That is the only termination condition — the harness does not ' +
          'decide the agent is finished; the model does, by not asking for anything else.',
      };
    }

    const spec = SCRIPT[this.turn];
    const id = `toolu_${String(this.turn + 1).padStart(2, '0')}`;

    const assistant = {
      role: 'assistant',
      content: [
        { type: 'text', text: spec.text },
        { type: 'tool_use', id, name: spec.tool.name, input: spec.tool.input },
      ],
    };
    this.messages.push(assistant);

    // Really execute it.
    const result = await callTool(this.tools, spec.tool.name, spec.tool.input);

    const toolResult = {
      role: 'user',
      content: [{
        type: 'tool_result',
        tool_use_id: id,
        content: result.content,
        ...(result.is_error ? { is_error: true } : {}),
      }],
    };
    this.messages.push(toolResult);

    this.turn++;
    this.onChange?.(this);

    return {
      assistant,
      toolResult,
      teach: spec.teach,
      passedGuard: spec.guard ? spec.guard(result) : null,
      done: false,
    };
  }

  lastToolResultText() {
    for (let i = this.messages.length - 1; i >= 0; i--) {
      const block = this.messages[i].content?.[0];
      if (block?.type === 'tool_result') return String(block.content);
    }
    return null;
  }

  /** Steps remaining, for progress display. */
  get remaining() { return Math.max(0, SCRIPT.length + 1 - this.turn - (this.done ? 1 : 0)); }
  get totalSteps() { return SCRIPT.length + 1; }
}

export { TOOL_SCHEMAS };
