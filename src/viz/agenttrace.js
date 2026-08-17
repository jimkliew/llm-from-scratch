/* ---------------------------------------------------------------------------
   Rendering the agent loop so every frame can be inspected.

     messageFrames   the conversation as typed blocks, each one expandable to
                     the exact JSON that went over the wire. The point is that
                     there is no hidden layer: what you see IS the request.

     agentTrace      the stepper — transcript, live file tree, context meter,
                     and a note explaining what the agent just did and why.

   Nothing here is pre-recorded. The tool results shown are produced by running
   the tools against the filesystem in its current state.
   --------------------------------------------------------------------------- */

import { el, svg, token, fmt, onThemeChange } from '../core/dom.js';

/* --- message frames ---------------------------------------------------------- */

const ROLE_STYLE = {
  system: { label: 'system', cls: 'frame-system' },
  user: { label: 'user', cls: 'frame-user' },
  assistant: { label: 'assistant', cls: 'frame-assistant' },
};

const BLOCK_LABEL = {
  text: 'text',
  tool_use: 'tool_use',
  tool_result: 'tool_result',
};

/**
 * Render one message as an inspectable frame.
 *
 * `showJson` controls whether the raw JSON is open by default; the toggle is
 * always available, because the whole lesson of this chapter is that the
 * pretty rendering and the JSON are the same thing.
 */
export function messageFrame(msg, { showJson = false, index = null } = {}) {
  const style = ROLE_STYLE[msg.role] || ROLE_STYLE.user;
  const blocks = Array.isArray(msg.content)
    ? msg.content
    : [{ type: 'text', text: String(msg.content) }];

  // A user message carrying a tool_result is not really "the user" — it is the
  // harness reporting back. Saying so removes a genuine source of confusion.
  const isToolReturn = msg.role === 'user' && blocks.some((b) => b.type === 'tool_result');
  const roleText = isToolReturn ? 'user  (the harness, returning a tool result)' : style.label;

  const body = el('div', { class: 'frame-body' });

  for (const b of blocks) {
    if (b.type === 'text') {
      body.append(el('div', { class: 'frame-text' }, b.text));
    } else if (b.type === 'tool_use') {
      body.append(el('div', { class: 'frame-tool' },
        el('div', { class: 'frame-tool-head' },
          el('span', { class: 'frame-chip chip-use' }, 'tool_use'),
          el('code', {}, b.name)),
        el('pre', { class: 'frame-pre' }, JSON.stringify(b.input, null, 2))));
    } else if (b.type === 'tool_result') {
      body.append(el('div', { class: `frame-tool ${b.is_error ? 'is-error' : ''}` },
        el('div', { class: 'frame-tool-head' },
          el('span', { class: `frame-chip ${b.is_error ? 'chip-err' : 'chip-res'}` },
            b.is_error ? 'tool_result · error' : 'tool_result'),
          el('code', { class: 'frame-id' }, b.tool_use_id)),
        el('pre', { class: 'frame-pre' }, String(b.content))));
    }
  }

  const json = el('pre', { class: 'frame-json', hidden: showJson ? null : 'hidden' },
    JSON.stringify(msg, null, 2));

  const toggle = el('button', {
    class: 'frame-json-toggle',
    type: 'button',
    'aria-expanded': String(showJson),
    onclick: () => {
      const open = json.hasAttribute('hidden');
      if (open) json.removeAttribute('hidden'); else json.setAttribute('hidden', '');
      toggle.setAttribute('aria-expanded', String(open));
      toggle.textContent = open ? 'hide raw JSON' : 'show raw JSON';
    },
  }, showJson ? 'hide raw JSON' : 'show raw JSON');

  return el('div', { class: `frame ${style.cls}` },
    el('div', { class: 'frame-head' },
      el('span', { class: 'frame-role' }, roleText),
      index !== null ? el('span', { class: 'frame-index' }, `#${index}`) : '',
      toggle),
    body,
    json);
}

/** The full transcript, plus the system prompt and tools that precede it. */
export function messageFrames(container, { system, tools, messages, showJson = false }) {
  container.replaceChildren();

  if (system) {
    container.append(messageFrame(
      { role: 'system', content: [{ type: 'text', text: system }] },
      { showJson },
    ));
  }
  if (tools) {
    const json = el('pre', { class: 'frame-json' }, JSON.stringify(tools, null, 2));
    container.append(el('div', { class: 'frame frame-tools' },
      el('div', { class: 'frame-head' },
        el('span', { class: 'frame-role' }, `tools  (${tools.length} definitions)`),
        el('span', { class: 'frame-index' }, 'sent with every request')),
      json));
  }
  messages.forEach((m, i) => container.append(messageFrame(m, { showJson, index: i + 1 })));
}

/* --- the file tree ------------------------------------------------------------ */

/** The repository as it stands, marking anything the agent has changed. */
export function fileTree(container, fs, { onSelect = null, selected = null } = {}) {
  container.replaceChildren();
  const changed = new Set(fs.diff().map((d) => d.path));

  const list = el('div', { class: 'filetree' });
  for (const path of fs.paths()) {
    const isChanged = changed.has(path);
    const row = el('button', {
      type: 'button',
      class: `filetree-row${path === selected ? ' is-selected' : ''}${isChanged ? ' is-changed' : ''}`,
      onclick: () => onSelect?.(path),
    },
      el('span', { class: 'filetree-name' }, path),
      isChanged ? el('span', { class: 'filetree-badge' }, 'edited') : '');
    list.append(row);
  }
  container.append(list);
}

/* --- the context meter -------------------------------------------------------- */

/**
 * How full the context window is.
 *
 * Scaled against a deliberately small window so the bar actually moves — a real
 * 200k window would sit at 1% for this whole demonstration and teach nothing.
 * The label states the real numbers so the scaling is not misleading.
 */
export function contextMeter(container, { chars, limit = 8000, label = null } = {}) {
  container.replaceChildren();
  const tokens = Math.round(chars / 3.6);   // rough English average
  const frac = Math.min(1, tokens / limit);

  const bar = el('div', { class: 'ctxmeter' },
    el('div', {
      class: `ctxmeter-fill${frac > 0.8 ? ' is-hot' : ''}`,
      style: `width:${(frac * 100).toFixed(1)}%`,
    }));

  container.append(
    el('div', { class: 'ctxmeter-label' },
      el('span', {}, label || 'context used'),
      el('strong', {}, `~${tokens.toLocaleString()} tokens`)),
    bar,
    el('div', { class: 'fig-hint' },
      `against a ${limit.toLocaleString()}-token window. A real model today has 200,000 ` +
      `to 1,000,000 — this one is small so the bar visibly moves.`),
  );
}

/* --- the stepper --------------------------------------------------------------- */

/**
 * The whole chapter-21 widget: step the loop, watch the repo change.
 */
export function agentTrace(container, { run, onFinish = null } = {}) {
  container.replaceChildren();

  const teach = el('div', { class: 'agent-teach' });
  const transcript = el('div', { class: 'agent-transcript' });
  const treeHost = el('div');
  const meterHost = el('div');
  const fileView = el('pre', { class: 'frame-pre agent-fileview' });
  let selected = 'src/cart.py';
  let showJson = false;

  const stepBtn = el('button', { class: 'btn btn-primary', type: 'button' }, 'Step ▶');
  const runBtn = el('button', { class: 'btn', type: 'button' }, 'Run to end');
  const resetBtn = el('button', { class: 'btn', type: 'button' }, 'Reset');
  const jsonBtn = el('button', { class: 'btn', type: 'button' }, 'Show all raw JSON');
  const progress = el('span', { class: 'fig-hint' });

  const controls = el('div', { class: 'control-row' },
    stepBtn, runBtn, resetBtn, jsonBtn, progress);

  container.append(
    controls,
    teach,
    el('div', { class: 'agent-grid' },
      el('div', { class: 'agent-col-main' },
        el('h4', { class: 'agent-h' }, 'The conversation'),
        transcript),
      el('div', { class: 'agent-col-side' },
        el('h4', { class: 'agent-h' }, 'The repository'),
        treeHost,
        fileView,
        el('h4', { class: 'agent-h' }, 'Context'),
        meterHost)),
  );

  function refresh() {
    messageFrames(transcript, {
      system: null,
      tools: null,
      messages: run.messages,
      showJson,
    });
    fileTree(treeHost, run.fs, {
      selected,
      onSelect: (p) => { selected = p; refresh(); },
    });
    try {
      fileView.textContent = run.fs.read(selected);
    } catch {
      fileView.textContent = '(select a file)';
    }
    contextMeter(meterHost, { chars: run.contextChars });

    const at = Math.min(run.turn + (run.done ? 1 : 0), run.totalSteps);
    progress.textContent = run.done
      ? `finished — ${at} of ${run.totalSteps} turns`
      : `turn ${at} of ${run.totalSteps}`;
    stepBtn.disabled = run.done;
    runBtn.disabled = run.done;

    // Keep the newest frame in view; the transcript grows past the fold fast.
    transcript.scrollTop = transcript.scrollHeight;
  }

  async function doStep() {
    stepBtn.disabled = true;
    runBtn.disabled = true;
    const res = await run.step();
    if (res.teach) {
      teach.replaceChildren(
        el('span', { class: 'agent-teach-tag' }, res.done ? 'the loop ends' : 'what just happened'),
        el('span', {}, res.teach),
      );
    }
    refresh();
    if (res.done) onFinish?.(run);
    return res;
  }

  stepBtn.onclick = () => { doStep(); };
  resetBtn.onclick = () => {
    run.reset();
    teach.replaceChildren();
    refresh();
  };
  jsonBtn.onclick = () => {
    showJson = !showJson;
    jsonBtn.textContent = showJson ? 'Hide all raw JSON' : 'Show all raw JSON';
    refresh();
  };
  runBtn.onclick = async () => {
    while (!run.done) {
      // eslint-disable-next-line no-await-in-loop
      await doStep();
      // eslint-disable-next-line no-await-in-loop
      await new Promise((r) => setTimeout(r, 550));
    }
  };

  refresh();
  return { refresh, get run() { return run; } };
}
