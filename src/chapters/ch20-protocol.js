/* Chapter 20 — The message protocol.

   The first chapter of Part V, and the one that dissolves the most confusion.
   Almost everyone arrives believing an LLM "has a conversation" and "uses
   tools". Neither is true in the way they imagine, and both misunderstandings
   make agent behaviour look like magic or malfunction.

   What is actually true:
     · the model is a pure function of the whole transcript, every single time
     · a "tool call" is text the model emits; the harness does the calling
     · a tool_result is delivered in a USER message — the model never sees the
       harness at all
*/

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { exerciseSet } from '../core/exercise.js';
import { messageFrames, messageFrame, contextMeter } from '../viz/agenttrace.js';
import { TOOL_SCHEMAS, SYSTEM_PROMPT } from '../agent/simulator.js';
import { actionButton, segmented } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'protocol';

/* A short worked conversation, used to introduce each block type in turn. */
const DEMO = [
  { role: 'user', content: [{ type: 'text', text: 'What files are in the src directory?' }] },
  {
    role: 'assistant',
    content: [
      { type: 'text', text: "I'll list that directory for you." },
      { type: 'tool_use', id: 'toolu_01A', name: 'list_dir', input: { path: 'src' } },
    ],
  },
  {
    role: 'user',
    content: [{ type: 'tool_result', tool_use_id: 'toolu_01A', content: 'cart.py' }],
  },
  {
    role: 'assistant',
    content: [{ type: 'text', text: 'The `src` directory contains one file: `cart.py`.' }],
  },
];

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>You now understand the model. A transformer takes a sequence of tokens
    and predicts the next one, over and over. That is genuinely all it does.</p>

    <p>So how does that become something that reads your files, runs your tests
    and edits your code?</p>

    <p>The answer is the <strong>harness</strong>: the ordinary program wrapped
    around the model. It is not part of the model, it is not learned, and there
    is nothing mysterious in it. Most of it would fit on one page.</p>

    <p>This is the part of the stack almost nothing explains, and it is where
    nearly all the confusion about AI agents lives. Two chapters, and you will
    have built the mental model.</p>

    <div class="note">
      <span class="note-title">The one fact that explains everything else</span>
      <p><strong>The model has no memory.</strong> None. It cannot remember your
      last message, because there is no "it" that persists between requests.</p>
      <p>What actually happens is that the harness stores the entire
      conversation and <em>sends the whole thing again</em> on every single turn.
      The model reads it from the top, every time, as if for the first time.</p>
      <p>A ten-turn conversation means the first message has been re-read ten
      times. Everything else in Part V follows from this.</p>
    </div>

    <h2>A conversation is a list</h2>

    <p>Strip away the chat interface and a conversation is a JSON array. Each
    element has a <code>role</code> and some <code>content</code>.</p>

    <div data-mount="demo"></div>

    <p>Press <strong>Show raw JSON</strong> on any frame. There is nothing
    underneath — the pretty rendering above and the JSON below are the same
    object. What your chat window shows you is a view of this array.</p>

    <h2>Three roles, and only three</h2>

    <ul>
      <li><strong><code>system</code></strong> — standing instructions, before
      anything else. Who the model should be, what it may and may not do, how to
      behave. Sent on every request, like everything else.</li>
      <li><strong><code>user</code></strong> — anything coming <em>in</em> to the
      model. Usually you. Sometimes, importantly, the harness.</li>
      <li><strong><code>assistant</code></strong> — anything the model produced.</li>
    </ul>

    <p>That is the entire vocabulary. There is no "tool" role, no "function"
    role, no channel for the harness to speak on. Hold onto that — it explains
    the strangest part of what comes next.</p>

    <h2>Content is a list of typed blocks</h2>

    <p>A message's content is not a string. It is a list of <em>blocks</em>, and
    the type of each block is what gives the protocol its power.</p>

    <div data-mount="blocks"></div>

    <p>Three types carry almost everything:</p>

    <ul>
      <li><strong><code>text</code></strong> — words, for the human.</li>
      <li><strong><code>tool_use</code></strong> — the model requesting that
      something be run. It has a <code>name</code>, an <code>input</code>, and
      an <code>id</code>.</li>
      <li><strong><code>tool_result</code></strong> — what happened, tagged with
      the <code>tool_use_id</code> it answers.</li>
    </ul>

    <h2>The part everyone gets wrong</h2>

    <p>Look carefully at frame 3 in the conversation above — the one carrying
    the <code>tool_result</code>.</p>

    <p>Its role is <strong><code>user</code></strong>.</p>

    <p>Not "tool". Not "system". Not "function". The output of your file-reading
    code is delivered to the model in a message from <em>the user</em>.</p>

    <div class="note warn">
      <span class="note-title">The model never calls anything</span>
      <p>A <code>tool_use</code> block is <strong>text the model generated</strong>.
      It is a prediction, exactly like every other token it produces. It has no
      network access, no filesystem, no ability to execute anything at all.</p>
      <p>What happens is:</p>
      <ol>
        <li>The model emits a <code>tool_use</code> block — a <em>request</em>.</li>
        <li>The model's turn <strong>ends</strong>. It stops. It is now doing nothing.</li>
        <li><strong>Your code</strong> reads that block and decides whether to
        honour it. If it does, <strong>your code</strong> runs the function.</li>
        <li><strong>Your code</strong> appends a <code>tool_result</code> block
        and sends the whole conversation back.</li>
      </ol>
      <p>The model does not "have" tools any more than you "have" a restaurant
      because you can say the words "table for two". It writes a request. Someone
      else decides what to do about it.</p>
      <p>This is also the entire basis of agent security: <strong>every action
      passes through code you control</strong>, and that is where permissions,
      sandboxing and approval prompts live. Chapter 21 builds exactly that
      checkpoint.</p>
    </div>

    <h2>How the model knows what it may ask for</h2>

    <p>Tools are described to the model as JSON schemas, sent alongside the
    messages. This is the model's <em>entire</em> knowledge of what a tool does —
    it never sees your implementation.</p>

    <div data-mount="schemas"></div>

    <p>Read those descriptions as if you were the model, because that is all the
    model gets. <code>edit_file</code> says its <code>old_text</code> must appear
    exactly once and explains what to do about it. That sentence is not
    decoration; it is the difference between an agent that recovers from a failed
    edit and one that retries the same broken call forever.</p>

    <div class="note">
      <span class="note-title">Tool descriptions are prompt engineering</span>
      <p>A tool's schema is written for a reader who cannot see the code, cannot
      experiment, and gets one attempt. Name the tool for what it accomplishes,
      say when to reach for it, and state the failure modes plainly. Most "the
      agent used the wrong tool" problems are really "the description didn't say
      when to use it" problems.</p>
    </div>

    <h2>How a turn ends</h2>

    <p>Every response carries a <code>stop_reason</code>, and the harness uses it
    to decide what to do next:</p>

    <div data-mount="stops"></div>

    <p><code>tool_use</code> means "I asked for something and I am waiting" —
    keep looping. <code>end_turn</code> means "I am done" — stop and show the
    user. That single field is the whole control flow of an agent, and you will
    watch it drive the loop in the next chapter.</p>

    <h2>What it costs to have no memory</h2>

    <p>Resending everything has a consequence you can feel: the request grows
    with every turn, and so does the price and the latency.</p>

    <div data-mount="growth"></div>

    <p>This is why <strong>context management</strong> is the central engineering
    problem of agent design, and the subject of the second half of chapter 21.
    Every tool result you keep is a tool result you pay for on every subsequent
    turn.</p>

    <div class="note">
      <span class="note-title">Why prompt caching exists</span>
      <p>If the first 90% of the request is byte-identical to last time, the
      provider can reuse the work it already did on that prefix instead of
      recomputing it. That is prompt caching, and it is why harnesses are careful
      to keep the <em>front</em> of the conversation stable — appending is cheap,
      editing history throws the cache away.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- the demo conversation --------------------------------------------- */

  const demoFig = figure({
    title: 'A complete tool-using exchange, in four frames',
    hint: 'open the JSON on any frame — there is nothing hidden underneath',
    caption:
      'Frame 2 contains both a text block and a tool_use block: the model can talk and ask ' +
      'for something in the same turn. Frame 3 is the harness answering — note that its ' +
      'role is <code>user</code>.',
    alt:
      'Four message frames. First, a user message asking what files are in the src directory. ' +
      'Second, an assistant message containing a text block and a tool_use block naming ' +
      'list_dir with input path "src". Third, a user message containing a tool_result block ' +
      'referencing the same tool_use id and carrying the text "cart.py". Fourth, an assistant ' +
      'message with a plain text answer. Each frame can be expanded to show its raw JSON.',
  });
  mount(article, 'demo', demoFig);

  const demoBody = demoFig.querySelector('.fig-body');
  const demoHost = el('div', { class: 'agent-transcript is-static' });
  demoBody.append(demoHost);

  let demoJson = false;
  const paint = () => messageFrames(demoHost, {
    system: SYSTEM_PROMPT,
    tools: null,
    messages: DEMO,
    showJson: demoJson,
  });
  paint();

  demoBody.append(el('div', { class: 'control-row' },
    actionButton('Show all raw JSON', (ev) => {
      demoJson = !demoJson;
      ev.target.textContent = demoJson ? 'Hide all raw JSON' : 'Show all raw JSON';
      paint();
    })));

  /* --- block anatomy ------------------------------------------------------ */

  const blockFig = figure({
    title: 'The three block types, on their own',
    hint: 'this is the whole vocabulary',
    caption:
      'Every agent transcript in existence is built from these three shapes, repeated. ' +
      'A tool_use always pairs with exactly one tool_result carrying the same id — the API ' +
      'rejects a conversation where they do not match up.',
    alt:
      'Three isolated message frames shown one after another: a text block, a tool_use block ' +
      'with a name and JSON input, and a tool_result block carrying a tool_use_id and the ' +
      'returned content.',
  });
  mount(article, 'blocks', blockFig);

  const blockHost = el('div', { class: 'agent-transcript is-static' });
  blockFig.querySelector('.fig-body').append(blockHost);
  blockHost.append(
    messageFrame({ role: 'assistant', content: [{ type: 'text', text: 'Just words, for the human reading along.' }] }),
    messageFrame({
      role: 'assistant',
      content: [{ type: 'tool_use', id: 'toolu_01B', name: 'read_file', input: { path: 'src/cart.py' } }],
    }),
    messageFrame({
      role: 'user',
      content: [{ type: 'tool_result', tool_use_id: 'toolu_01B', content: 'def total(...):\n    ...' }],
    }),
  );

  /* --- the schemas --------------------------------------------------------- */

  const schemaFig = figure({
    title: 'The tool definitions, exactly as the model receives them',
    hint: 'the model sees this and nothing else',
    caption:
      'These are the real schemas used by the agent in the next chapter. There is no ' +
      'accompanying documentation, no examples, and no source code — a tool is only as ' +
      'usable as its description.',
    alt:
      'A panel showing the five tool definitions as formatted JSON: list_dir, read_file, ' +
      'grep, edit_file and run_tests, each with a name, a natural-language description, and ' +
      'an input_schema declaring its parameters, their types, their descriptions and which ' +
      'are required.',
  });
  mount(article, 'schemas', schemaFig);

  const schemaBody = schemaFig.querySelector('.fig-body');
  const schemaOut = el('pre', { class: 'frame-json is-tall' });
  const picker = segmented({
    label: 'show',
    value: 'edit_file',
    options: TOOL_SCHEMAS.map((t) => ({ value: t.name, label: t.name })),
    onChange: (v) => {
      schemaOut.textContent = JSON.stringify(TOOL_SCHEMAS.find((t) => t.name === v), null, 2);
    },
  });
  schemaOut.textContent = JSON.stringify(TOOL_SCHEMAS.find((t) => t.name === 'edit_file'), null, 2);
  schemaBody.append(el('div', { class: 'control-row' }, picker.node), schemaOut);

  /* --- stop reasons --------------------------------------------------------- */

  const stopFig = figure({
    title: 'stop_reason: the field that drives the loop',
    caption:
      'The harness branches on this one value. Everything an agent framework does — looping, ' +
      'retrying, budgeting, giving up — hangs off it.',
    alt:
      'A table of stop_reason values. tool_use: the model asked for a tool and is waiting, so ' +
      'run it and loop. end_turn: the model finished, so stop and show the user. max_tokens: ' +
      'the reply was cut off by the length limit. stop_sequence: a configured stop string was ' +
      'produced. refusal: the model declined to continue.',
  });
  mount(article, 'stops', stopFig);

  const rows = [
    ['tool_use', 'It asked for a tool and stopped.', 'Run the tool, append the result, send it all back. <strong>Loop.</strong>'],
    ['end_turn', 'It finished what it had to say.', 'Stop. Show the user. This is the normal exit.'],
    ['max_tokens', 'It hit the output length limit mid-sentence.', 'The reply is truncated — ask it to continue, or raise the limit.'],
    ['stop_sequence', 'It produced a string you configured as a stop.', 'Stop. Rare outside structured-output tricks.'],
    ['refusal', 'It declined to continue.', 'Surface it. Do not silently retry.'],
  ];
  const table = el('table', { class: 'viz-table' },
    el('thead', {}, el('tr', {},
      el('th', {}, 'stop_reason'), el('th', {}, 'means'), el('th', {}, 'the harness should'))),
    el('tbody', {}, ...rows.map(([a, b, c]) => {
      const tr = el('tr', {});
      tr.append(el('td', {}, el('code', {}, a)), el('td', {}, b));
      const last = el('td');
      last.innerHTML = c;
      tr.append(last);
      return tr;
    })));
  stopFig.querySelector('.fig-body').append(el('div', { class: 'scroll-x' }, table));

  /* --- context growth -------------------------------------------------------- */

  const growFig = figure({
    title: 'What the model re-reads on each turn',
    hint: 'drag through the turns',
    caption:
      'Nothing is ever "remembered" — it is re-sent. By turn 4 the first message has been ' +
      'transmitted and processed four times, and been paid for four times.',
    alt:
      'A meter showing the estimated token count of the request at each turn of the ' +
      'conversation, with a control to step between turns. The count rises monotonically as ' +
      'messages accumulate, because the entire transcript is resent every time.',
  });
  mount(article, 'growth', growFig);

  const growBody = growFig.querySelector('.fig-body');
  const growMeter = el('div');
  const growNote = el('div', { class: 'readout' });
  growBody.append(growMeter, growNote);

  const showTurn = (n) => {
    const slice = DEMO.slice(0, n);
    const chars = JSON.stringify(slice).length + SYSTEM_PROMPT.length
      + JSON.stringify(TOOL_SCHEMAS).length;
    contextMeter(growMeter, { chars, limit: 2000, label: `request at turn ${n}` });
    growNote.textContent =
      `${slice.length} message(s) + the system prompt + all ${TOOL_SCHEMAS.length} tool schemas. `
      + 'The schemas alone are resent every single turn.';
  };
  showTurn(4);
  growBody.append(el('div', { class: 'control-row' },
    segmented({
      label: 'turn',
      value: 4,
      options: [1, 2, 3, 4].map((n) => ({ value: n, label: String(n) })),
      onChange: showTurn,
    }).node));

  /* --- under the hood --------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: statelessness, caching, and why the protocol looks like this', `
    <p><strong>The API is a pure function.</strong> Given identical inputs
    (messages, system, tools, sampling settings, seed) the endpoint is a function
    from transcript to next message. There is no server-side session for the
    Messages API — "conversation state" is entirely a client-side data structure.
    Stateful wrappers exist, but they are the same list, stored for you.</p>

    <p><strong>Why tool_result rides in a user message.</strong> The model was
    trained on an alternating conversation structure, so the transcript must
    alternate. A tool result is input to the model, and everything that is input
    to the model is <code>user</code>. Inventing a fourth role would mean a
    format the model was never trained on. The tagged block type carries the
    distinction instead — which is also why the API rejects two consecutive
    assistant messages, and why every <code>tool_use</code> must be answered
    before the next assistant turn.</p>

    <p><strong>Parallel tool calls.</strong> A single assistant message may
    contain several <code>tool_use</code> blocks. The harness may execute them
    concurrently, but <em>all</em> of their results must be returned in the next
    single user message, as multiple <code>tool_result</code> blocks. Returning
    them across separate messages is a protocol error. Concurrency is the
    harness's business; the transcript stays strictly alternating.</p>

    <p><strong>Caching and the shape of the prefix.</strong> Providers cache the
    processed prefix of a request keyed on an exact byte match. This has real
    design consequences: put stable content (system prompt, tool schemas) first
    and volatile content last; never inject a timestamp near the top; and treat
    editing conversation history as expensive, because it invalidates the cache
    from the edit point onward. A compaction step that rewrites early messages
    saves tokens but throws away the cache — sometimes a net loss.</p>

    <p><strong>Tokens, not characters.</strong> The meters here estimate tokens
    from character count, which is fine for a demonstration and wrong in detail.
    JSON is token-dense — braces, quotes and indentation all cost — so a tool
    result rendered as pretty-printed JSON can cost noticeably more than the same
    data as plain text. Real harnesses count with the actual tokenizer, or the
    provider's token-counting endpoint.</p>

    <p><strong>What "the model has no memory" does not mean.</strong> It has no
    memory <em>between requests</em>. Within one forward pass it attends over the
    entire transcript at once — that is what chapters 11 to 14 built. Persistent
    memory across sessions is always a harness feature: something wrote a file,
    and something else put its contents back into a later prompt.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2022,
      title: 'ReAct: Synergizing Reasoning and Acting in Language Models',
      authors: 'Yao et al. — interleaving thought and action, the pattern behind tool use',
      url: 'https://arxiv.org/abs/2210.03629',
    },
    {
      year: 2023,
      title: 'Toolformer: Language Models Can Teach Themselves to Use Tools',
      authors: 'Schick et al. — learning when to call an API',
      url: 'https://arxiv.org/abs/2302.04761',
    },
    {
      year: 2023,
      title: 'Gorilla: Large Language Model Connected with Massive APIs',
      authors: 'Patil et al. — on tool schemas at scale, and hallucinated calls',
      url: 'https://arxiv.org/abs/2305.15334',
    },
  ]));

  /* --- exercises --------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'role-of-result',
      type: 'choice',
      prompt:
        '<p>Your harness runs <code>read_file</code> and gets back the contents. ' +
        'What role does the message carrying that result have?</p>',
      choices: [
        { text: '<code>tool</code>', why: 'A natural guess — some other APIs do have a tool role — but this protocol has only three, and this is not one of them.' },
        { text: '<code>user</code>', correct: true,
          why: 'Yes, and it surprises nearly everyone. Everything flowing INTO the model is a user message; the distinction is carried by the block type (tool_result), not by a new role. The transcript must keep alternating user/assistant, which is the structure the model was trained on.' },
        { text: '<code>system</code>', why: 'The system message is standing instructions set before the conversation, not a channel for returning data mid-conversation.' },
        { text: '<code>assistant</code>', why: 'The assistant role is only ever content the model itself produced. Putting a tool result there would be telling the model it said something it did not say.' },
      ],
    },
    {
      id: 'who-runs',
      type: 'choice',
      prompt:
        '<p>A model emits a <code>tool_use</code> block asking to delete a file. ' +
        'What has happened to the file at that instant?</p>',
      choices: [
        { text: 'Nothing at all — it is a request, and nothing runs until the harness chooses to run it.',
          correct: true,
          why: 'Exactly. The block is generated text and nothing more; the model has no execution capability whatsoever. Your code reads the request and decides. This is precisely where permission prompts, allow-lists and sandboxes belong — and why "the AI deleted my files" is always a statement about a harness.' },
        { text: 'It has been deleted; the model has filesystem access when tools are enabled.',
          why: 'The model has no filesystem access under any configuration. Enabling a tool only means you added a description to the request and wrote code that responds to it.' },
        { text: 'It is deleted only if the tool description says the tool is safe.',
          why: 'Descriptions are prose written for the model. They have no enforcement power at all — enforcement is code.' },
        { text: 'The API deletes it on the model\'s behalf.',
          why: 'The API returns the block to you and stops. Every side effect in an agent happens in code you wrote and ran.' },
      ],
    },
    {
      id: 'stop-reason',
      type: 'choice',
      prompt:
        '<p>A response comes back with <code>stop_reason: "tool_use"</code>. What should the harness do?</p>',
      choices: [
        { text: 'Show the text to the user and wait for them to reply.',
          why: 'That would strand the model mid-task: it asked for something and is waiting. This is the most common bug when people write their first loop.' },
        { text: 'Execute the requested tool, append a tool_result, and send the whole conversation back.',
          correct: true,
          why: 'Right — and this branch IS the agent loop. Keep going while stop_reason is tool_use; stop when it is end_turn. Chapter 21 runs exactly this.' },
        { text: 'Start a new conversation with the tool output as the first message.',
          why: 'That discards everything the model has established so far. The transcript must accumulate — it is the only memory in the system.' },
        { text: 'Retry the request, since tool_use indicates an error.',
          why: 'It is the normal, expected, successful path for a tool-using model, not an error.' },
      ],
    },
    {
      id: 'context-cost',
      type: 'predict',
      prompt:
        '<p>A conversation has 4 messages. You send turn 5. Counting from the first ' +
        'request, how many times has message 1 now been sent to the model?</p>',
      answer: '5',
      accept: (v) => Math.abs(Number(String(v).match(/-?\d+/)?.[0]) - 5) < 0.01,
      why:
        '<p><strong>5</strong> — once per request, because the entire transcript is resent ' +
        'every time. Message 1 was in request 1, request 2, request 3, request 4 and request 5.</p>' +
        '<p>This is why long agent runs get expensive faster than people expect: cost grows ' +
        'with the <em>square</em> of the conversation length, not linearly. It is also exactly ' +
        'what prompt caching exists to soften.</p>',
      placeholder: 'a number',
    },
    {
      id: 'code-loop',
      type: 'code',
      prompt:
        '<p>Write the agent loop. <code>call_model(messages)</code> returns a dict with ' +
        '<code>stop_reason</code> and <code>content</code>; <code>run_tool(block)</code> ' +
        'returns a result string.</p>' +
        '<p>Keep looping while the model asks for tools. Append the assistant message, then ' +
        'a single <strong>user</strong> message containing one <code>tool_result</code> block ' +
        'per <code>tool_use</code> block. Return the final list of messages.</p>',
      starterSetup: `
# A tiny stand-in model: asks for two tools, then answers.
_SCRIPT = [
    {"stop_reason": "tool_use", "content": [
        {"type": "text", "text": "Looking now."},
        {"type": "tool_use", "id": "t1", "name": "list_dir", "input": {"path": "."}},
    ]},
    {"stop_reason": "tool_use", "content": [
        {"type": "tool_use", "id": "t2", "name": "read_file", "input": {"path": "a.py"}},
        {"type": "tool_use", "id": "t3", "name": "read_file", "input": {"path": "b.py"}},
    ]},
    {"stop_reason": "end_turn", "content": [{"type": "text", "text": "Done."}]},
]

_calls = []

def call_model(messages):
    return _SCRIPT[len([m for m in messages if m["role"] == "assistant"])]

def run_tool(block):
    _calls.append(block["name"])
    return "result of " + block["name"]
`,
      starter: `def agent_loop(user_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]

    # Your loop here.

    return messages
`,
      solution: `def agent_loop(user_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]

    while True:
        reply = call_model(messages)
        messages.append({"role": "assistant", "content": reply["content"]})

        if reply["stop_reason"] != "tool_use":
            break

        # Every tool_use in this turn is answered in ONE user message.
        results = []
        for block in reply["content"]:
            if block["type"] == "tool_use":
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block["id"],
                    "content": run_tool(block),
                })
        messages.append({"role": "user", "content": results})

    return messages
`,
      check: `
_calls.clear()
msgs = agent_loop("go")

assert isinstance(msgs, list), "agent_loop should return the list of messages"

roles = [m["role"] for m in msgs]
assert roles == ["user", "assistant", "user", "assistant", "user", "assistant"], (
    "the transcript must strictly alternate user/assistant; got " + str(roles)
)

assert _calls == ["list_dir", "read_file", "read_file"], (
    "expected all three tools to run in order, got " + str(_calls)
)

# Every tool_use must be answered exactly once, by matching id.
uses, results = [], []
for m in msgs:
    for b in m["content"]:
        if b.get("type") == "tool_use":
            uses.append(b["id"])
        elif b.get("type") == "tool_result":
            results.append(b["tool_use_id"])
assert uses == ["t1", "t2", "t3"], "tool_use ids out of order: " + str(uses)
assert results == ["t1", "t2", "t3"], (
    "each tool_use needs exactly one tool_result with the same id; got " + str(results)
)

# The two parallel calls must come back in ONE message, not two.
turn2 = msgs[4]
assert len(turn2["content"]) == 2, (
    "when the model makes 2 tool calls in one turn, both results go in a SINGLE "
    "user message; got " + str(len(turn2["content"])) + " block(s) in that message"
)

assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"][0]["type"] == "text", (
    "the loop should end on the assistant's final text answer"
)
`,
      wrong: [
        {
          label: 'sends each tool_result as its own message (breaks alternation)',
          code: `def agent_loop(user_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    while True:
        reply = call_model(messages)
        messages.append({"role": "assistant", "content": reply["content"]})
        if reply["stop_reason"] != "tool_use":
            break
        for block in reply["content"]:
            if block["type"] == "tool_use":
                messages.append({"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": block["id"],
                    "content": run_tool(block)}]})
    return messages
`,
        },
        {
          label: 'loops forever / never appends the assistant turn',
          code: `def agent_loop(user_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    reply = call_model(messages)
    for block in reply["content"]:
        if block["type"] == "tool_use":
            run_tool(block)
    return messages
`,
        },
        {
          label: 'only answers the first tool_use of a parallel pair',
          code: `def agent_loop(user_text):
    messages = [{"role": "user", "content": [{"type": "text", "text": user_text}]}]
    while True:
        reply = call_model(messages)
        messages.append({"role": "assistant", "content": reply["content"]})
        if reply["stop_reason"] != "tool_use":
            break
        block = [b for b in reply["content"] if b["type"] == "tool_use"][0]
        messages.append({"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": block["id"],
            "content": run_tool(block)}]})
    return messages
`,
        },
      ],
      why:
        '<p>That is the agent loop — genuinely all of it. Every agent framework you will ' +
        'ever use is this plus error handling, budgets, permissions and logging.</p>' +
        '<p>The two subtle requirements the checker enforces are the ones people get wrong ' +
        'first: the transcript must <strong>strictly alternate</strong>, and when a turn ' +
        'contains several <code>tool_use</code> blocks, <strong>all</strong> their results ' +
        'go back in a <strong>single</strong> user message. Split them across two messages ' +
        'and the API rejects the conversation.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
