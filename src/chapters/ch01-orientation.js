/* Chapter 1 — Orientation. The front door: what the machine is, and how to
   use this course. */

import { chapterShell, mount, figure, finalize, completionBar } from '../core/chapter.js';
import { codeBlock } from '../core/codecell.js';
import { systemMap } from '../viz/systemmap.js';
import { neighbours, bySlug } from './index.js';
import { go } from '../core/router.js';
import { lastVisited, completedCount } from '../core/progress.js';
import { el } from '../core/dom.js';

const TEASER = `# The heart of a large language model, in six lines.
# You will understand every symbol of this by chapter 10.

scores  = Q @ K.T / np.sqrt(d_k)      # how much should each token look at each other token?
scores  = scores + causal_mask        # ...but never at the future
weights = softmax(scores)             # turn those scores into proportions that sum to 1
output  = weights @ V                 # take a weighted blend of what each token is offering

# That is attention. Everything else in the model exists to feed it,
# repeat it, and turn its output back into words.`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>A large language model is a machine that does exactly one thing:
    <strong>given some text, guess what comes next</strong>. Not "understand", not
    "think" — guess the next chunk of text, over and over, very fast.</p>

    <p>That single trick, done well enough and wrapped in the right scaffolding,
    is what everyone means when they say "AI" in 2026. This course takes you from
    knowing nothing to being able to explain — and run — every part of it.</p>

    <div data-mount="map"></div>

    <h2>Two loops, not one</h2>

    <p>Almost every confusing thing about these systems comes from mixing up two
    separate loops. The diagram above draws them apart:</p>

    <div class="two-col">
      <div class="card">
        <h4>The inner loop: the model</h4>
        <p>Text goes in, one token comes out, that token gets appended, and the
        whole thing runs again. This loop is pure mathematics — matrix multiplies
        and one squashing function. It has no memory, no state, and no idea what
        a "tool" is.</p>
      </div>
      <div class="card">
        <h4>The outer loop: the harness</h4>
        <p>Ordinary software you write. It decides what text to put in front of
        the model, notices when the model asks to use a tool, actually runs that
        tool, and feeds the result back. Every agent you have ever used is this
        loop.</p>
      </div>
    </div>

    <p>The model is the part everyone writes papers about. The harness is the part
    that decides whether the thing is useful. This course covers both, and the
    second half is the part almost nothing else on the internet teaches properly.</p>

    <h2>What you need to know already</h2>

    <p><strong>Nothing.</strong> Not linear algebra, not calculus, not Python.
    Every idea is built from something you already have an intuition for, and the
    formula only ever shows up <em>after</em> the picture that explains it.</p>

    <p>If you do already know this material, you can move fast: every chapter has
    a collapsed <em>Under the hood</em> panel with the real derivations, and the
    code is not simplified for teaching — it is the actual computation.</p>

    <h2>How this works</h2>

    <p>Grey boxes like the one below contain real Python. Not pseudocode, not a
    picture of code — <strong>CPython, compiled to WebAssembly, running inside this
    tab</strong>. You can change any line and press <kbd>Run</kbd> (or
    <kbd>Ctrl</kbd>/<kbd>Cmd</kbd> + <kbd>Enter</kbd>) to see what happens. Breaking
    things is the point.</p>

    <div data-mount="teaser"></div>

    <p>The first time you run something, Python has to download — about sixteen
    megabytes, once, then your browser caches it. It is already downloading
    quietly in the background while you read this.</p>

    <div class="note">
      <span class="note-title">A promise</span>
      <p>Nothing here is a black box. There is no chapter that says "and then
      magic happens". By the end you will have trained a real transformer on your
      own machine and watched an agent read, search and edit a codebase, one
      protocol frame at a time.</p>
    </div>

    <h2>The route</h2>

    <ol>
      <li><strong>Foundations</strong> — what a neuron is, what "learning" actually
      means, and why the chain rule is the whole game.</li>
      <li><strong>Language</strong> — how text turns into numbers without losing
      the meaning.</li>
      <li><strong>Transformer</strong> — attention, from first principles to a
      model you train yourself, in your browser.</li>
      <li><strong>Assistant</strong> — why a trained model still isn't ChatGPT,
      and what it costs to run one.</li>
      <li><strong>Harness</strong> — the message protocol, tool calls, the agent
      loop, and how context is really managed.</li>
    </ol>

    <p>Chapters build on each other, so the order matters. Your place is saved in
    this browser as you go — no account, no sign-in, nothing sent anywhere.</p>

    <div data-mount="resume"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- the interactive map --------------------------------------------- */

  const mapBox = figure({
    title: 'The whole machine',
    hint: 'every box is a chapter — click one',
    caption:
      'The <strong>inner loop</strong> (teal) is the model itself: it turns text into a ' +
      'probability for every possible next token, then one gets picked and appended. ' +
      'The <strong>outer loop</strong> (amber) is the harness — your code — which supplies ' +
      'the prompt and the tools, and runs whatever the model asks for.',
    alt:
      'Text is split into tokens, tokens are looked up as vectors, vectors pass through ' +
      'attention and feed-forward layers repeatedly, and the model emits a probability ' +
      'for every token in its vocabulary. One token is sampled, appended to the text, ' +
      'and the whole pipeline runs again. Wrapped around this, the harness supplies a ' +
      'system prompt, the conversation so far, and a set of tool definitions; when the ' +
      'model responds by asking for a tool, the harness runs it and feeds the result back.',
  });
  mount(article, 'map', mapBox);
  systemMap(mapBox.querySelector('.fig-body'), { onNavigate: (slug) => go(slug) });

  /* --- teaser ----------------------------------------------------------- */

  mount(article, 'teaser', codeBlock(TEASER, { title: 'a preview — no need to understand it yet' }));

  /* --- resume banner ---------------------------------------------------- */

  const last = lastVisited();
  const done = completedCount();
  if (done > 0 && last && last !== chapter.slug && bySlug[last]) {
    mount(article, 'resume', el('div', { class: 'note' },
      el('span', { class: 'note-title' }, 'Welcome back'),
      el('p', {},
        `You've completed ${done} chapter${done === 1 ? '' : 's'}. `,
        el('a', { href: `#/${last}` }, `Continue from "${bySlug[last].title}"`),
        '.'),
    ));
  } else {
    article.querySelector('[data-mount="resume"]')?.remove();
  }

  mount(article, 'done', completionBar(chapter.slug, neighbours(chapter.slug).next));

  return finalize(article);
}
