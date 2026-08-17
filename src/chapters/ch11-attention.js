/* Chapter 10 — Attention.

   The centre of the course. Chapter 1's six-line teaser gets paid off here,
   with every symbol accounted for and every number computed live. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { heatmap } from '../viz/matrix.js';
import { attention, attentionFlow, embed, LEXICON, DIMS } from '../viz/attention.js';
import { segmented, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el, fmt } from '../core/dom.js';

const SLUG = 'attention';

const SENTENCES = {
  chase: ['the', 'cat', 'chased', 'the', 'mouse'],
  mat: ['the', 'cat', 'sat', 'on', 'the', 'mat'],
  child: ['the', 'child', 'drove', 'the', 'car'],
  tired: ['the', 'cat', 'was', 'tired'],
};

const CELL_ATTENTION = `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, causal=False):
    """Scaled dot-product attention. This is the whole thing."""
    d_k = K.shape[-1]

    scores = Q @ K.T / np.sqrt(d_k)     # how much should each token look at each?

    if causal:                          # ...but never at the future
        mask = np.triu(np.ones_like(scores), k=1).astype(bool)
        scores = np.where(mask, -np.inf, scores)

    weights = softmax(scores)           # turn scores into proportions summing to 1
    return weights @ V, weights         # blend what each token offers

# Four tokens, three dimensions each.
X = np.array([
    [1.0, 0.0, 0.0],    # token 0
    [0.9, 0.1, 0.0],    # token 1 — very like token 0
    [0.0, 1.0, 0.0],    # token 2 — unrelated
    [0.0, 0.9, 0.1],    # token 3 — very like token 2
])

out, w = attention(X, X, X)
print("attention weights (rows = who is asking):")
print(w.round(2))
print()
print("Token 0 puts most of its weight on itself and token 1 — the similar one.")

# Now compare with causal=True. The upper triangle goes to zero:
# no token may look at anything that comes after it.`;

const CELL_QKV = `import numpy as np

# So far Q = K = V = X, which makes attention plain similarity.
# Real models project X three separate ways first, with LEARNED matrices.

np.random.seed(0)
d_model, d_k = 8, 4
X = np.random.randn(5, d_model)          # 5 tokens

W_q = np.random.randn(d_model, d_k) * 0.5
W_k = np.random.randn(d_model, d_k) * 0.5
W_v = np.random.randn(d_model, d_k) * 0.5

Q = X @ W_q      # "what am I looking for?"
K = X @ W_k      # "what do I offer as a match?"
V = X @ W_v      # "what do I actually pass on if chosen?"

print("X:", X.shape, " Q:", Q.shape, " K:", K.shape, " V:", V.shape)
print()
print("Q and K decide WHERE attention goes.")
print("V decides WHAT gets carried there. Separating them means a token can")
print("be easy to find for one reason and contribute something else entirely.")`;

const CELL_SCALE = `import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

# Why divide by sqrt(d_k)? Because the raw dot product grows with dimension.
# Averaging over many queries and keys, so the spread is actually measurable:
rng = np.random.default_rng(0)

print(" d_k    raw spread   sqrt(d_k)   after scaling")
for d_k in [4, 64, 1024]:
    q = rng.normal(0, 1, (200, d_k))     # 200 queries
    k = rng.normal(0, 1, (2000, d_k))    # 2000 keys
    raw = k @ q.T
    print(f"{d_k:5}   {raw.std():10.2f}   {np.sqrt(d_k):9.2f}   "
          f"{(raw / np.sqrt(d_k)).std():12.2f}")

# The spread tracks sqrt(d_k) exactly, and scaling brings it back to 1.
# Now watch why a large spread is fatal. Feed big scores into softmax:
big = np.array([12.0, 8.0, 6.0, 4.0])
print()
print("softmax of large scores :", softmax(big).round(4))
print("softmax after scaling   :", softmax(big / np.sqrt(64)).round(4))
print()
print("Unscaled, one token takes 98% and the rest get ~0. A weight of ~0")
print("means a gradient of ~0 — those connections stop learning entirely.")
print()
print("Try it with 6 keys and a single query instead of 200x2000. The spread")
print("is far too noisy to see the law: six samples cannot measure a variance.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Chapter 9 left two problems. Counting cannot generalise, and a fixed
    window either misses distant context or drowns in it.</p>

    <p>Attention solves the second, and it does so with an idea you can state in
    one sentence:</p>

    <div class="note">
      <span class="note-title">The idea</span>
      <p>For each token, ask <em>every other token</em> how relevant it is. Turn
      those relevance scores into proportions. Then build that token's new
      representation as a <strong>weighted blend</strong> of what all the others
      have to offer.</p>
      <p>Nothing is fixed in advance. Relevance is computed fresh, from the
      content, every time.</p>
    </div>

    <h2>A lookup that doesn't need an exact match</h2>

    <p>Think about an ordinary dictionary. You have a <strong>query</strong>
    ("cat"), it is compared against the <strong>keys</strong>, and on an exact
    match you get back a <strong>value</strong>. Miss by one letter and you get
    nothing.</p>

    <p>Attention is the same three parts, made soft:</p>

    <div class="two-col">
      <div class="card">
        <h4>Query <span class="tag">Q</span></h4>
        <p>What this token is looking for. "I'm a verb — where's my subject?"</p>
      </div>
      <div class="card">
        <h4>Key <span class="tag">K</span></h4>
        <p>What this token advertises about itself. "I'm a noun, I'm animate."</p>
      </div>
      <div class="card">
        <h4>Value <span class="tag">V</span></h4>
        <p>What this token actually contributes if it gets attended to.</p>
      </div>
    </div>

    <p>Instead of one exact match, <em>every</em> key is scored against the query
    with a dot product — chapter 2's measure of agreement. Softmax turns those
    scores into proportions, and the result is a blend of all the values, weighted
    by relevance.</p>

    <div data-tex-block="\\text{Attention}(Q,K,V) = \\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V"></div>

    <p>That formula is the whole of chapter 1's teaser. By the end of this page
    every symbol in it will be something you have watched happen.</p>

    <h2>Watch it happen</h2>

    <p>Below, attention runs on real vectors. To start, the projections are the
    identity — so <span data-tex="Q = K = V = X"></span> and attention is pure
    semantic similarity. Click a token to see where it looks.</p>

    <div data-mount="lab"></div>

    <p>Look at "the cat chased the mouse". <strong>cat</strong> puts about 45% of
    its attention on itself and 41% on <strong>mouse</strong> — the other animal.
    The two <strong>the</strong>s find each other. <strong>chased</strong>, the
    only verb, has nothing similar to look at and keeps 90% on itself.</p>

    <p>None of that was programmed. It is dot products between vectors whose
    dimensions happen to mean something.</p>

    <h2>The two switches</h2>

    <p><strong>Scaling.</strong> Turn it off and the attention sharpens
    dramatically — nearly all the weight collapses onto one token. That is not a
    better focus; it is a dead model. Here is why:</p>

    <div data-mount="cell-scale"></div>

    <p>The dot product of two random <span data-tex="d"></span>-dimensional
    vectors has variance <span data-tex="d"></span>, so its typical magnitude
    grows like <span data-tex="\\sqrt{d}"></span>. With
    <span data-tex="d_k = 1024"></span> the raw scores are large enough that
    softmax saturates: one weight goes to ~1, the rest to ~0. And a weight of zero
    means a <em>gradient</em> of zero — those connections stop learning entirely.
    Dividing by <span data-tex="\\sqrt{d_k}"></span> restores unit variance.</p>

    <p><strong>Causal masking.</strong> Turn it on and the heatmap becomes
    triangular. Every position above the diagonal is forced to
    <span data-tex="-\\infty"></span> before the softmax, which makes its weight
    exactly zero.</p>

    <div class="note warn">
      <span class="note-title">Why the mask is not optional</span>
      <p>The model is trained to predict the next token. If position 3 could see
      position 4, predicting position 4 would be trivial — it would simply copy
      the answer, achieve near-zero loss, and learn nothing whatsoever.</p>
      <p>The mask also buys enormous efficiency: with it, a single forward pass
      over a sequence produces a valid prediction at <em>every</em> position at
      once, so one pass yields hundreds of training signals rather than one.</p>
    </div>

    <h2>In code</h2>

    <div data-mount="cell-attention"></div>

    <p>That is chapter 1's preview, complete and running. Six lines.</p>

    <h2>Where the learning goes</h2>

    <p>With identity projections, attention can only find <em>similar</em> tokens.
    That is a weak question. Real models learn three matrices that project
    <span data-tex="X"></span> into three different spaces first:</p>

    <div data-tex-block="Q = XW_Q, \\qquad K = XW_K, \\qquad V = XW_V"></div>

    <div data-mount="cell-qkv"></div>

    <p>This separation is the clever part, and it is easy to skim past.
    <span data-tex="W_Q"></span> and <span data-tex="W_K"></span> together decide
    <em>where</em> attention goes; <span data-tex="W_V"></span> decides
    <em>what travels</em> once it gets there. Because they are separate, a token
    can be easy to find for one reason and contribute something entirely
    different — a verb can advertise "I need a subject" while passing along tense
    information.</p>

    <p>These matrices are ordinary parameters. They are learned by gradient
    descent, exactly as in chapters 5 and 6. Nobody designs them, and the
    interpretable heads people find in trained models — one tracking syntax,
    another matching quotation marks — emerge from next-token prediction alone.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-attention', codeCell({ code: CELL_ATTENTION, title: 'attention, complete' }).node);
  mount(article, 'cell-qkv', codeCell({ code: CELL_QKV, title: 'three projections, three jobs' }).node);
  mount(article, 'cell-scale', codeCell({ code: CELL_SCALE, title: 'why divide by √d' }).node);

  /* --- the attention lab --------------------------------------------------- */

  const labFig = figure({
    title: 'Attention, computed live',
    hint: 'click any token',
    caption:
      'The <strong>arcs</strong> show one token\'s view: where it is drawing from, with ' +
      'thickness as weight. The <strong>heatmap</strong> shows all of it at once — row ' +
      '<em>i</em>, column <em>j</em> is how much token <em>i</em> attends to token <em>j</em>. ' +
      'Every row sums to 1.',
    alt:
      'Two linked views of an attention matrix for a short sentence. An arc diagram shows ' +
      'which tokens the selected token attends to, with arc thickness proportional to weight ' +
      'and percentages labelled beneath each token. A heatmap below shows the full matrix, ' +
      'rows being the querying token and columns the attended token. Controls switch the ' +
      'sentence, toggle the square-root-of-d scaling, and toggle causal masking, which zeroes ' +
      'the upper triangle so no token can attend to a later one.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');
  const flowHost = el('div');
  const heatHost = el('div', { style: 'margin-top:1rem' });
  const noteEl = el('div', { class: 'readout' });
  body.append(flowHost, heatHost, noteEl);

  const state = { sentence: 'chase', scale: true, causal: false, focus: 1 };
  let flow = null;

  function recompute() {
    const tokens = SENTENCES[state.sentence];
    const X = embed(tokens);
    const { weights } = attention(X, X, X, { causal: state.causal, scale: state.scale });

    if (state.focus >= tokens.length) state.focus = tokens.length - 1;

    flow = attentionFlow(flowHost, {
      tokens,
      weights,
      focus: state.focus,
      onFocus: (i) => { state.focus = i; },
    });

    heatmap(heatHost, {
      matrix: weights,
      rows: tokens,
      cols: tokens,
      title: 'attention weights — row i attends to column j',
      scale: [0, 1],
    });

    const rowSums = weights.map((r) => r.reduce((a, b) => a + b, 0));
    noteEl.innerHTML =
      `${state.scale ? 'scaled by √8' : '<span class="hl2">unscaled</span>'} · ` +
      `${state.causal ? '<span class="hl2">causal mask on</span>' : 'no mask (every token sees every other)'} · ` +
      `every row sums to ${fmt(rowSums[0], 3)}`;
  }

  const sentencePicker = segmented({
    label: 'sentence',
    value: 'chase',
    options: Object.entries(SENTENCES).map(([value, toks]) => ({ value, label: toks.join(' ') })),
    onChange: (v) => { state.sentence = v; state.focus = 1; recompute(); },
  });

  const scaleToggle = segmented({
    label: 'scaling',
    value: true,
    options: [{ value: true, label: '÷ √d' }, { value: false, label: 'none' }],
    onChange: (v) => { state.scale = v; recompute(); },
  });

  const maskToggle = segmented({
    label: 'causal mask',
    value: false,
    options: [{ value: false, label: 'off' }, { value: true, label: 'on' }],
    onChange: (v) => { state.causal = v; recompute(); },
  });

  body.append(
    el('div', { class: 'control-row' }, sentencePicker.node),
    el('div', { class: 'control-row' }, scaleToggle.node, maskToggle.node),
  );
  recompute();

  // Show the (legible, hand-written) dimensions so the numbers aren't magic.
  body.append(el('details', { class: 'fig-alt' },
    el('summary', {}, 'What are these vectors, exactly?'),
    el('div', { class: 'fig-alt-body' },
      el('p', {},
        'Each token is an 8-dimensional vector whose dimensions were written by hand so ' +
        'they mean something readable: ' + DIMS.map((d) => `${d}`).join(', ') + '. ' +
        'For example "cat" is mostly animal with a little thing, and "sat" is mostly verb ' +
        'and past. A real model learns these instead, and its dimensions have no such tidy ' +
        'names — but the arithmetic is identical.'),
      el('pre', { class: 'viz-text' },
        Object.entries(LEXICON)
          .filter(([w]) => SENTENCES[state.sentence].includes(w))
          .map(([w, v]) => `${w.padEnd(8)} ${v.map((x) => x.toFixed(1).padStart(5)).join(' ')}`)
          .join('\n')))));

  /* --- under the hood ---------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: the quadratic cost, and what attention replaced', `
    <p><strong>Why this beat recurrent networks.</strong> Before 2017, sequences
    were handled by RNNs, which processed tokens one at a time, carrying a hidden
    state forward. Two fatal problems: the path from token 1 to token 500 passes
    through 499 multiplications, so gradients vanish; and step
    <span data-tex="t"></span> cannot begin until step
    <span data-tex="t-1"></span> is done, so training cannot be parallelised.</p>

    <p>Attention connects <em>any</em> two positions in a single step — a constant
    path length regardless of distance — and every position is computed
    simultaneously. That second property is what actually mattered
    commercially: it turned a sequential problem into a matrix multiply, which is
    exactly what GPUs do. The architecture didn't just work better; it could
    consume hardware that already existed.</p>

    <p><strong>The cost.</strong> The score matrix is
    <span data-tex="n \\times n"></span> for a sequence of length
    <span data-tex="n"></span>, so both compute and memory scale as
    <span data-tex="O(n^2)"></span>. Doubling the context quadruples the work.
    This single fact drives most of the engineering in long-context models:
    FlashAttention (never storing the full matrix, recomputing tiles in fast
    memory), sliding-window attention, and various linear-attention
    approximations all exist to attack this term.</p>

    <p><strong>Attention is permutation-equivariant.</strong> Shuffle the input
    tokens and the output rows shuffle identically:
    <span data-tex="\\text{Attn}(PX) = P\\,\\text{Attn}(X)"></span> for any
    permutation matrix <span data-tex="P"></span>. The computation contains no
    notion of order at all — "dog bites man" and "man bites dog" are, to this
    operation, the same <em>set</em> of vectors.</p>

    <p>The word matters, and it is worth getting right before you read a paper.
    <em>Invariance</em> would mean
    <span data-tex="\\text{Attn}(PX) = \\text{Attn}(X)"></span> — the output
    unchanged by shuffling. That is false here and it is not what we want:
    equivariance is precisely why the positional signal has to be attached to the
    <em>tokens</em>, since there is nowhere else for it to live. That is
    chapter 13.</p>

    <p><strong>Softmax has consequences.</strong> Because weights are forced to
    sum to 1, attention cannot decide that <em>nothing</em> is relevant — it must
    distribute its full budget somewhere. Trained models exploit this with
    "attention sinks": heads that dump excess weight onto the first token or a
    delimiter, effectively a no-op. Some architectures now add an explicit
    off-switch column so a head can abstain honestly.</p>

    <p><strong>The unit-variance claim is about the average, not any one head.</strong>
    "Dividing by <span data-tex="\\sqrt{d_k}"></span> restores unit variance" is a
    statement about the joint distribution over <em>both</em>
    <span data-tex="q"></span> and <span data-tex="k"></span>. Inside a real head
    the query is fixed and only the keys vary, and conditional on a fixed
    <span data-tex="q"></span> the scores are
    <span data-tex="\\mathcal{N}(0, \\lVert q \\rVert^2)"></span>. Since
    <span data-tex="\\lVert q \\rVert^2 / d_k"></span> has standard deviation
    <span data-tex="\\sqrt{2/d_k}"></span>, an individual head at
    <span data-tex="d_k = 4"></span> can be 70% off unit variance — while at
    <span data-tex="d_k = 64"></span> it is within about 18%. The scaling is a
    good average-case correction, not a per-head guarantee, and this is part of
    why very small head dimensions behave less predictably.</p>

    <p><strong>Where the parameters are.</strong> Attention itself has none — the
    softmax and the matrix multiplies are fixed operations. Every learned
    parameter lives in <span data-tex="W_Q, W_K, W_V"></span> and the output
    projection. Attention is a mechanism for routing information; the model learns
    what to route, not how to route.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2014,
      title: 'Neural Machine Translation by Jointly Learning to Align and Translate',
      authors: 'Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio — attention brought into NLP '
        + '(Graves, 2013 used a closely related content-based alignment for handwriting a year earlier)',
      url: 'https://arxiv.org/abs/1409.0473',
    },
    {
      year: 2017,
      title: 'Attention Is All You Need',
      authors: 'Ashish Vaswani et al. — the transformer',
      url: 'https://arxiv.org/abs/1706.03762',
    },
    {
      year: 2022,
      title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
      authors: 'Tri Dao et al. — how the quadratic memory cost was tamed',
      url: 'https://arxiv.org/abs/2205.14135',
    },
  ]));

  /* --- exercises ------------------------------------------------------------------ */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'qkv-roles',
      type: 'choice',
      prompt:
        '<p>Why project <code>X</code> into three separate spaces, rather than using ' +
        '<code>Q = K = V = X</code> as the demo starts out doing?</p>',
      choices: [
        { text: 'To reduce the number of parameters.',
          why: 'It adds parameters — three matrices that did not previously exist.' },
        { text: 'So that where attention goes and what it carries can be decided independently.',
          correct: true,
          why: 'Exactly. Q and K jointly determine the weights; V determines the content. Keeping them separate lets a token be easy to find for one reason while contributing something unrelated — a verb can advertise "I need a subject" and pass along tense. With Q=K=V you can only ever find things similar to yourself.' },
        { text: 'Because X is the wrong shape for a matrix multiply.',
          why: 'X works fine as-is — the demo runs exactly that way.' },
        { text: 'To make attention causal.',
          why: 'Causality comes from the mask, which is applied to the scores and is completely independent of the projections.' },
      ],
    },
    {
      id: 'mask-why',
      type: 'choice',
      prompt:
        '<p>Without the causal mask, a model trained to predict the next token reaches almost ' +
        'zero loss almost immediately. Why is that bad?</p>',
      choices: [
        { text: 'Zero loss means it has learned perfectly.',
          why: 'It has learned to read the answer. Ask it to generate — where future tokens genuinely do not exist yet — and it has nothing.' },
        { text: 'It can see the token it is meant to predict, so it copies rather than learns anything about language.',
          correct: true,
          why: 'Right. Position t attends to position t+1 and reads off the answer. Training loss collapses, and the model is worthless at generation because at inference time there is no future to look at. The mask forces every prediction to be made from the past alone.' },
        { text: 'It makes training slower.',
          why: 'It makes training faster and useless. Speed is not the issue.' },
        { text: 'The attention weights stop summing to 1.',
          why: 'They still sum to 1 either way — softmax guarantees it, mask or no mask.' },
      ],
    },
    {
      id: 'predict-shape',
      type: 'predict',
      prompt:
        '<p>A sequence of 512 tokens, <code>d_model = 768</code>, <code>d_k = 64</code>. ' +
        'What shape is the attention weight matrix (before multiplying by V)?</p>',
      answer: '512 x 512',
      accept: (v) => {
        const nums = String(v).match(/\d+/g) || [];
        return nums.length >= 2 && nums[0] === '512' && nums[1] === '512';
      },
      why:
        '<p><strong>512 × 512</strong> — one weight per (query token, key token) pair. Note it ' +
        'depends only on sequence length, not on <code>d_k</code> or <code>d_model</code> at ' +
        'all. That is the quadratic term: double the context to 1024 and this matrix has four ' +
        'times as many entries. It is the reason long context is expensive.</p>',
      placeholder: 'e.g. 100 x 200',
    },
    {
      id: 'code-attention',
      type: 'code',
      prompt:
        '<p>Implement <code>attention(Q, K, V, causal=False)</code> returning the output ' +
        'matrix. Include the <span data-tex="\\sqrt{d_k}"></span> scaling, and when ' +
        '<code>causal</code> is true, prevent every position from attending to any later ' +
        'position.</p>' +
        '<p>A <code>softmax</code> over the last axis is already provided.</p>',
      starterSetup: `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)
`,
      starter: `def attention(Q, K, V, causal=False):
    # scores -> (mask) -> softmax -> weighted sum of V
    pass
`,
      solution: `def attention(Q, K, V, causal=False):
    d_k = K.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    if causal:
        mask = np.triu(np.ones_like(scores), k=1).astype(bool)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores)
    return weights @ V
`,
      check: `
import numpy as np
rng = np.random.default_rng(0)
Q = K = V = rng.normal(0, 1, (4, 8))

out = attention(Q, K, V)
assert out is not None, "attention returned None — did you forget to return the output?"
out = np.asarray(out, dtype=float)
assert out.shape == (4, 8), f"output should have shape (4, 8) like V, got {out.shape}"

# Scaling must actually be applied.
unscaled = softmax(Q @ K.T) @ V
assert not np.allclose(out, unscaled, atol=1e-6), (
    "your output matches the UNSCALED version — you need to divide the scores by sqrt(d_k)"
)
expected = softmax(Q @ K.T / np.sqrt(8)) @ V
assert np.allclose(out, expected, atol=1e-9), "scaled scores do not match the expected result"

# Causal masking: the first output row may depend only on the first input row.
c = np.asarray(attention(Q, K, V, causal=True), dtype=float)
assert np.allclose(c[0], V[0], atol=1e-9), (
    "with a causal mask, token 0 can only attend to itself, so output row 0 must equal V[0]"
)

V2 = V.copy()
V2[3] += 100.0                      # change only the LAST value vector
c2 = np.asarray(attention(Q, K, V2, causal=True), dtype=float)
assert np.allclose(c[:3], c2[:3], atol=1e-9), (
    "changing the last token's value changed earlier outputs — your mask is leaking the future"
)
`,
      why:
        '<p>Correct, including the leak test — the one that matters. Rows 0–2 must be ' +
        'completely unaffected by token 3, and a mask applied in the wrong place (after the ' +
        'softmax instead of before, say) passes the shape checks and silently fails that one. ' +
        'You have now written the core of every model in this course.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
