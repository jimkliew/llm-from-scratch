/* Chapter 11 — Multi-head attention and masking.

   One head asks one question. The fix is embarrassingly simple, and it is free.
   Then the mask, properly: why -infinity rather than zero, and why the
   triangle is what makes training affordable. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { heatmap } from '../viz/matrix.js';
import { attention, embed, matmul, dimensionHead, DEMO_HEADS, DIMS } from '../viz/attention.js';
import { segmented } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'multi-head';

const SENTENCES = {
  chase: ['the', 'cat', 'chased', 'the', 'mouse'],
  mat: ['the', 'cat', 'sat', 'on', 'the', 'mat'],
  child: ['the', 'child', 'drove', 'the', 'car'],
};

const CELL_MULTIHEAD = `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads, causal=True):
    """X: (seq, d_model).  W_*: (d_model, d_model).  Returns (seq, d_model)."""
    seq, d_model = X.shape
    d_k = d_model // n_heads              # each head gets a SLICE, not a copy

    # One big projection, then reshaped into heads. Same arithmetic as doing
    # each head separately, but it's a single matrix multiply.
    #
    # RESHAPE AND TRANSPOSE, concretely. Say seq=4 tokens, d_model=8, n_heads=2.
    # After X @ W_q you have a (4, 8) grid: one row per token, 8 numbers each.
    #
    #   .reshape(4, 2, 4)   cuts each row of 8 into 2 chunks of 4.
    #                       No numbers move -- it is a regrouping.
    #                       Now: [token][head][number]
    #
    #   .transpose(1, 0, 2) reorders those labels to [head][token][number],
    #                       i.e. put axis 1 first, then axis 0, then axis 2.
    #                       Now each head has its own tidy (4, 4) grid and can
    #                       be attended over independently.
    #
    # That is all "multi-head" means: slice the numbers into groups, and let
    # each group do attention on its own.
    Q = (X @ W_q).reshape(seq, n_heads, d_k).transpose(1, 0, 2)   # (heads, seq, d_k)
    K = (X @ W_k).reshape(seq, n_heads, d_k).transpose(1, 0, 2)
    V = (X @ W_v).reshape(seq, n_heads, d_k).transpose(1, 0, 2)

    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)              # (heads, seq, seq)

    if causal:
        mask = np.triu(np.ones((seq, seq)), k=1).astype(bool)
        scores = np.where(mask, -np.inf, scores)

    weights = softmax(scores)
    heads = weights @ V                                            # (heads, seq, d_k)

    # Glue the heads back together and mix them.
    merged = heads.transpose(1, 0, 2).reshape(seq, d_model)
    return merged @ W_o, weights

rng = np.random.default_rng(0)
seq, d_model, n_heads = 6, 64, 8
X = rng.normal(0, 1, (seq, d_model))
W_q, W_k, W_v, W_o = [rng.normal(0, 0.1, (d_model, d_model)) for _ in range(4)]

out, w = multi_head_attention(X, W_q, W_k, W_v, W_o, n_heads)
print("input :", X.shape)
print("output:", out.shape, " <- same shape as the input, always")
print("per-head attention:", w.shape, f"= ({n_heads} heads, {seq} queries, {seq} keys)")
print()
print("d_k per head:", d_model // n_heads, "- the heads SPLIT the width, they don't duplicate it.")`;

const CELL_COST = `import numpy as np

# The surprising part: 8 heads cost the same as 1.
d_model = 512

for n_heads in [1, 2, 8, 64]:
    d_k = d_model // n_heads
    # Q, K and V projections, per head, across all heads:
    params_per_head = 3 * d_model * d_k
    total = params_per_head * n_heads
    print(f"{n_heads:>3} heads x d_k={d_k:>3}  ->  {total:,} projection parameters")

print()
print("Identical, every time. Splitting d_model into h heads of size d_model/h")
print("leaves the total width unchanged — you get h different questions asked")
print("for the price of one, paid in narrower answers rather than more compute.")`;

const CELL_MASK = `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

scores = np.array([[2.0, 1.0, 3.0, 0.5]])   # one query, four keys

# WRONG: zero out the future AFTER the softmax.
w_wrong = softmax(scores).copy()
w_wrong[0, 2:] = 0

# RIGHT: -inf BEFORE the softmax.
masked = scores.copy()
masked[0, 2:] = -np.inf
w_right = softmax(masked)

print("zeroed after softmax :", w_wrong.round(3), " sum =", w_wrong.sum().round(3))
print("-inf before softmax  :", w_right.round(3), " sum =", w_right.sum().round(3))
print()
print("The first no longer sums to 1 — the model quietly loses 63% of its")
print("attention budget and every downstream vector is scaled wrong.")
print("exp(-inf) = 0 exactly, so masking first removes those keys from the")
print("normalisation entirely, and the survivors share the full budget.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Chapter 10's attention head could ask exactly one question. With
    <span data-tex="Q = K = X"></span> that question was "who is similar to me?",
    and with learned projections it becomes something more useful — but still,
    only one thing.</p>

    <p>Language needs many questions answered at once. In "the cat that the dog
    chased ran away", figuring out who <em>ran</em> requires tracking the subject,
    the relative clause, and the verbs, simultaneously. One weighted average
    cannot represent all of that: blend everything relevant and you get mush.</p>

    <h2>The fix</h2>

    <p>Run several attention operations in parallel, each with its own
    <span data-tex="W_Q, W_K, W_V"></span>. Each one is a <strong>head</strong>.
    Concatenate their outputs and mix them with one final matrix
    <span data-tex="W_O"></span>.</p>

    <div data-tex-block="\\text{MultiHead}(X) = \\text{Concat}(\\text{head}_1, \\ldots, \\text{head}_h)\\,W_O"></div>

    <p>Below, four heads run on the same sentence. Each one's projections keep a
    different slice of the vector, so each asks a different question — which is
    exactly what different <span data-tex="W_Q, W_K"></span> matrices do in a real
    model, just less tidily.</p>

    <div data-mount="heads"></div>

    <p>The patterns are completely different, from identical input:</p>

    <ul>
      <li><strong>entities</strong> links <em>cat</em> and <em>mouse</em> — the two
      things in the sentence.</li>
      <li><strong>verbs</strong> finds only <em>chased</em>.</li>
      <li><strong>determiners</strong> connects the two <em>the</em>s to each other
      and ignores everything else.</li>
    </ul>

    <div class="note">
      <span class="note-title">Those flat rows are not a bug</span>
      <p>Several rows are a uniform 0.20 across the board. That happens when a
      token has nothing in the dimensions a head looks at — its query projects to
      the zero vector, every score is 0, and softmax spreads the weight evenly.</p>
      <p>The head has <em>no opinion</em> about that token. But softmax forces the
      weights to sum to 1 anyway, so it must put its budget somewhere. Trained
      models show exactly this, and handle it by dumping the excess onto one
      token — usually the first — a phenomenon known as an
      <strong>attention sink</strong>.</p>
    </div>

    <h2>The part that makes it free</h2>

    <p>You might expect eight heads to cost eight times as much. They don't,
    because the heads <strong>split</strong> the width rather than duplicating it.
    With <span data-tex="d_{\\text{model}} = 512"></span> and 8 heads, each head
    works in <span data-tex="d_k = 64"></span> dimensions.</p>

    <div data-mount="cell-cost"></div>

    <p>The parameter count is identical for any number of heads. You are not
    buying more compute; you are <em>reallocating</em> it — trading one 512-wide
    question for eight 64-wide ones. That trade is almost always worth it, though
    not without limit: push to 512 heads of width 1 and each becomes too
    impoverished to represent anything.</p>

    <div data-mount="cell-multihead"></div>

    <h2>The mask, properly</h2>

    <p>Chapter 10 introduced causal masking as a toggle. It deserves more than
    that, because <em>how</em> it is applied matters as much as <em>that</em> it
    is.</p>

    <div data-mount="cell-mask"></div>

    <p>Zeroing the future <em>after</em> the softmax is the intuitive move and it
    is wrong. The weights no longer sum to 1, so every output vector is silently
    scaled down by an amount that varies with position. Setting the scores to
    <span data-tex="-\\infty"></span> <em>before</em> the softmax works because
    <span data-tex="e^{-\\infty} = 0"></span> exactly: those keys drop out of the
    normalisation, and the remaining ones share the full budget.</p>

    <div class="note warn">
      <span class="note-title">Why the triangle pays for itself</span>
      <p>The mask is not only about correctness. Because position
      <span data-tex="t"></span> sees exactly the tokens a generator would have at
      step <span data-tex="t"></span>, <strong>one forward pass over a sequence of
      length <span data-tex="n"></span> produces <span data-tex="n"></span> valid
      training examples</strong> — a prediction at every position, all at once, all
      correct.</p>
      <p>Without that, a 2,000-token document would give one training signal
      instead of two thousand. The mask is the reason pretraining is affordable.</p>
    </div>

    <h2>What heads actually learn</h2>

    <p>The heads above were built by hand. In a trained model nobody assigns
    roles, yet interpretable ones appear anyway. Researchers have found heads
    that consistently attend to the previous token, heads that match opening and
    closing brackets, and heads that track a verb's subject across intervening
    clauses.</p>

    <p>The most striking are <strong>induction heads</strong>: pairs of heads that,
    having seen the pattern <code>…A B…</code> earlier, notice a later
    <code>A</code> and predict <code>B</code>. That is in-context learning in its
    simplest form — the ability to pick up a pattern from the prompt itself,
    with no weight updates — and it appears abruptly during training, at the same
    moment the model's in-context learning ability jumps.</p>

    <p>None of this was designed. It is what next-token prediction produces when
    you give it enough heads to work with.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-cost', codeCell({ code: CELL_COST, title: 'heads are free' }).node);
  mount(article, 'cell-multihead', codeCell({ code: CELL_MULTIHEAD, title: 'multi-head attention, complete' }).node);
  mount(article, 'cell-mask', codeCell({ code: CELL_MASK, title: 'mask before the softmax, not after' }).node);

  /* --- four heads side by side ---------------------------------------------- */

  const headsFig = figure({
    title: 'Four heads, one sentence',
    hint: 'same input, four different questions',
    caption:
      'Every head sees identical input. They differ only in which dimensions their ' +
      '<span data-tex="W_Q"></span> and <span data-tex="W_K"></span> keep, and that alone ' +
      'produces completely different attention patterns. A real model learns these ' +
      'projections rather than being handed them.',
    alt:
      'Four attention heatmaps for the same sentence, one per head. The entities head shows ' +
      'strong weight between the two nouns; the verbs head concentrates almost entirely on ' +
      'the single verb; the determiners head links the two occurrences of "the" to each ' +
      'other; the places-and-objects head shows weak, diffuse weight. Rows that are uniform ' +
      'indicate a token the head has no opinion about.',
  });
  mount(article, 'heads', headsFig);

  const body = headsFig.querySelector('.fig-body');
  const gridHost = el('div', {
    style: 'display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:1rem',
  });
  const maskNote = el('div', { class: 'readout' });
  body.append(gridHost, maskNote);

  const state = { sentence: 'chase', causal: false };

  function redraw() {
    const tokens = SENTENCES[state.sentence];
    const X = embed(tokens);
    gridHost.replaceChildren();

    for (const head of DEMO_HEADS) {
      const P = dimensionHead(head.keep);
      const Q = matmul(X, P);
      const K = matmul(X, P);
      const { weights } = attention(Q, K, X, { causal: state.causal });

      const cell = el('div');
      cell.append(el('p', {
        class: 'fig-hint',
        style: 'margin:0 0 .35rem;color:var(--ink);font-weight:600',
      }, head.name));
      cell.append(el('p', { class: 'fig-hint', style: 'margin:0 0 .4rem' },
        `"${head.asks}"  ·  dims: ${head.keep.map((i) => DIMS[i]).join(', ')}`));
      const hHost = el('div');
      cell.append(hHost);
      heatmap(hHost, { matrix: weights, rows: tokens, cols: tokens, scale: [0, 1] });
      gridHost.append(cell);
    }

    maskNote.innerHTML = state.causal
      ? 'causal mask <span class="hl2">on</span> — every matrix is lower-triangular; nothing can see its future'
      : 'causal mask <span class="hl">off</span> — every token sees the whole sentence';
  }

  const sentencePicker = segmented({
    label: 'sentence',
    value: 'chase',
    options: Object.entries(SENTENCES).map(([value, t]) => ({ value, label: t.join(' ') })),
    onChange: (v) => { state.sentence = v; redraw(); },
  });

  const maskToggle = segmented({
    label: 'causal mask',
    value: false,
    options: [{ value: false, label: 'off' }, { value: true, label: 'on' }],
    onChange: (v) => { state.causal = v; redraw(); },
  });

  body.append(el('div', { class: 'control-row' }, sentencePicker.node, maskToggle.node));
  redraw();

  /* --- under the hood --------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: what W_O is for, head redundancy, and the KV-cache squeeze', `
    <p><strong>Concatenation alone would not work.</strong> After concatenating,
    dimensions 0–63 come from head 1, 64–127 from head 2, and so on — the heads
    occupy disjoint slots and cannot combine. <span data-tex="W_O"></span> is what
    lets the model form outputs that mix them. Algebraically, multi-head attention
    is a sum over heads of
    <span data-tex="\\text{head}_i W_O^{(i)}"></span>, where
    <span data-tex="W_O^{(i)}"></span> is the block of rows belonging to head
    <span data-tex="i"></span> — so each head writes into the residual stream
    through its own output map, and the sum is where they interact.</p>

    <p><strong>Many heads do nothing.</strong> Michel et al. (2019) found most heads
    in a trained transformer can be pruned individually with negligible loss;
    several layers retain full performance with a single head. Heads are not a
    tidy division of labour so much as an over-provisioned search space, most of
    which ends up redundant. Multi-head attention appears to help mainly by making
    <em>training</em> easier — more parallel hypotheses, more chances for a useful
    one to form.</p>

    <p><strong>Where the shape of modern models comes from.</strong> At inference
    the keys and values for every past token are cached (the inference chapter), and that
    cache scales with the number of heads. It rapidly becomes the memory
    bottleneck for long contexts — often exceeding the size of the weights
    themselves. Two responses are now standard:</p>
    <ul>
      <li><strong>Multi-query attention</strong> (Shazeer, 2019): all heads share
      one set of K and V, keeping separate queries. The cache shrinks by a factor
      of <span data-tex="h"></span>, with a modest quality cost.</li>
      <li><strong>Grouped-query attention</strong> (Ainslie et al., 2023): groups
      of heads share K and V — the interpolation between the two, and what most
      current large models use.</li>
    </ul>

    <p><strong>Softmax cannot abstain.</strong> Because the weights are forced to
    sum to 1, a head with nothing relevant to attend to must still place its full
    budget somewhere. Trained models exploit the first token as a dumping ground —
    the "attention sink" — which is why naively evicting early tokens from a long
    context degrades quality far more than their content would suggest. Some
    architectures now add an explicit extra logit so a head can decline.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2017,
      title: 'Attention Is All You Need',
      authors: 'Ashish Vaswani et al. — introduced multi-head attention',
      url: 'https://arxiv.org/abs/1706.03762',
    },
    {
      year: 2019,
      title: 'Are Sixteen Heads Really Better than One?',
      authors: 'Paul Michel, Omer Levy & Graham Neubig — most heads can be pruned',
      url: 'https://arxiv.org/abs/1905.10650',
    },
    {
      year: 2022,
      title: 'In-context Learning and Induction Heads',
      authors: 'Catherine Olsson et al. — the heads behind learning from the prompt',
      url: 'https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html',
    },
    {
      year: 2023,
      title: 'GQA: Training Generalized Multi-Query Transformer Models',
      authors: 'Joshua Ainslie et al. — the KV-cache compromise most models now use',
      url: 'https://arxiv.org/abs/2305.13245',
    },
  ]));

  /* --- exercises ---------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'head-cost',
      type: 'choice',
      prompt:
        '<p>A model has <code>d_model = 512</code>. Going from 1 head to 8 heads multiplies ' +
        'the number of attention parameters by roughly what?</p>',
      choices: [
        { text: '8×, one set of projections per head.',
          why: 'That would be true if each head were full width. They are not — each gets d_model/h, so the total is unchanged.' },
        { text: '1× — it is the same.',
          correct: true,
          why: 'Right. Each head gets d_k = 512/8 = 64, so the eight heads together project into the same 512 dimensions one head would have. You are reallocating the width, not adding any. That is what makes multi-head attention such a good deal.' },
        { text: '64×, because attention is quadratic.',
          why: 'The quadratic term is in *sequence length*, not head count, and it is about activations rather than parameters.' },
        { text: '1/8×, because each head is smaller.',
          why: 'Each head is indeed 1/8 the width, but there are 8 of them — the factors cancel exactly.' },
      ],
    },
    {
      id: 'mask-order',
      type: 'choice',
      prompt:
        '<p>You apply the causal mask by computing the softmax first, then setting the ' +
        'future weights to zero. What goes wrong?</p>',
      choices: [
        { text: 'Nothing — the future weights are zero either way.',
          why: 'They are zero either way, but the *surviving* weights differ. Run the code cell: the row no longer sums to 1.' },
        { text: 'The remaining weights no longer sum to 1, so every output vector is scaled down by a position-dependent amount.',
          correct: true,
          why: 'Exactly. Softmax normalised over all keys including the masked ones, so deleting them afterwards throws away part of the budget. Early positions lose the most, so the corruption varies along the sequence — subtle enough to train through, and quietly wrong.' },
        { text: 'It leaks future information.',
          why: 'It does not leak — the future weights really are zero. The damage is to the magnitude of what remains.' },
        { text: 'exp() overflows.',
          why: 'Overflow is what the max-subtraction inside softmax prevents; it is unrelated to masking order.' },
      ],
    },
    {
      id: 'predict-heads',
      type: 'predict',
      prompt:
        '<p><code>d_model = 768</code> and 12 heads. What is <code>d_k</code>, the width each ' +
        'head works in?</p>',
      answer: '64',
      why:
        '<p><code>768 / 12 = 64</code>. A width of 64 per head is close to universal — GPT-2 ' +
        'small, BERT-base and many others all land there, because it seems to be about the ' +
        'narrowest a head can be while still representing a useful question.</p>',
      placeholder: 'a number',
    },
    {
      id: 'code-multihead',
      type: 'code',
      prompt:
        '<p>Implement <code>split_heads(X, n_heads)</code>: reshape <code>X</code> of shape ' +
        '<code>(seq, d_model)</code> into <code>(n_heads, seq, d_k)</code>, where ' +
        '<code>d_k = d_model // n_heads</code>.</p>' +
        '<p>Head <code>i</code> must receive columns <code>i*d_k</code> through ' +
        '<code>(i+1)*d_k</code> of every row — a contiguous slice of each token\'s vector. ' +
        'Getting the axis order wrong here is the classic transformer bug, and it silently ' +
        'produces plausible-looking garbage.</p>',
      starterSetup: 'import numpy as np\n',
      starter: `def split_heads(X, n_heads):
    # (seq, d_model) -> (n_heads, seq, d_k)
    pass
`,
      solution: `def split_heads(X, n_heads):
    seq, d_model = X.shape
    d_k = d_model // n_heads
    # Split the last axis into (heads, d_k), then bring heads to the front.
    return X.reshape(seq, n_heads, d_k).transpose(1, 0, 2)
`,
      check: `
import numpy as np
X = np.arange(24, dtype=float).reshape(4, 6)     # 4 tokens, d_model=6
out = split_heads(X, 2)
assert out is not None, "split_heads returned None — did you forget to return the array?"
out = np.asarray(out, dtype=float)
assert out.shape == (2, 4, 3), f"expected shape (2, 4, 3), got {out.shape}"

# Head 0 must get the FIRST 3 columns of every row; head 1 the last 3.
assert np.allclose(out[0], X[:, :3]), (
    "head 0 should be X[:, :3] — each head takes a contiguous slice of every token's "
    "vector. If you transposed before reshaping, you have interleaved the heads instead."
)
assert np.allclose(out[1], X[:, 3:]), "head 1 should be X[:, 3:]"

# And it must generalise.
Y = np.random.default_rng(0).normal(0, 1, (5, 12))
o2 = np.asarray(split_heads(Y, 4), dtype=float)
assert o2.shape == (4, 5, 3), f"expected (4, 5, 3), got {o2.shape}"
assert np.allclose(o2[2], Y[:, 6:9]), "head 2 of 4 should be columns 6 to 9"
`,
      why:
        '<p>Correct. The order matters enormously: <code>reshape</code> then ' +
        '<code>transpose</code> gives each head a contiguous slice, while transposing first ' +
        'interleaves them so every head sees a stripe of every other head\'s dimensions. ' +
        'Both produce arrays of the right shape and the model still trains — just worse, for ' +
        'no visible reason. This is one of the most-reported transformer bugs.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
