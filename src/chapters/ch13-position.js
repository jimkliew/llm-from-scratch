/* Chapter 12 — Position.

   Attention is order-blind. Demonstrating that first makes every fix afterwards
   feel necessary rather than arbitrary. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { heatmap } from '../viz/matrix.js';
import { sinusoidalEncoding, rotationDial } from '../viz/position.js';
import { attention, embed } from '../viz/attention.js';
import { slider, segmented } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'position';

const CELL_BLIND = `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V):
    return softmax(Q @ K.T / np.sqrt(K.shape[-1])) @ V

# Three tokens: "dog", "bites", "man"
X = np.array([
    [1.0, 0.2, 0.0],    # dog
    [0.0, 0.1, 1.0],    # bites
    [0.9, 0.3, 0.0],    # man
])

out_a = attention(X, X, X)              # dog bites man
out_b = attention(X[::-1], X[::-1], X[::-1])   # man bites dog

print("dog bites man ->")
print(out_a.round(4))
print()
print("man bites dog ->")
print(out_b.round(4))
print()
print("identical, just reordered:", np.allclose(out_a, out_b[::-1]))
print()
print("Attention cannot tell these apart. Shuffle the input and the output")
print("shuffles the same way — no information about ORDER exists anywhere.")`;

const CELL_SINUSOID = `import numpy as np
import viz

def sinusoidal(seq_len, d, base=10000):
    pos = np.arange(seq_len)[:, None]
    i   = np.arange(d)[None, :]
    pair = (i // 2) * 2
    angle = pos / np.power(base, pair / d)
    pe = np.where(i % 2 == 0, np.sin(angle), np.cos(angle))
    return pe

PE = sinusoidal(32, 24)
viz.heatmap(PE, title="sinusoidal position encoding (rows = position)")

print("shape:", PE.shape)
print()
# Each position gets a distinct pattern, and nearby positions are similar.
for a, b in [(0, 1), (0, 2), (0, 10), (0, 30)]:
    sim = PE[a] @ PE[b] / (np.linalg.norm(PE[a]) * np.linalg.norm(PE[b]))
    print(f"similarity between position {a:2} and {b:2}: {sim: .3f}")

print()
print("Similarity decays smoothly with distance — that's the useful property.")
print("Low dimensions oscillate fast, high ones slowly: a clock at many scales.")`;

const CELL_ROPE = `import numpy as np

def rope(x, pos, base=10000):
    """Rotate pairs of dimensions by an angle proportional to position."""
    d = len(x)
    out = x.astype(float).copy()
    for i in range(0, d - 1, 2):
        angle = pos / (base ** (i / d))
        c, s = np.cos(angle), np.sin(angle)
        # These two lines are the standard "rotate a point by an angle" formula
        # from geometry. Take the pair (x[i], x[i+1]) as a point on a flat plane
        # and spin it around the origin by 'angle'. Nothing is stretched or
        # squashed -- a rotation preserves every length, which is the property
        # the next cell relies on.
        out[i]     = x[i] * c - x[i+1] * s
        out[i+1]   = x[i] * s + x[i+1] * c
    return out

q = np.array([1.0, 0.5, -0.3, 0.8])
k = np.array([0.6, -0.2, 0.9, 0.1])

print("  q at    k at    q·k after rotation")
for pq, pk in [(5, 3), (6, 4), (7, 5), (105, 103),    # gap of 2 every time
               (5, 1), (9, 3)]:                        # different gaps
    score = rope(q, pq) @ rope(k, pk)
    print(f"  {pq:>4}  {pk:>4}    {score: .6f}   (gap {pq - pk})")

print()
print("Every row with the same gap gives the SAME score — even at position 105.")
print("RoPE makes the score depend only on relative distance. Nothing was")
print("added to the vectors; they were turned.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>There is a hole in everything built so far, and it is a big one.</p>

    <div class="note warn">
      <span class="note-title">Attention cannot tell "dog bites man" from "man bites dog"</span>
      <p>Look at the formula. <span data-tex="QK^\\top"></span> is a set of pairwise
      dot products; softmax normalises rows; <span data-tex="\\cdot V"></span> is a
      weighted sum. Not one of those operations refers to <em>where</em> a token
      is. Shuffle the input rows and the output rows shuffle identically.</p>
    </div>

    <div data-mount="cell-blind"></div>

    <p>Run it. The outputs are the same vectors in a different order — attention
    is <strong>permutation-equivariant</strong>, and it has no notion of sequence
    at all. To this operation a sentence is a bag of words.</p>

    <p>So position has to be injected deliberately. Three schemes matter.</p>

    <h2>1. Learned position embeddings</h2>

    <p>The most obvious approach: keep a second lookup table, one row per
    position, and add it to the token embedding.</p>

    <div data-tex-block="x_t = E[\\text{token}_t] + P[t]"></div>

    <p>Simple, and it works. Two problems: the table has a fixed number of rows,
    so the model <em>cannot process a sequence longer than it was trained on</em> —
    there is no row 2049. And nothing tells the model that position 5 and position
    6 are related; it has to learn that from scratch for every pair.</p>

    <h2>2. Sinusoidal encoding</h2>

    <p>The original transformer used a fixed pattern instead: each dimension is a
    sine or cosine wave, with wavelengths spanning several orders of magnitude.</p>

    <div data-tex-block="PE_{(pos, 2i)} = \\sin\\!\\left(\\frac{pos}{10000^{2i/d}}\\right), \\quad PE_{(pos, 2i+1)} = \\cos\\!\\left(\\frac{pos}{10000^{2i/d}}\\right)"></div>

    <div data-mount="sinusoid"></div>

    <p>Read the figure as a clock face. The leftmost dimensions cycle every few
    positions; the rightmost barely change across the whole sequence. Together
    they give every position a distinctive signature, and — crucially — nearby
    positions get <em>similar</em> signatures, so "close together" is something the
    model can detect rather than memorise.</p>

    <div data-mount="cell-sinusoid"></div>

    <p>Because it is computed rather than stored, it is defined for any position,
    including ones never seen in training. That was the hope, anyway;
    extrapolation in practice turned out to be poor.</p>

    <h2>3. Rotary embeddings (RoPE)</h2>

    <p>Both schemes above <strong>add</strong> something to the vector. RoPE does
    something different: it <strong>rotates</strong> the query and key by an angle
    proportional to their position, before computing the dot product.</p>

    <p>Take the dimensions in pairs, treat each pair as a point in a plane, and
    turn it. Nothing is added; the vector's length is unchanged.</p>

    <div data-mount="dial"></div>

    <p>Now do the experiment the widget is for. Move <strong>both</strong> sliders
    together, keeping the gap fixed: the dot product does not change. Move only
    one, changing the gap: it does.</p>

    <div class="note">
      <span class="note-title">Why that is the whole point</span>
      <p>Rotating <span data-tex="q"></span> by <span data-tex="m\\theta"></span>
      and <span data-tex="k"></span> by <span data-tex="n\\theta"></span> makes
      their inner product a function of <span data-tex="m - n"></span> alone:</p>
      <div data-tex-block="\\langle R_m q,\\; R_n k \\rangle = \\langle R_{m-n}\\,q,\\; k \\rangle"></div>
      <p>Absolute positions go in; <strong>relative</strong> distance is what comes
      out. And that is what language actually cares about — "the adjective before
      the noun" is a relationship about distance, not about being at position 47.</p>
    </div>

    <div data-mount="cell-rope"></div>

    <p>Run it and look at the first four rows: the same gap of 2 gives an
    identical score at positions 5, 6, 7 — and at 105. The property holds
    exactly, at any absolute offset.</p>

    <h2>Why RoPE won</h2>

    <div class="two-col">
      <div class="card">
        <h4>Relative by construction</h4>
        <p>No need to learn that position 5 and 6 are adjacent. The geometry
        already encodes it, identically everywhere in the sequence.</p>
      </div>
      <div class="card">
        <h4>Applied at every layer</h4>
        <p>Added encodings go in once at the bottom and get diluted as the
        residual stream is rewritten. RoPE is applied to q and k inside every
        attention operation, so positional information never fades.</p>
      </div>
      <div class="card">
        <h4>Extends further</h4>
        <p>Still degrades beyond the training length, but it degrades
        gracefully — and interpolating the frequencies extends a model's context
        with only brief fine-tuning, which is how most long-context models were
        made.</p>
      </div>
      <div class="card">
        <h4>Free</h4>
        <p>No parameters at all. It is a fixed rotation, costing two multiplies
        and an add per dimension pair.</p>
      </div>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-blind', codeCell({ code: CELL_BLIND, title: 'proof that attention is order-blind' }).node);
  mount(article, 'cell-sinusoid', codeCell({ code: CELL_SINUSOID, title: 'the sinusoidal pattern' }).node);
  mount(article, 'cell-rope', codeCell({ code: CELL_ROPE, title: 'RoPE: the same gap gives the same score' }).node);

  /* --- sinusoidal figure ------------------------------------------------------ */

  const sinFig = figure({
    title: 'The positional clock',
    hint: 'rows are positions, columns are dimensions',
    caption:
      'Each column is a wave. On the left they cycle every few positions; on the right they ' +
      'barely turn over the whole sequence. Every row — every position — gets a unique ' +
      'combination, and rows near each other look similar.',
    alt:
      'A heatmap with sequence position down the vertical axis and embedding dimension across ' +
      'the horizontal axis. The left-hand columns show tight vertical stripes that alternate ' +
      'rapidly with position; moving right, the stripes widen until the right-hand columns ' +
      'are nearly constant down the whole image. Sliders adjust the sequence length, the ' +
      'number of dimensions, and the frequency base.',
  });
  mount(article, 'sinusoid', sinFig);

  const sinBody = sinFig.querySelector('.fig-body');
  const sinHost = el('div');
  sinBody.append(sinHost);

  const sinState = { len: 32, dims: 24, base: 10000 };
  const drawSin = () => heatmap(sinHost, {
    matrix: sinusoidalEncoding(sinState.len, sinState.dims, sinState.base),
    rows: Array.from({ length: sinState.len }, (_, i) => (i % 4 === 0 ? String(i) : '')),
    title: `positions 0–${sinState.len - 1} × ${sinState.dims} dimensions`,
    scale: [-1, 1],
    diverging: true,
  });

  sinBody.append(el('div', { class: 'control-row' },
    slider({
      label: 'sequence length', min: 8, max: 64, step: 4, value: 32,
      format: (v) => String(v),
      onInput: (v) => { sinState.len = v; drawSin(); },
    }).node,
    slider({
      label: 'dimensions', min: 8, max: 48, step: 4, value: 24,
      format: (v) => String(v),
      onInput: (v) => { sinState.dims = v; drawSin(); },
    }).node,
    slider({
      label: 'frequency base', min: 100, max: 20000, step: 100, value: 10000,
      format: (v) => String(v),
      onInput: (v) => { sinState.base = v; drawSin(); },
    }).node,
  ));
  drawSin();

  /* --- RoPE dial ---------------------------------------------------------------- */

  const dialFig = figure({
    title: 'RoPE: only the gap matters',
    hint: 'move both sliders together, then just one',
    caption:
      'Dashed arrows are the unrotated vectors; solid ones are after rotation by position. ' +
      'The amber arc is the angle between them — the only thing the dot product depends on. ' +
      'Slide both positions together and that angle is preserved exactly.',
    alt:
      'Two arrows drawn from the centre of a circle, q and k, each rotated by an angle ' +
      'proportional to its assigned sequence position. An arc marks the angle between them. ' +
      'A readout shows both positions, the gap between them, and the dot product after ' +
      'rotation. Increasing both positions by the same amount leaves the dot product ' +
      'unchanged; changing only one alters it.',
  });
  mount(article, 'dial', dialFig);

  const dialBody = dialFig.querySelector('.fig-body');
  const dialHost = el('div', { style: 'display:flex;justify-content:center' });
  dialBody.append(dialHost);

  const dial = rotationDial(dialHost, {});

  const qSlider = slider({
    label: 'position of q', min: 0, max: 16, step: 1, value: 5,
    format: (v) => String(v),
    onInput: (v) => dial.set({ posQ: v }),
  });
  const kSlider = slider({
    label: 'position of k', min: 0, max: 16, step: 1, value: 2,
    format: (v) => String(v),
    onInput: (v) => dial.set({ posB: v }),
  });

  dialBody.append(
    el('div', { class: 'control-row' }, qSlider.node, kSlider.node),
    el('div', { class: 'control-row' },
      el('button', {
        class: 'btn small primary', type: 'button',
        onclick: () => {
          // Slide both along together — the gap, and therefore the score, is fixed.
          const gap = qSlider.value - kSlider.value;
          const nq = Math.min(16, qSlider.value + 3);
          qSlider.value = nq;
          kSlider.value = nq - gap;
          dial.set({ posQ: nq, posB: nq - gap });
        },
      }, 'Shift both later →'),
      el('span', { class: 'fig-hint' }, 'the score should not move')),
  );

  /* --- under the hood ------------------------------------------------------------ */

  mount(article, 'hood', underTheHood('Under the hood: the RoPE identity, and how context windows get extended', `
    <p><strong>The identity.</strong> Take a single pair of dimensions and treat it
    as a complex number. RoPE at position <span data-tex="m"></span> multiplies by
    <span data-tex="e^{im\\theta}"></span>. The attention score between a query at
    <span data-tex="m"></span> and a key at <span data-tex="n"></span> is then</p>
    <div data-tex-block="\\mathrm{Re}\\big[(q e^{im\\theta})\\overline{(k e^{in\\theta})}\\big] = \\mathrm{Re}\\big[q\\bar{k}\\,e^{i(m-n)\\theta}\\big]"></div>
    <p>The absolute positions appear only as the difference
    <span data-tex="m-n"></span>. Real implementations use the equivalent real
    2×2 rotation on each pair, applied to <span data-tex="q"></span> and
    <span data-tex="k"></span> only — never to <span data-tex="V"></span>, since
    the values carry content rather than addressing.</p>

    <p><strong>Why frequencies span orders of magnitude.</strong> With
    <span data-tex="\\theta_i = 10000^{-2i/d}"></span>, wavelengths run from about
    <span data-tex="2\\pi"></span> to <span data-tex="2\\pi \\cdot 10000"></span>
    positions. Fast pairs resolve neighbouring tokens; slow pairs distinguish
    "same paragraph" from "far away" without wrapping around. It is positional
    information at every scale simultaneously — and the reason a single
    frequency would be useless.</p>

    <p><strong>Extending the context window.</strong> Beyond the training length,
    the fast frequencies have wrapped many times and the model is seeing angle
    combinations it never encountered. Two fixes, both cheap:</p>
    <ul>
      <li><strong>Position interpolation</strong> (Chen et al., 2023): scale
      positions down by the extension factor so they stay in the trained range.
      Doubling the context needs only a few hundred fine-tuning steps.</li>
      <li><strong>NTK-aware scaling / YaRN</strong>: scale the low frequencies
      more than the high ones, preserving local resolution while stretching the
      long-range signal. Better quality for the same effort.</li>
    </ul>

    <p><strong>ALiBi</strong> (Press et al., 2021) takes a different route: no
    encoding at all, just subtract a penalty proportional to distance directly
    from the attention scores, with a different slope per head. Cruder, and it
    extrapolates remarkably well. It is a useful reminder that "how does the model
    know about position" has more than one right answer.</p>

    <p><strong>The bag-of-words caveat.</strong> Strictly, attention is
    permutation-<em>equivariant</em>, not invariant: permute the input and the
    output permutes identically. The distinction matters because it means the
    positional signal has to be attached to the tokens themselves — there is
    nowhere else for it to live.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2017,
      title: 'Attention Is All You Need',
      authors: 'Ashish Vaswani et al. — sinusoidal position encoding',
      url: 'https://arxiv.org/abs/1706.03762',
    },
    {
      year: 2021,
      title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding',
      authors: 'Jianlin Su et al. — RoPE',
      url: 'https://arxiv.org/abs/2104.09864',
    },
    {
      year: 2021,
      title: 'Train Short, Test Long: Attention with Linear Biases (ALiBi)',
      authors: 'Ofir Press, Noah Smith & Mike Lewis',
      url: 'https://arxiv.org/abs/2108.12409',
    },
    {
      year: 2023,
      title: 'Extending Context Window of Large Language Models via Position Interpolation',
      authors: 'Shouyuan Chen et al.',
      url: 'https://arxiv.org/abs/2306.15595',
    },
  ]));

  /* --- exercises ------------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-position',
      type: 'choice',
      prompt: '<p>Why does a transformer need position information added explicitly?</p>',
      choices: [
        { text: 'Because tokens are processed one at a time and the model loses track.',
          why: 'That describes an RNN. A transformer processes all positions simultaneously — which is precisely why order is not implicit anywhere.' },
        { text: 'Because attention is built from dot products and weighted sums, none of which refer to where a token is — so reordering the input just reorders the output.',
          correct: true,
          why: 'Right. Run the first code cell: "dog bites man" and "man bites dog" produce the same set of output vectors. Order carries meaning in language, so the signal has to be attached to the tokens deliberately.' },
        { text: 'Because the vocabulary is too large.',
          why: 'Vocabulary size affects the embedding table and the output softmax; it has nothing to do with order.' },
        { text: 'Because of the causal mask.',
          why: 'The mask restricts *which* positions may be attended to, but the model still cannot tell how far apart two visible tokens are.' },
      ],
    },
    {
      id: 'rope-relative',
      type: 'choice',
      prompt:
        '<p>Under RoPE, two tokens sit at positions 5 and 3. The same two tokens later appear ' +
        'at positions 105 and 103. How do their attention scores compare?</p>',
      choices: [
        { text: 'The later pair scores lower, because they are further into the sequence.',
          why: 'Nothing decays with absolute position. Run the code cell — position 105 and 103 gives exactly the score of 5 and 3.' },
        { text: 'Identical — the score depends only on the gap, which is 2 in both cases.',
          correct: true,
          why: 'Exactly. That is the RoPE identity: rotating q by mθ and k by nθ makes the inner product a function of (m − n) alone. It is why "the adjective right before this noun" is one relationship the model can learn once and apply anywhere in the sequence.' },
        { text: 'Impossible to say without knowing the vectors.',
          why: 'The vectors set the value of the score, but the *equality* between the two cases holds for any vectors at all — it is a property of the rotation.' },
        { text: 'The later pair scores higher, because the angles have grown.',
          why: 'Both angles grow by the same amount, so the angle *between* them — the only thing the dot product sees — is unchanged.' },
      ],
    },
    {
      id: 'predict-extrapolate',
      type: 'predict',
      prompt:
        '<p>A model uses <em>learned</em> position embeddings with a table of 2,048 rows. ' +
        'You feed it a 3,000-token document. What happens at token 2,049?</p>',
      answer: 'it fails - there is no embedding for that position',
      accept: (v) => /fail|error|crash|no( such)? (row|entry|embedding)|out of (range|bounds)|doesn'?t exist|nothing|undefined|can'?t/i.test(String(v)),
      why:
        '<p>There is no row 2,049, so the lookup fails — an index error, or a silent ' +
        'truncation if the harness clips first. This is the hard ceiling that makes learned ' +
        'embeddings unattractive: the context limit is baked into the parameter shapes. ' +
        'Sinusoidal and rotary encodings are *computed*, so they are at least defined at any ' +
        'position — though quality still degrades beyond the training length.</p>',
      placeholder: 'what goes wrong?',
    },
    {
      id: 'code-rope',
      type: 'code',
      prompt:
        '<p>Implement <code>rope(x, pos, base=10000)</code>: rotate consecutive pairs of ' +
        'dimensions <code>(x[0],x[1])</code>, <code>(x[2],x[3])</code>, … each by angle ' +
        '<code>pos / base**(i/d)</code>, where <code>i</code> is the index of the first ' +
        'element of the pair and <code>d = len(x)</code>.</p>' +
        '<p>Rotation of a point: <code>x\' = x·cos − y·sin</code>, ' +
        '<code>y\' = x·sin + y·cos</code>.</p>',
      starterSetup: 'import numpy as np\n',
      starter: `def rope(x, pos, base=10000):
    # Rotate each (even, odd) pair by an angle that grows with pos.
    pass
`,
      solution: `def rope(x, pos, base=10000):
    x = np.asarray(x, dtype=float)
    d = len(x)
    out = x.copy()
    for i in range(0, d - 1, 2):
        angle = pos / (base ** (i / d))
        c, s = np.cos(angle), np.sin(angle)
        out[i]     = x[i] * c - x[i+1] * s
        out[i+1]   = x[i] * s + x[i+1] * c
    return out
`,
      check: `
import numpy as np
x = np.array([1.0, 0.0, 0.0, 1.0])

r0 = np.asarray(rope(x, 0), dtype=float)
assert r0 is not None, "rope returned None — did you forget to return the result?"
assert np.allclose(r0, x), "at position 0 the angle is 0, so the vector must come back unchanged"

# Rotation preserves length.
r5 = np.asarray(rope(x, 5), dtype=float)
assert abs(np.linalg.norm(r5) - np.linalg.norm(x)) < 1e-9, (
    "rotation must not change the vector's length — check your sin/cos signs"
)

# The property the whole scheme exists for: the score depends only on the gap.
q = np.array([1.0, 0.5, -0.3, 0.8])
k = np.array([0.6, -0.2, 0.9, 0.1])
s1 = np.asarray(rope(q, 5), dtype=float) @ np.asarray(rope(k, 3), dtype=float)
s2 = np.asarray(rope(q, 9), dtype=float) @ np.asarray(rope(k, 7), dtype=float)
s3 = np.asarray(rope(q, 105), dtype=float) @ np.asarray(rope(k, 103), dtype=float)
assert abs(s1 - s2) < 1e-9 and abs(s1 - s3) < 1e-9, (
    f"same gap of 2 should give the same score, but got {s1:.6f}, {s2:.6f}, {s3:.6f} — "
    "check that both dimensions of each pair rotate by the SAME angle"
)

# A different gap must give a different score, or the function is doing nothing.
s4 = np.asarray(rope(q, 9), dtype=float) @ np.asarray(rope(k, 3), dtype=float)
assert abs(s1 - s4) > 1e-6, "a different gap should give a different score"

# THE FREQUENCY SCHEDULE MUST BE base**(i/d), NOT base**i.
# Every check above holds for ANY consistent per-pair schedule, so pin the actual
# numbers. With d=4 the second pair must rotate by pos/sqrt(10000) = pos/100.
got = np.asarray(rope(np.array([1.0, 0.0, 0.0, 1.0]), 1), dtype=float)
want = np.array([0.5403023059, 0.8414709848, -0.0099998333, 0.9999500004])
assert np.allclose(got, want, atol=1e-8), (
    "rope([1,0,0,1], 1) should be [0.5403023, 0.8414710, -0.0099998, 0.9999500], "
    f"but you returned [{got[0]:.7f}, {got[1]:.7f}, {got[2]:.7f}, {got[3]:.7f}]. "
    "If the last two are ~[-1e-08, 1.0] your exponent is base**i; it must be "
    "base**(i/d), so the wavelengths spread smoothly across the vector."
)
`,
      wrong: [
        {
          label: 'wrong frequency schedule: base**i instead of base**(i/d)',
          code: `def rope(x, pos, base=10000):
    x = np.asarray(x, dtype=float)
    d = len(x)
    out = x.copy()
    for i in range(0, d - 1, 2):
        angle = pos / (base ** i)
        c, s = np.cos(angle), np.sin(angle)
        out[i]     = x[i] * c - x[i+1] * s
        out[i+1]   = x[i] * s + x[i+1] * c
    return out
`,
        },
      ],
      why:
        '<p>Correct — including the relative-position property, which is the entire reason ' +
        'RoPE exists. Note that it emerged from the rotation itself; you did not write a ' +
        'single line about relative distance. That is what makes it elegant: the geometry ' +
        'does the work.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
