/* Chapter 13 — The transformer block.

   Assembles everything from chapters 3–12 into the unit that gets stacked.
   The framing is the residual stream, because that is the mental model that
   makes the rest of the course (and the interpretability literature) legible. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { blockDiagram } from '../viz/block.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'block';

const CELL_BLOCK = `import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def rms_norm(x, gain, eps=1e-6):
    """Rescale each token's vector to a consistent magnitude."""
    rms = np.sqrt((x ** 2).mean(axis=-1, keepdims=True) + eps)
    return x / rms * gain

def attention(X, Wq, Wk, Wv, Wo, n_heads):
    seq, d = X.shape
    dk = d // n_heads
    Q = (X @ Wq).reshape(seq, n_heads, dk).transpose(1, 0, 2)
    K = (X @ Wk).reshape(seq, n_heads, dk).transpose(1, 0, 2)
    V = (X @ Wv).reshape(seq, n_heads, dk).transpose(1, 0, 2)
    s = Q @ K.transpose(0, 2, 1) / np.sqrt(dk)
    s = np.where(np.triu(np.ones((seq, seq)), 1).astype(bool), -np.inf, s)
    h = softmax(s) @ V
    return h.transpose(1, 0, 2).reshape(seq, d) @ Wo

def gelu(x):
    return 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))

def block(X, p, n_heads=4):
    """One complete transformer block. Read the two lines that matter:"""
    X = X + attention(rms_norm(X, p["g1"]), p["Wq"], p["Wk"], p["Wv"], p["Wo"], n_heads)
    X = X + gelu(rms_norm(X, p["g2"]) @ p["W1"]) @ p["W2"]
    return X

rng = np.random.default_rng(0)
d, seq, hidden = 32, 6, 128
p = {
    "g1": np.ones(d), "g2": np.ones(d),
    "Wq": rng.normal(0, .1, (d, d)), "Wk": rng.normal(0, .1, (d, d)),
    "Wv": rng.normal(0, .1, (d, d)), "Wo": rng.normal(0, .1, (d, d)),
    "W1": rng.normal(0, .1, (d, hidden)), "W2": rng.normal(0, .1, (hidden, d)),
}

X = rng.normal(0, 1, (seq, d))
out = block(X, p)

print("in :", X.shape, "  out:", out.shape, " <- identical, which is why you can stack them")
print("how much the block changed the stream:", np.abs(out - X).mean().round(4))

# Stack four of them. Same function, four times.
Y = X
for _ in range(4):
    Y = block(Y, p)
print("after 4 blocks, drift from the input:", np.abs(Y - X).mean().round(4))`;

const CELL_RESIDUAL = `import numpy as np

# Why residual connections matter, measured.
# A deep stack of plain layers vs the same stack with x + f(x).

rng = np.random.default_rng(0)
d, depth = 64, 40
Ws = [rng.normal(0, 0.6 / np.sqrt(d), (d, d)) for _ in range(depth)]

def relu(x): return np.maximum(0, x)

x0 = rng.normal(0, 1, d)

plain = x0.copy()
resid = x0.copy()
plain_mag, resid_mag = [], []
for W in Ws:
    plain = relu(plain @ W)
    resid = resid + relu(resid @ W)
    plain_mag.append(np.linalg.norm(plain))
    resid_mag.append(np.linalg.norm(resid))

import viz
viz.line([
    {"label": "plain stack",    "values": plain_mag},
    {"label": "with residuals", "values": resid_mag},
], title="signal magnitude through 40 layers", xlabel="layer")

print("plain, after 40 layers   :", round(plain_mag[-1], 6))
print("residual, after 40 layers:", round(resid_mag[-1], 3))
print()
print("The plain stack's signal decays toward nothing — and gradients flowing")
print("back decay the same way. The residual path never shrinks: its local")
print("derivative is exactly 1, so the gradient always has a clear route home.")`;

const CELL_FFN = `import numpy as np

# Where are a model's parameters, actually?
d_model, n_heads, n_layers = 4096, 32, 32
d_ff = 4 * d_model                       # the usual ratio

attn_per_layer = 4 * d_model * d_model   # Wq, Wk, Wv, Wo
ffn_per_layer  = 2 * d_model * d_ff      # W1, W2

print(f"per layer:  attention {attn_per_layer:>14,}")
print(f"            feed-fwd  {ffn_per_layer:>14,}")
print()
total_attn = attn_per_layer * n_layers
total_ffn  = ffn_per_layer * n_layers
total = total_attn + total_ffn
print(f"whole model: attention {total_attn/1e9:5.2f}B   ({total_attn/total:.0%})")
print(f"             feed-fwd  {total_ffn/1e9:5.2f}B   ({total_ffn/total:.0%})")
print()
print("Attention gets all the attention. Two-thirds of the parameters are in")
print("the boring two-layer MLP that runs on each token independently.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Every piece is now on the table. Attention (chapters 10–11) moves
    information between tokens. A two-layer network (chapter 4) processes it.
    This chapter puts them together into the unit that gets stacked — and the
    <em>arrangement</em> turns out to matter as much as the parts.</p>

    <h2>The residual stream</h2>

    <p>Here is the framing that makes everything else click, and that most
    diagrams obscure.</p>

    <div class="note">
      <span class="note-title">One vector per token, running all the way through</span>
      <p>Think of a highway carrying one vector per token from the embedding
      layer to the output. Each sub-layer <strong>reads</strong> from that stream,
      computes something, and <strong>adds its result back</strong>.</p>
      <p>Nothing ever replaces the stream. Every layer is a correction to a
      running total — which means a layer with nothing useful to say can output
      near-zero and cost nothing.</p>
    </div>

    <p>Click the parts of the block below.</p>

    <div data-mount="diagram"></div>

    <p>Read the shape of it: <strong>branch, compute, add back</strong>, twice.
    Attention is the only step where tokens see each other; everything else
    treats each token entirely on its own.</p>

    <div data-tex-block="\\begin{aligned} x &\\leftarrow x + \\text{Attention}(\\text{Norm}(x)) \\\\ x &\\leftarrow x + \\text{FFN}(\\text{Norm}(x)) \\end{aligned}"></div>

    <h2>The whole block, in code</h2>

    <div data-mount="cell-block"></div>

    <p>Note the shapes: input and output are identical. That is the property that
    lets you stack the thing — a block is a function from a sequence of vectors to
    a sequence of vectors of the same size, so blocks compose. A large model is
    this function, applied 80 or 100 times, with different weights each time.</p>

    <h2>Why the residual connections are load-bearing</h2>

    <p>Chapter 6 showed gradients multiply along the path back, so a hundred
    small factors annihilate the signal. The residual path fixes this exactly:
    <span data-tex="\\partial(x + f(x))/\\partial x = 1 + \\partial f/\\partial x"></span>,
    so there is always a route home with local derivative 1.</p>

    <div data-mount="cell-residual"></div>

    <p>Run it. The plain stack's signal decays to essentially nothing after 40
    layers, and gradients flowing backwards decay identically. The residual
    version stays healthy. Before residual connections, networks beyond about 20
    layers simply could not be trained; afterwards, depth stopped being the
    limitation.</p>

    <h2>Normalisation, and where it goes</h2>

    <p>Because every layer adds to the stream, its magnitude grows steadily.
    Normalisation rescales the vector before each sub-layer reads it.</p>

    <p>The original transformer put it <em>after</em> the residual add
    ("post-norm"). Essentially every model since 2020 puts it <em>inside</em> the
    branch, before the sub-layer ("pre-norm"), because post-norm sits directly on
    the residual path and interferes with the clean gradient route — deep
    post-norm models need a learning-rate warm-up to train at all, and pre-norm
    ones largely do not.</p>

    <p>Most current models also use <strong>RMSNorm</strong>, which divides by the
    root-mean-square and skips the mean-subtraction that LayerNorm does. It is
    cheaper and works just as well, which is a fair summary of how a lot of this
    field progresses.</p>

    <h2>The part nobody talks about</h2>

    <div data-mount="cell-ffn"></div>

    <p>Attention gets the papers and the diagrams. But roughly
    <strong>two-thirds of a model's parameters</strong> live in the feed-forward
    layers — a plain two-layer MLP, applied to each token independently, with a
    hidden layer four times the model width.</p>

    <p>There is good evidence for what they are doing. Geva et al. (2021) showed
    the feed-forward layers behave like a key-value memory: the first matrix
    detects patterns in the incoming vector, and the second writes associated
    information back into the stream. If a model knows that Paris is in France,
    that fact most likely lives here rather than in an attention head.</p>

    <div class="note">
      <span class="note-title">A useful division of labour</span>
      <p><strong>Attention</strong> decides <em>what information a token should
      have</em>. <strong>Feed-forward</strong> decides <em>what to do with
      it</em>. Routing versus processing — and it is why models are described by
      both their depth and their width.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  const diagFig = figure({
    title: 'One transformer block',
    hint: 'click any part',
    caption:
      'The thick line is the residual stream. Each sub-layer branches off it, computes, and ' +
      'adds back at a <strong>+</strong>. Attention mixes across tokens; the feed-forward ' +
      'layer works on each token alone.',
    alt:
      'A vertical diagram. A thick line runs from bottom to top representing the residual ' +
      'stream. Two branches leave it: the first through a normalisation into multi-head ' +
      'attention, the second through another normalisation into a feed-forward network. ' +
      'Each branch rejoins the stream at a plus symbol. Clicking any component shows its ' +
      'formula and an explanation of why it is there.',
  });
  mount(article, 'diagram', diagFig);
  blockDiagram(diagFig.querySelector('.fig-body'), {});

  mount(article, 'cell-block', codeCell({ code: CELL_BLOCK, title: 'a complete transformer block' }).node);
  mount(article, 'cell-residual', codeCell({ code: CELL_RESIDUAL, title: 'residuals vs a plain stack' }).node);
  mount(article, 'cell-ffn', codeCell({ code: CELL_FFN, title: 'where the parameters actually are' }).node);

  mount(article, 'hood', underTheHood('Under the hood: pre-norm vs post-norm, GLU variants, and reading the stream', `
    <p><strong>Why pre-norm trains more easily.</strong> With post-norm the update
    is <span data-tex="x \\leftarrow \\text{Norm}(x + f(x))"></span>, so the
    normalisation sits <em>on</em> the residual path and the clean derivative-1
    route is broken. Xiong et al. (2020) showed that post-norm gradients at
    initialisation scale like <span data-tex="O(\\sqrt{\\ln d})"></span> per layer
    while pre-norm stays <span data-tex="O(1)"></span> — which is why post-norm
    transformers need a careful learning-rate warm-up and pre-norm ones mostly
    do not. The trade is real though: pre-norm models tend to under-use their
    deepest layers, since a layer can be ignored simply by outputting near-zero.
    Some recent models use both, or scale the residual branch.</p>

    <p><strong>The 4× ratio is convention, not theory.</strong>
    <span data-tex="d_{\\text{ff}} = 4 d_{\\text{model}}"></span> comes from the
    original paper and stuck. Gated variants changed the arithmetic:
    <strong>SwiGLU</strong> computes
    <span data-tex="(\\text{Swish}(xW_1) \\odot xW_3)W_2"></span>, using three
    matrices instead of two, so implementations scale the hidden width down by
    about 2/3 to keep the parameter count fixed. Shazeer's 2020 paper introducing
    these ends by attributing their success to "divine benevolence", which is an
    unusually honest way of saying nobody knows why they work better.</p>

    <p><strong>Reading the residual stream.</strong> Because every sub-layer only
    ever <em>adds</em>, the stream at any depth is the embedding plus the sum of
    every contribution so far. This makes the model unusually legible: you can
    isolate one head's contribution by subtracting it, or project the stream at
    an intermediate layer through the output embedding to see what the model
    would predict if it stopped there — the "logit lens". Predictions typically
    firm up in the middle layers and are refined afterwards. This decomposability
    is a direct consequence of the additive structure, and it is most of what
    modern interpretability work relies on.</p>

    <p><strong>Where the compute goes.</strong> Parameters are two-thirds
    feed-forward, but <em>runtime</em> depends on sequence length. Attention costs
    <span data-tex="O(n^2 d)"></span> and the feed-forward layer
    <span data-tex="O(n d^2)"></span>, so attention dominates once
    <span data-tex="n > d"></span>. For a 4096-wide model that crossover is at
    about 4,000 tokens — below it you are feed-forward-bound, above it
    attention-bound, and the right optimisation differs on each side.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2016,
      title: 'Deep Residual Learning for Image Recognition',
      authors: 'Kaiming He et al. — residual connections, from vision',
      url: 'https://arxiv.org/abs/1512.03385',
    },
    {
      year: 2016,
      title: 'Layer Normalization',
      authors: 'Jimmy Lei Ba, Jamie Ryan Kiros & Geoffrey Hinton',
      url: 'https://arxiv.org/abs/1607.06450',
    },
    {
      year: 2019,
      title: 'Root Mean Square Layer Normalization',
      authors: 'Biao Zhang & Rico Sennrich — RMSNorm',
      url: 'https://arxiv.org/abs/1910.07467',
    },
    {
      year: 2020,
      title: 'On Layer Normalization in the Transformer Architecture',
      authors: 'Ruibin Xiong et al. — why pre-norm trains without warm-up',
      url: 'https://arxiv.org/abs/2002.04745',
    },
    {
      year: 2021,
      title: 'Transformer Feed-Forward Layers Are Key-Value Memories',
      authors: 'Mor Geva et al. — what the two-thirds of parameters are doing',
      url: 'https://arxiv.org/abs/2012.14913',
    },
  ]));

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'same-shape',
      type: 'choice',
      prompt: '<p>Why must a transformer block output exactly the same shape it takes in?</p>',
      choices: [
        { text: 'So attention weights sum to 1.',
          why: 'That is softmax\'s doing, and it holds regardless of the block\'s output shape.' },
        { text: 'So blocks can be stacked — the output of one is the input of the next, for any depth.',
          correct: true,
          why: 'Right. A block is a function from (seq, d_model) to (seq, d_model), so it composes with itself. That is what lets a model be 32 or 80 or 120 identical layers, and what makes depth a free parameter rather than an architectural redesign.' },
        { text: 'Because the residual add requires it.',
          why: 'True, and a good observation — but it is the *reason* the design keeps shapes equal, not the *purpose*. The purpose is stackability.' },
        { text: 'To keep the parameter count constant.',
          why: 'Each block has its own separate parameters; nothing about shape constrains that count.' },
      ],
    },
    {
      id: 'residual-why',
      type: 'choice',
      prompt:
        '<p>What is the main thing residual connections do for training?</p>',
      choices: [
        { text: 'They reduce the number of parameters.',
          why: 'They add no parameters and remove none — the add is free.' },
        { text: 'They give the gradient a path whose local derivative is exactly 1, so it reaches early layers without decaying.',
          correct: true,
          why: 'Exactly. ∂(x + f(x))/∂x = 1 + ∂f/∂x, so even if the branch contributes almost nothing, the gradient still gets home undiminished. Run the code cell: 40 plain layers annihilate the signal, 40 residual layers do not. This is what made depth possible.' },
        { text: 'They let the model skip layers at inference to run faster.',
          why: 'Nothing is skipped — every layer runs. It is that each layer *may* contribute little without breaking anything.' },
        { text: 'They prevent overfitting.',
          why: 'Residual networks are generally *more* expressive and can overfit more readily. Regularisation is a separate concern.' },
      ],
    },
    {
      id: 'predict-params',
      type: 'predict',
      prompt:
        '<p>A model has <code>d_model = 1024</code> and <code>d_ff = 4096</code>. How many ' +
        'parameters are in <strong>one</strong> feed-forward layer (the two matrices, ignoring ' +
        'biases)?</p>',
      answer: '8388608',
      accept: (v) => {
        const n = parseFloat(String(v).replace(/[,_\s]/g, '').replace(/m(illion)?$/i, 'e6'));
        return Number.isFinite(n) && Math.abs(n - 8388608) / 8388608 < 0.02;
      },
      why:
        '<p><code>1024×4096 + 4096×1024 = 8,388,608</code>, about 8.4 million — per layer. ' +
        'Compare with attention\'s <code>4 × 1024² = 4.2M</code>. The feed-forward layer is ' +
        'twice the size, in every single block. "8.4M" or "~8 million" was accepted.</p>',
      placeholder: 'a number (commas ok)',
    },
    {
      id: 'code-block',
      type: 'code',
      prompt:
        '<p>Write <code>block(x, attn, ffn, norm)</code> implementing one <strong>pre-norm</strong> ' +
        'transformer block. <code>attn</code>, <code>ffn</code> and <code>norm</code> are ' +
        'functions of one argument.</p>' +
        '<p>Get the order right: normalise inside the branch, and add the sub-layer\'s output ' +
        'to the <em>un-normalised</em> stream.</p>',
      starterSetup: `import numpy as np
def norm(x):  return x / (np.sqrt((x**2).mean(axis=-1, keepdims=True)) + 1e-6)
def attn(x):  return x * 0.5          # stand-ins, so the structure is what's tested
def ffn(x):   return x * 0.25
`,
      starter: `def block(x, attn, ffn, norm):
    # pre-norm: x + sublayer(norm(x)), twice
    pass
`,
      solution: `def block(x, attn, ffn, norm):
    x = x + attn(norm(x))
    x = x + ffn(norm(x))
    return x
`,
      check: `
import numpy as np
x = np.array([[3.0, 4.0]])
out = block(x, attn, ffn, norm)
assert out is not None, "block returned None — did you forget to return x?"
out = np.asarray(out, dtype=float)
assert out.shape == x.shape, f"a block must preserve shape; got {out.shape} from {x.shape}"

expected = x + attn(norm(x))
expected = expected + ffn(norm(expected))
assert np.allclose(out, expected), (
    "the arithmetic does not match pre-norm. Check three things: normalise INSIDE the "
    "branch, add to the un-normalised stream, and feed the SECOND branch the already-"
    "updated x rather than the original."
)

# Post-norm would be norm(x + sublayer(x)) — make sure that is not what was written.
post = norm(x + attn(x)); post = norm(post + ffn(post))
assert not np.allclose(out, post), "that is post-norm — the normalisation belongs inside the branch"

# The residual must actually be present.
no_resid = ffn(norm(attn(norm(x))))
assert not np.allclose(out, no_resid), "you dropped the residual adds — the stream must carry x through"
`,
      why:
        '<p>Correct. Those two lines are the entire architecture — everything else in a large ' +
        'language model is this, repeated with different weights, wrapped in an embedding ' +
        'table at the bottom and a softmax at the top.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
