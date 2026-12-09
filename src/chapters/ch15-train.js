/* Chapter 15 — Train one yourself.

   The payoff. A complete transformer — forward, backward, and Adam — in about
   a hundred lines of NumPy, gradient-checked against finite differences and
   then trained in the reader's own browser until it produces English.

   The cells share a namespace and are meant to be run in order. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'train';
const NS = 'train';

const CELL_DATA = `import numpy as np

# ---- the corpus -----------------------------------------------------------
# Deliberately tiny and repetitive, so a model this small can actually learn
# it in a few seconds. The mechanism is identical at a trillion tokens.
TEXT = ("the cat sat on the mat . the cat ran to the dog . "
        "the dog sat on the rug . a cat and a dog ran . "
        "the man ran to the cat . the cat sat on the dog . ") * 12

# ---- the tokenizer (chapter 8, at its simplest: one token per character) ---
chars = sorted(set(TEXT))
V     = len(chars)
stoi  = {c: i for i, c in enumerate(chars)}
itos  = {i: c for c, i in stoi.items()}
data  = np.array([stoi[c] for c in TEXT])

# ---- hyperparameters ------------------------------------------------------
T, D, HID, B = 16, 32, 64, 32     # context, width, ffn width, batch
rng = np.random.default_rng(0)

print(f"vocabulary : {V} characters -> {''.join(chars)!r}")
print(f"corpus     : {len(TEXT)} characters = {len(data)} tokens")
print(f"model      : context {T}, width {D}, ffn {HID}")

def randn(*shape):
    # He initialisation (chapter 5), so activations neither vanish nor explode.
    return rng.normal(0, (2.0 / shape[0]) ** 0.5, shape)

P = {
    "tok":  randn(V, D),   "pos": randn(T, D),          # embeddings (ch 9, 13)
    "g1":   np.ones(D),                                  # RMSNorm gain (ch 14)
    "Wq":   randn(D, D),   "Wk":  randn(D, D),           # attention  (ch 11)
    "Wv":   randn(D, D),   "Wo":  randn(D, D),
    "g2":   np.ones(D),
    "W1":   randn(D, HID), "W2":  randn(HID, D),         # feed-forward (ch 5)
    "g3":   np.ones(D),
    "Wout": randn(D, V),                                 # back to vocabulary
}
n_params = sum(v.size for v in P.values())
print(f"parameters : {n_params:,}")

MASK = np.triu(np.ones((T, T), dtype=bool), 1)           # causal mask (ch 12)`;

const CELL_FORWARD = `def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def rmsnorm(x, g, eps=1e-5):
    r = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x / r * g, (x / r, r)

def forward(idx, targets=None):
    """idx: (batch, time) token ids.  Everything from chapters 9-14, in order."""
    b, t = idx.shape
    c = {"idx": idx}

    x = P["tok"][idx] + P["pos"][:t]                 # look up, add position

    # ---- attention sub-layer -------------------------------------------
    xn, c["c1"] = rmsnorm(x, P["g1"]); c["xn"] = xn
    q = xn @ P["Wq"]; k = xn @ P["Wk"]; v = xn @ P["Wv"]
    c["q"], c["k"], c["v"] = q, k, v

    s = q @ k.transpose(0, 2, 1) / np.sqrt(D)        # scores  (ch 11)
    s = np.where(MASK[:t, :t], -1e9, s)              # no peeking at the future
    p = softmax(s); c["p"] = p
    ao = p @ v; c["ao"] = ao
    x2 = x + ao @ P["Wo"]; c["x2"] = x2              # residual add (ch 14)

    # ---- feed-forward sub-layer ----------------------------------------
    xn2, c["c2"] = rmsnorm(x2, P["g2"]); c["xn2"] = xn2
    hpre = xn2 @ P["W1"]; c["hpre"] = hpre
    h = np.maximum(0, hpre); c["h"] = h
    x3 = x2 + h @ P["W2"]; c["x3"] = x3              # residual add

    # ---- back out to vocabulary ----------------------------------------
    xn3, c["c3"] = rmsnorm(x3, P["g3"]); c["xn3"] = xn3
    logits = xn3 @ P["Wout"]; c["logits"] = logits   # (batch, time, vocab)

    if targets is None:
        return logits, c

    pr = softmax(logits)
    n = b * t
    loss = -np.log(pr.reshape(n, V)[np.arange(n), targets.reshape(n)] + 1e-12).mean()
    c["pr"], c["targets"] = pr, targets
    return loss, c

def get_batch(n=B):
    i = rng.integers(0, len(data) - T - 1, n)
    return (np.stack([data[j:j+T]     for j in i]),
            np.stack([data[j+1:j+T+1] for j in i]))

xb, yb = get_batch(4)
loss0, _ = forward(xb, yb)
print(f"loss before any training : {loss0:.4f}")
print(f"loss if it guessed uniformly at random: {np.log(V):.4f}")
print()
print("Higher than random, because the weights are random rather than uniform.")
print("That is the number we now have to push down.")`;

const CELL_BACKWARD = `# THE DENSEST CELL IN THE COURSE. Read the legend, then skim the code.
#
# You do not need to follow every line to continue. This is chapter 7's chain
# rule applied mechanically to every operation in the forward pass, in reverse
# order. It is long because the forward pass was long, not because it is deep.
#
# HOW TO READ IT — one convention explains almost everything:
#
#   d<name>   means "the gradient of the loss with respect to <name>", i.e.
#             "if I nudge <name> up a little, how much does the loss change?"
#             So dx is for x, dq is for the queries, dlogits is for the logits.
#
#   G[...]    collects the gradient for a PARAMETER (something we will update).
#   d...      is a gradient for an INTERMEDIATE value (something we only pass
#             further back).
#
# Each block reads the same way: take the gradient arriving from above, and
# hand each input its share. That is the whole chapter-7 rule, repeated.
#
#   dlogits -> dx3 -> ffn -> dao -> attention (dp, ds, dq, dk, dv) -> dtok
#   \_____________________ backwards through the block ___________________/

def d_rmsnorm(dy, cache, g):
    xhat, r = cache
    dg = (dy * xhat).reshape(-1, xhat.shape[-1]).sum(0)
    dxhat = dy * g
    dx = (dxhat - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / r
    return dx, dg

def backward(c):
    """Chapter 7, applied to every operation above, in reverse."""
    b, t, _ = c["logits"].shape
    n = b * t
    G = {}

    # softmax + cross-entropy collapse to (predicted - actual). See ch 7.
    dlogits = c["pr"].copy()
    dlogits.reshape(n, V)[np.arange(n), c["targets"].reshape(n)] -= 1.0
    dlogits /= n

    G["Wout"] = c["xn3"].reshape(-1, D).T @ dlogits.reshape(-1, V)
    dx3, G["g3"] = d_rmsnorm(dlogits @ P["Wout"].T, c["c3"], P["g3"])

    # ---- feed-forward -----------------------------------------------------
    G["W2"] = c["h"].reshape(-1, HID).T @ dx3.reshape(-1, D)
    dhpre = (dx3 @ P["W2"].T) * (c["hpre"] > 0)          # ReLU gate
    G["W1"] = c["xn2"].reshape(-1, D).T @ dhpre.reshape(-1, HID)
    dfrom_mlp, G["g2"] = d_rmsnorm(dhpre @ P["W1"].T, c["c2"], P["g2"])
    dx2 = dx3 + dfrom_mlp                                # the residual splits

    # ---- attention --------------------------------------------------------
    G["Wo"] = c["ao"].reshape(-1, D).T @ dx2.reshape(-1, D)
    dao = dx2 @ P["Wo"].T
    dp = dao @ c["v"].transpose(0, 2, 1)
    dv = c["p"].transpose(0, 2, 1) @ dao
    ds = c["p"] * (dp - (dp * c["p"]).sum(-1, keepdims=True))   # softmax grad
    ds = np.where(MASK[:t, :t], 0.0, ds) / np.sqrt(D)
    dq = ds @ c["k"]
    dk = ds.transpose(0, 2, 1) @ c["q"]

    G["Wq"] = c["xn"].reshape(-1, D).T @ dq.reshape(-1, D)
    G["Wk"] = c["xn"].reshape(-1, D).T @ dk.reshape(-1, D)
    G["Wv"] = c["xn"].reshape(-1, D).T @ dv.reshape(-1, D)
    dxn = dq @ P["Wq"].T + dk @ P["Wk"].T + dv @ P["Wv"].T
    dfrom_attn, G["g1"] = d_rmsnorm(dxn, c["c1"], P["g1"])
    dx = dx2 + dfrom_attn                                # residual splits again

    G["pos"] = dx.sum(0)
    G["tok"] = np.zeros_like(P["tok"])
    # np.add.at scatters rows back into the embedding table by index. Plain
    # G["tok"][idx] += dx would be WRONG when a token appears twice: it writes
    # once instead of accumulating. .at adds every occurrence.
    np.add.at(G["tok"], c["idx"].reshape(-1), dx.reshape(-1, D))
    return G

# ---- prove it is right ----------------------------------------------------
# Never trust a hand-written backward pass. Compare against the slow-but-
# obviously-correct numerical gradient from chapter 7, on a few random entries.
xb, yb = get_batch(4)
loss, c = forward(xb, yb)
G = backward(c)

print("checking analytic gradients against finite differences:")
h = 1e-5
worst = 0.0
for name in ["Wq", "Wk", "Wv", "Wo", "W1", "W2", "Wout", "g1", "g2", "g3", "tok", "pos"]:
    A = P[name]
    where = tuple(rng.integers(0, s) for s in A.shape)
    old = A[where]
    A[where] = old + h; lp, _ = forward(xb, yb)
    A[where] = old - h; lm, _ = forward(xb, yb)
    A[where] = old
    num = (lp - lm) / (2 * h)
    ana = G[name][where]
    rel = abs(num - ana) / max(1e-12, abs(num) + abs(ana))
    worst = max(worst, rel)
    print(f"  {name:5}  numerical {num: .3e}   analytic {ana: .3e}   rel err {rel:.1e}")

print()
print(f"worst relative error: {worst:.1e}", "-> the backward pass is correct."
      if worst < 1e-5 else "-> something is wrong!")`;

const CELL_TRAIN = `import viz, asyncio, time

# ---- Adam (chapter 6's 'under the hood', now for real) --------------------
m  = {k: np.zeros_like(v) for k, v in P.items()}
vv = {k: np.zeros_like(v) for k, v in P.items()}
lr, STEPS = 0.003, 800    # Adam likes small steps: 0.05 stalls near loss 1.0
losses = []

t0 = time.time()
for step in range(1, STEPS + 1):
    xb, yb = get_batch(B)
    loss, c = forward(xb, yb)
    G = backward(c)
    losses.append(float(loss))

    for k in P:
        m[k]  = 0.9   * m[k]  + 0.1   * G[k]
        vv[k] = 0.999 * vv[k] + 0.001 * G[k] ** 2
        mhat  = m[k]  / (1 - 0.9   ** step)
        vhat  = vv[k] / (1 - 0.999 ** step)
        P[k] -= lr * mhat / (np.sqrt(vhat) + 1e-8)

    # Redraw every so often, and hand control back to the browser so the page
    # stays responsive and the chart actually animates.
    if step % 25 == 0:
        viz.line(losses, label="loss", title=f"training — step {step}", xlabel="step")
        await asyncio.sleep(0)

print(f"trained {STEPS} steps in {time.time()-t0:.1f}s")
final = np.mean(losses[-50:])
print(f"loss: {losses[0]:.3f}  ->  {final:.3f}")
print()
print(f"A cross-entropy of {final:.2f} nats means the model puts about")
print(f"{np.exp(-final):.0%} of its probability on the correct next character,")
print(f"out of {V} possibilities. Random guessing would be {1/V:.0%}.")`;

const CELL_SAMPLE = `def generate(prompt="the ", n=120, temperature=0.6):
    ctx = np.array([[stoi[ch] for ch in prompt]])
    out = prompt
    for _ in range(n):
        logits, _ = forward(ctx[:, -T:])        # only the last T tokens fit
        probs = softmax(logits[0, -1] / temperature)
        nxt = rng.choice(V, p=probs)            # sample (chapter 16)
        out += itos[nxt]
        ctx = np.concatenate([ctx, [[nxt]]], axis=1)
    return out

for temp in [0.3, 0.6, 1.0]:
    print(f"temperature {temp}:")
    print("  " + repr(generate(temperature=temp, n=90)))
    print()

print("It has learned words, spaces and full stops from raw characters.")
print("Nobody told it what a word is.")`;

const CELL_INSPECT = `import viz

# What did the attention head actually learn to do?
prompt = "the cat sat on "
ids = np.array([[stoi[ch] for ch in prompt]])
_, c = forward(ids)

labels = [repr(ch)[1:-1] for ch in prompt]
viz.heatmap(c["p"][0], rows=labels, cols=labels,
            title="attention in the trained model (row attends to column)")

print("Rows are lower-triangular — the causal mask, visible.")
print()
# Which position does each token lean on most?
for i, ch in enumerate(prompt):
    row = c["p"][0][i][:i+1]
    j = int(np.argmax(row))
    print(f"  {ch!r:5} at {i:2} attends most to {prompt[j]!r} at {j:2}  ({row[j]:.0%})")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Everything is now on the table. Tokenizers, embeddings, attention,
    masking, position, residuals, normalisation, feed-forward layers, softmax,
    cross-entropy, backpropagation, Adam.</p>

    <p>This chapter puts all of it together into a working transformer, in about
    a hundred lines of NumPy, and trains it in your browser until it writes
    English. No frameworks. Nothing hidden.</p>

    <div class="note">
      <span class="note-title">Run these in order</span>
      <p>Unlike every other chapter, the cells below share one Python session and
      build on each other — like a notebook. Run them top to bottom. If a cell
      complains that a name is not defined, run the one above it first.</p>
    </div>

    <h2>1. The data</h2>

    <p>A character-level model, on a corpus small enough that a model this size
    can actually learn it. Real models differ in scale, not in method.</p>

    <div data-mount="cell-data"></div>

    <h2>2. The forward pass</h2>

    <p>Read this against the block diagram from chapter 14. Every line has a
    chapter behind it, and the comments say which.</p>

    <div data-mount="cell-forward"></div>

    <p>The loss starts <em>above</em> <span data-tex="\\ln V"></span>, the value
    for guessing uniformly. Random weights are worse than knowing nothing — they
    are confidently wrong in arbitrary directions.</p>

    <h2>3. The backward pass — and proof that it's right</h2>

    <p>This is the part people get wrong, silently. A backward pass with a sign
    error or a missing transpose still runs, still produces plausible-looking
    numbers, and trains to a mediocre result you then blame on your
    hyperparameters.</p>

    <p>So don't trust it. <strong>Check it.</strong> Chapter 7 gave us a
    slow-but-obviously-correct way to compute any gradient; use it on a handful
    of random entries and compare.</p>

    <div data-mount="cell-backward"></div>

    <p>Relative errors around <span data-tex="10^{-10}"></span> mean the analytic
    gradient agrees with finite differences to floating-point precision. This is
    the standard technique, and it is how every framework's autograd is tested.</p>

    <div class="note warn">
      <span class="note-title">Try breaking it</span>
      <p>Delete <code>/ np.sqrt(D)</code> from the <code>ds</code> line in
      <code>backward</code> and re-run. Every other check still passes; only
      <code>Wq</code> and <code>Wk</code> go wrong. That is exactly how subtle
      these bugs are — and why the check is worth the twenty lines.</p>
    </div>

    <h2>4. Train it</h2>

    <p>Press Run. It takes a few seconds, and the loss curve updates as it
    goes.</p>

    <div data-mount="cell-train"></div>

    <p>That curve is the same shape as the one for a model a million times
    larger: a fast initial drop as it learns character frequencies, then a slower
    grind as it learns which characters follow which.</p>

    <h2>5. Listen to it</h2>

    <div data-mount="cell-sample"></div>

    <p>It has learned words. It has learned that spaces separate them, that
    full stops end sentences, and which letters follow which. From characters,
    with no dictionary and no grammar — only "predict the next one", six hundred
    times.</p>

    <p>Notice what temperature does, which is chapter 16's subject. Once the model
    is this well fitted all three settings read cleanly, but lower temperatures
    stick closer to the most frequent phrasings while 1.0 wanders further. Stop
    training early — say 200 steps — and the difference becomes dramatic: at 1.0
    it invents non-words, at 0.3 it repeats itself.</p>

    <h2>6. Look inside</h2>

    <p>The attention head started random. What does it do now?</p>

    <div data-mount="cell-inspect"></div>

    <p>The matrix is lower-triangular — the causal mask, showing up as a fact
    about the trained model rather than as a line of code. And the head has
    learned real positional structure, typically leaning on recent characters,
    because in a corpus like this the previous two or three characters carry
    almost all the information.</p>

    <h2>What changes at scale</h2>

    <p>Your model has under ten thousand parameters. A frontier model has hundreds
    of billions. What is actually different?</p>

    <div class="two-col">
      <div class="card">
        <h4>Bigger, and more of them</h4>
        <p><code>D</code> goes from 32 to 8,192. One block becomes 80. One head
        becomes 64. The code barely changes — a loop over blocks.</p>
      </div>
      <div class="card">
        <h4>Tokens, not characters</h4>
        <p>A 15-character vocabulary becomes 100,000+ BPE tokens, so each step
        carries far more meaning.</p>
      </div>
      <div class="card">
        <h4>Vastly more data</h4>
        <p>Under two thousand characters becomes trillions of tokens. This is the
        single biggest difference, and the reason the results feel different in
        kind.</p>
      </div>
      <div class="card">
        <h4>Engineering</h4>
        <p>Distributed across thousands of GPUs, mixed precision, FlashAttention,
        gradient checkpointing. All of it in service of running <em>exactly these
        equations</em> faster.</p>
      </div>
    </div>

    <div class="note">
      <span class="note-title">The honest summary</span>
      <p>There is no additional idea. Nothing in a frontier model is
      conceptually absent from the hundred lines you just ran. The difference is
      scale, data, and an enormous amount of engineering — and the fact that
      those turn out to be sufficient is the most surprising empirical result in
      the field.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  // All six cells share one Python session (created lazily on the first Run),
  // so they compose like a notebook.
  mount(article, 'cell-data', codeCell({
    code: CELL_DATA, title: '1 — data and parameters', nsKey: NS,
  }).node);
  mount(article, 'cell-forward', codeCell({
    code: CELL_FORWARD, title: '2 — the forward pass', nsKey: NS,
  }).node);
  mount(article, 'cell-backward', codeCell({
    code: CELL_BACKWARD, title: '3 — backward, verified against finite differences', nsKey: NS,
  }).node);
  mount(article, 'cell-train', codeCell({
    code: CELL_TRAIN, title: '4 — train it (a few seconds)', nsKey: NS,
  }).node);
  mount(article, 'cell-sample', codeCell({
    code: CELL_SAMPLE, title: '5 — generate', nsKey: NS,
  }).node);
  mount(article, 'cell-inspect', codeCell({
    code: CELL_INSPECT, title: '6 — what the head learned', nsKey: NS,
  }).node);

  mount(article, 'hood', underTheHood('Under the hood: what a real training run adds', `
    <p><strong>Why Adam and not plain SGD.</strong> The parameters here have
    wildly different gradient scales — embedding rows are updated only when their
    character appears, while <span data-tex="W_{\\text{out}}"></span> is updated
    every step. Adam's per-parameter normalisation by a running estimate of
    gradient magnitude is what lets one learning rate serve all of them. Swap in
    plain SGD at the same rate and it trains far worse; try it.</p>

    <p><strong>The learning-rate schedule you are missing.</strong> Real runs
    warm up linearly for the first ~1% of steps and then decay on a cosine to
    near zero. Warm-up exists because Adam's second-moment estimate is unreliable
    early on, and a large step taken on a bad estimate can push the model
    somewhere it never recovers from. At 600 steps you can get away without it;
    at 600,000 you cannot.</p>

    <p><strong>Gradient clipping.</strong> One bad batch can produce a gradient
    orders of magnitude larger than usual, and a single Adam step on it can
    destroy hours of training. Production runs clip the global gradient norm to
    around 1.0. It is one line, and it is the difference between a run that
    finishes and a run that spikes to NaN at hour forty.</p>

    <p><strong>Where the memory goes.</strong> Adam keeps two extra tensors per
    parameter, so optimiser state alone is twice the model size. Add activations
    saved for the backward pass — which scale with batch × sequence × width ×
    depth — and training a model typically needs 12–20× the memory of merely
    running it. This is why inference runs on hardware that training could not
    use.</p>

    <p><strong>Weight tying.</strong> Many models share one matrix between the
    input embedding and the output projection, on the grounds that both map
    between vocabulary space and model space. It saves
    <span data-tex="V \\times d"></span> parameters — often 5–10% of a small
    model — and usually costs nothing. Your model keeps them separate, which is
    clearer to read.</p>

    <p><strong>What the loss number means.</strong> Cross-entropy in nats
    converts to perplexity by exponentiating: a loss of 0.4 is a perplexity of
    about 1.5, meaning the model is effectively choosing between 1.5 options at
    each character. Frontier models on general text sit near 2.0 nats per token —
    but tokens carry far more information than characters, so the numbers are not
    comparable across tokenizers.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2017,
      title: 'Attention Is All You Need',
      authors: 'Ashish Vaswani et al. — the architecture you just implemented',
      url: 'https://arxiv.org/abs/1706.03762',
    },
    {
      year: 2019,
      title: 'Language Models are Unsupervised Multitask Learners (GPT-2)',
      authors: 'Alec Radford et al. — the same code, scaled',
      url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf',
    },
    {
      year: 2022,
      title: 'nanoGPT',
      authors: 'Andrej Karpathy — the best next step: the same model, in PyTorch, trained on real data',
      url: 'https://github.com/karpathy/nanoGPT',
    },
  ]));

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'gradcheck',
      type: 'choice',
      prompt:
        '<p>Why check the analytic gradient against finite differences, when finite ' +
        'differences are the slow method we abandoned in chapter 7?</p>',
      choices: [
        { text: 'Because finite differences are more accurate.',
          why: 'They are less accurate — they suffer truncation and round-off error, which is why the comparison uses a relative tolerance rather than demanding equality.' },
        { text: 'Because a wrong backward pass still runs and still trains, just worse — so nothing else will tell you it is broken.',
          correct: true,
          why: 'Exactly. There is no exception, no crash, no obviously wrong output — just a model that underperforms for reasons you will blame on hyperparameters. Finite differences are too slow for training but perfectly affordable on six random entries, which makes them the ideal test oracle.' },
        { text: 'To measure how fast the backward pass is.',
          why: 'It measures correctness, not speed.' },
        { text: 'Because NumPy\'s matrix multiply is unreliable.',
          why: 'NumPy is fine. It is the hand-written chain of transposes and sums that needs verifying.' },
      ],
    },
    {
      id: 'loss-meaning',
      type: 'predict',
      prompt:
        '<p>After training, the loss is about <code>0.4</code> nats. Roughly what probability ' +
        'is the model assigning to the correct next character? (Remember: loss = −ln p.)</p>',
      answer: '0.67',
      accept: (v) => {
        const s = String(v).replace(/%/g, '');
        const n = parseFloat(s);
        if (!Number.isFinite(n)) return false;
        const p = n > 1 ? n / 100 : n;
        return Math.abs(p - 0.670) < 0.06;
      },
      why:
        '<p><code>p = e^(−0.4) ≈ 0.67</code>, about <strong>67%</strong>. Out of 27 possible ' +
        'characters, the model is putting two-thirds of its confidence on the right one. ' +
        'Exponentiating a cross-entropy loss to recover a probability is a habit worth ' +
        'having — it turns an abstract training curve into something you can reason about.</p>',
      placeholder: 'a probability or percentage',
    },
    {
      id: 'code-generate',
      type: 'code',
      prompt:
        '<p>Write <code>top_k_sample(probs, k, rng)</code>: keep only the <code>k</code> ' +
        'highest-probability entries, renormalise so they sum to 1, and return a sampled ' +
        'index. Everything outside the top <code>k</code> must have zero chance.</p>' +
        '<p>This is the sampling strategy chapter 16 covers, and it is what stops a model ' +
        'from occasionally picking something absurd.</p>',
      starterSetup: `import numpy as np
probs = np.array([0.4, 0.3, 0.2, 0.05, 0.03, 0.02])
`,
      starter: `def top_k_sample(probs, k, rng):
    # Zero out everything except the k largest, renormalise, then sample.
    pass
`,
      solution: `def top_k_sample(probs, k, rng):
    probs = np.asarray(probs, dtype=float)
    keep = np.argsort(probs)[-k:]          # indices of the k largest
    trimmed = np.zeros_like(probs)
    trimmed[keep] = probs[keep]
    trimmed = trimmed / trimmed.sum()      # renormalise to a valid distribution
    return int(rng.choice(len(probs), p=trimmed))
`,
      check: `
import numpy as np
rng = np.random.default_rng(0)

seen = set(top_k_sample(probs, 2, rng) for _ in range(400))
assert seen, "top_k_sample returned nothing"
assert seen <= {0, 1}, (
    f"with k=2 only the two most likely indices (0 and 1) may ever be returned, but got {sorted(seen)}"
)
assert seen == {0, 1}, f"with k=2 both of the top two should be reachable, only saw {sorted(seen)}"

# k=1 must be deterministic.
only = set(top_k_sample(probs, 1, rng) for _ in range(50))
assert only == {0}, f"with k=1 it must always return the single most likely index 0, got {sorted(only)}"

# k = len(probs) must leave the distribution untouched, so rare items still appear.
allk = [top_k_sample(probs, len(probs), rng) for _ in range(4000)]
assert 5 in allk, "with k = vocabulary size nothing should be excluded, but the rarest index never appeared"

# The renormalisation has to actually happen: with k=2 the ratio of 0s to 1s
# should follow 0.4:0.3, not 0.4:0.3 scaled against the untrimmed total.
counts = np.bincount([top_k_sample(probs, 2, rng) for _ in range(6000)], minlength=2)
ratio = counts[0] / counts[1]
assert abs(ratio - 4/3) < 0.12, (
    f"expected roughly a 4:3 split between indices 0 and 1, got {ratio:.2f} — "
    "did you renormalise the trimmed probabilities so they sum to 1?"
)

# THE rng ARGUMENT MUST BE USED. Sampling from the global np.random passes every
# statistical check above, but makes the function unreproducible — and an
# unreproducible sampler is one you can never debug.
a = [top_k_sample(probs, 3, np.random.default_rng(1234)) for _ in range(30)]
b = [top_k_sample(probs, 3, np.random.default_rng(1234)) for _ in range(30)]
assert a == b, (
    "two freshly seeded generators with the same seed must produce the same draws. "
    "Use the rng argument that was passed in (rng.random(), rng.choice(...)), not "
    "np.random.* — the global generator ignores the seed you were given."
)
`,
      wrong: [
        {
          label: 'forgets to renormalise',
          code: `def top_k_sample(probs, k, rng):
    probs = np.asarray(probs, dtype=float)
    keep = np.argsort(probs)[-k:]
    trimmed = np.zeros_like(probs)
    trimmed[keep] = probs[keep]
    return int(rng.choice(len(probs), p=trimmed))
`,
        },
        {
          label: 'keeps the k SMALLEST instead of the largest',
          code: `def top_k_sample(probs, k, rng):
    probs = np.asarray(probs, dtype=float)
    keep = np.argsort(probs)[:k]
    trimmed = np.zeros_like(probs)
    trimmed[keep] = probs[keep]
    trimmed = trimmed / trimmed.sum()
    return int(rng.choice(len(probs), p=trimmed))
`,
        },
      ],
      wrong: [
        {
          label: 'ignores the rng argument, so results are unreproducible',
          code: `def top_k_sample(probs, k, rng):
    idx = np.argsort(probs)[::-1][:k]
    p = probs[idx]
    p = p / p.sum()
    return int(np.random.choice(idx, p=p))
`,
        },
      ],
      why:
        '<p>Correct. Add this to <code>generate</code> above and the output gets noticeably ' +
        'cleaner at high temperature: temperature reshapes the whole distribution, while ' +
        'top-k removes the tail outright. Chapter 16 is about when you want each.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
