/* Chapter 9 — Predicting the next token.

   States the task precisely, builds a working counting model, shows exactly
   where it breaks, and hands the broken part to chapter 10. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { barChart } from '../viz/chart.js';
import { trainNgram, nextDistribution, generate, tokenize, CORPUS } from '../viz/langmodel.js';
import { slider, segmented, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el, fmt } from '../core/dom.js';

const SLUG = 'language-model';

const CELL_BIGRAM = `from collections import defaultdict, Counter

text = ("the cat sat on the mat . the cat ran away . "
        "the dog sat on the rug . the dog ran away . the cat slept .")
tokens = text.split()

# Count what follows what.
follows = defaultdict(Counter)
for a, b in zip(tokens, tokens[1:]):
    follows[a][b] += 1

# Turn counts into probabilities.
def distribution(word):
    counts = follows[word]
    total = sum(counts.values())
    return {w: c / total for w, c in counts.most_common()}

for word in ["the", "cat", "sat"]:
    d = distribution(word)
    print(f"after {word!r}:")
    for w, p in d.items():
        print(f"    {p:5.1%}  {w}")
    print()

# That is a language model. A small, bad one — but the task is exactly the
# task GPT performs. The difference is entirely in HOW the numbers are computed.`;

const CELL_SOFTMAX = `import numpy as np

# A real model doesn't produce probabilities directly. It produces raw scores —
# "logits" — one per token in the vocabulary, any real number at all.
logits = np.array([2.0, 1.0, 0.1, -0.5])
words  = ["mat", "rug", "cat", "helicopter"]

def softmax(x, temperature=1.0):
    x = x / temperature
    x = x - x.max()            # subtract the max: prevents exp() overflowing
    e = np.exp(x)
    return e / e.sum()

p = softmax(logits)
for w, l, prob in zip(words, logits, p):
    print(f"{w:>12}  logit {l:5.1f}  ->  {prob:6.2%}")

print("\\nsums to", p.sum())
print()
print("Softmax does two jobs: every output is positive, and they add to 1.")
print("It also EXAGGERATES — a small lead in logits becomes a large lead in")
print("probability, because exp() grows so fast.")`;

const CELL_LOSS = `import numpy as np

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

# Training asks: what probability did the model give the token that ACTUALLY
# came next? Cross-entropy loss is the negative log of that number.
vocab = ["mat", "rug", "cat", "helicopter"]
correct = 0                      # the real next word was "mat"

for name, logits in [
    ("confident and right", np.array([5.0, 0.0, 0.0, 0.0])),
    ("unsure",              np.array([1.0, 0.9, 0.8, 0.7])),
    ("confident and wrong", np.array([0.0, 5.0, 0.0, 0.0])),
]:
    p = softmax(logits)
    loss = -np.log(p[correct])
    print(f"{name:>22}: P(mat)={p[correct]:6.2%}  loss={loss:6.3f}")

print()
print("Being confidently wrong is punished enormously — the log of a tiny")
print("number is a large negative. That asymmetry is what teaches calibration.")`;

const CELL_GEN = `import random
from collections import defaultdict, Counter

text = ("the cat sat on the mat and the cat was happy . "
        "the dog sat on the rug and the dog was happy . "
        "the cat chased the mouse and the mouse ran away . "
        "the child fed the cat and the child fed the dog .")

follows = defaultdict(Counter)
tokens = text.split()
for a, b in zip(tokens, tokens[1:]):
    follows[a][b] += 1

random.seed(0)
word = "the"
out = [word]
for _ in range(24):
    options = follows[word]
    if not options:
        break
    words, counts = zip(*options.items())
    word = random.choices(words, weights=counts)[0]
    out.append(word)

print(" ".join(out))
print()
print("Locally fine, globally nonsense. Each pair of words is plausible")
print("because each pair was observed. Nothing connects word 3 to word 15.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Everything so far has been machinery. Here is the actual job:</p>

    <div class="note">
      <span class="note-title">The task, precisely</span>
      <p>Given a sequence of tokens, output a <strong>probability for every token
      in the vocabulary</strong> being the next one.</p>
      <div data-tex-block="P(x_t \\mid x_1, x_2, \\ldots, x_{t-1})"></div>
      <p>Not a word. Not an answer. A hundred thousand numbers that sum to 1.</p>
    </div>

    <p>That is the whole of what a language model does. Everything else —
    answering questions, writing code, using tools — is this, run repeatedly,
    with the output fed back in.</p>

    <h2>The simplest model that works</h2>

    <p>You do not need a neural network to do this. You can just count.</p>

    <div data-mount="cell-bigram"></div>

    <p>Count what follows what, divide by the total, and you have a real
    probability distribution. This is a <strong>bigram model</strong>, and it
    performs exactly the task defined above.</p>

    <h2>Try it</h2>

    <p>Below is that model, trained on a small corpus. Pick a context and see
    what it expects next.</p>

    <div data-mount="lab"></div>

    <p>Press <em>Generate</em> a few times. The output has a distinctive quality:
    every adjacent pair is fine, and the whole is nonsense. Of course it is — the
    model is <em>only</em> looking at the previous word or two. It has no idea a
    sentence started.</p>

    <h2>From scores to probabilities</h2>

    <p>Real models do not count. They compute a raw score for every token — a
    <strong>logit</strong> — which can be any number at all. Turning those into
    probabilities is the job of the softmax.</p>

    <div data-tex-block="p_i = \\frac{e^{z_i / T}}{\\sum_j e^{z_j / T}}"></div>

    <div data-mount="cell-softmax"></div>

    <p>Exponentiate everything (making it positive), then divide by the total
    (making it sum to 1). The <span data-tex="T"></span> is temperature, and
    chapter 15 is about what it does. You will meet softmax again immediately —
    it is also the heart of attention.</p>

    <h2>How the model is scored</h2>

    <p>Training needs a loss. The question is simple: <em>what probability did
    the model assign to the token that actually came next?</em></p>

    <div data-tex-block="L = -\\log p_{\\text{correct}}"></div>

    <div data-mount="cell-loss"></div>

    <div class="note">
      <span class="note-title">Which logarithm?</span>
      <p><strong>The natural log</strong> — base <span data-tex="e"></span>, about
      2.718. That is what <code>log</code> means everywhere in this course and in
      essentially all machine-learning code: Python's <code>np.log</code>,
      PyTorch's <code>torch.log</code>, and the <span data-tex="\\log"></span> in
      every paper you will read.</p>
      <p>If you punch <code>log</code> into a calculator you will usually get base
      10 instead, and every number below will look wrong. The unit of loss under
      natural log is called a <strong>nat</strong>; under base 2 it would be a
      <strong>bit</strong>. They differ by a constant factor
      (<span data-tex="1 \\text{ nat} \\approx 1.44 \\text{ bits}"></span>), so
      nothing conceptual changes — but the numbers do.</p>
    </div>

    <p>This is <strong>cross-entropy loss</strong>. Assign 100% to the right token
    and the loss is 0. Assign 1% and the loss is
    <span data-tex="-\\ln(0.01) = 4.6"></span>. Assign a probability approaching
    zero to something that then happens and the loss approaches infinity — which
    is exactly the pressure you want, because it teaches the model never to be
    certain about something it cannot know.</p>

    <h2>Why counting stops working</h2>

    <div data-mount="cell-gen"></div>

    <p>The bigram model fails for a reason worth stating precisely, because the
    fix defines the rest of this course.</p>

    <p>You might think: use more context. A trigram model, or a 10-gram. But the
    number of possible contexts grows as <span data-tex="V^n"></span> — with a
    50,000-token vocabulary, there are <span data-tex="1.25 \\times 10^{14}"></span>
    possible trigrams. Almost every context you ever meet will have been observed
    <strong>zero times</strong>. Counting cannot generalise; it can only look
    things up.</p>

    <div class="note warn">
      <span class="note-title">The two problems any real model must solve</span>
      <ol style="margin:.4rem 0 0">
        <li><strong>Generalisation.</strong> "The cat sat on the ___" and "A feline
        rested upon the ___" should inform each other. To a counter they share
        nothing. Embeddings (chapter 8) are the first half of the answer:
        similar words have similar vectors, so similar contexts land in similar
        places.</li>
        <li><strong>Long, selective context.</strong> Predicting the last word of a
        long paragraph might depend on its <em>first</em> word and nothing in
        between. A fixed window either misses it or drowns in irrelevance.</li>
      </ol>
      <p style="margin-bottom:0">The second problem is the harder one, and
      <strong>attention</strong> is the answer. That is the next chapter.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-bigram', codeCell({ code: CELL_BIGRAM, title: 'a language model, by counting' }).node);
  mount(article, 'cell-softmax', codeCell({ code: CELL_SOFTMAX, title: 'logits → probabilities' }).node);
  mount(article, 'cell-loss', codeCell({ code: CELL_LOSS, title: 'cross-entropy: how wrong were you?' }).node);
  mount(article, 'cell-gen', codeCell({ code: CELL_GEN, title: 'generating from a bigram model' }).node);

  /* --- the interactive n-gram model ------------------------------------------ */

  const labFig = figure({
    title: 'A counting language model',
    hint: 'choose a context, see what it expects',
    caption:
      'Bars are the model\'s probability for each possible next token, given the context. ' +
      'Raise the order to condition on more words and the predictions sharpen — until the ' +
      'context has been seen too few times to say anything, which happens almost immediately.',
    alt:
      'Controls select the model order (unigram, bigram or trigram) and a context phrase. ' +
      'A bar chart shows the probability the model assigns to each possible next token. ' +
      'A Generate button samples repeatedly to produce a sentence, which reads as locally ' +
      'plausible and globally incoherent. Raising the order makes predictions sharper but ' +
      'causes many contexts to have never been observed at all.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');
  const chartHost = el('div');
  const infoEl = el('div', { class: 'readout' });
  const genEl = el('div', {
    class: 'readout',
    style: 'white-space:pre-wrap;min-height:2.6em',
  }, 'press Generate');

  const state = { order: 2, context: 'the cat' };
  let model = trainNgram(CORPUS, state.order);

  function refresh() {
    const ctxTokens = tokenize(state.context);
    const dist = nextDistribution(model, ctxTokens);

    if (!dist.entries.length) {
      chartHost.replaceChildren(el('p', { class: 'fig-hint' },
        'This context was never observed in the corpus, so the model has nothing to say. ' +
        'That is the sparsity problem, live.'));
      infoEl.innerHTML = `context <span class="hl2">"${dist.context || '(none)'}"</span> — seen 0 times`;
      return;
    }

    const top = dist.entries.slice(0, 12);
    barChart(chartHost, {
      values: top.map((e) => e.p),
      labels: top.map((e) => e.token),
      title: `P(next | "${dist.context}")`,
      highlight: 0,
      ylabel: 'probability',
    });
    infoEl.innerHTML =
      `context <span class="hl">"${dist.context}"</span> seen <span class="hl">${dist.seen}</span> times   ` +
      `· ${dist.entries.length} distinct continuations   ` +
      `· most likely: <span class="hl2">${top[0].token}</span> at ${fmt(top[0].p * 100, 1)}%`;
  }

  const orderPicker = segmented({
    label: 'model order',
    value: 2,
    options: [
      { value: 1, label: 'unigram' },
      { value: 2, label: 'bigram' },
      { value: 3, label: 'trigram' },
    ],
    onChange: (v) => {
      state.order = v;
      model = trainNgram(CORPUS, v);
      refresh();
    },
  });

  const ctxInput = el('input', {
    class: 'text-input', type: 'text', value: state.context,
    'aria-label': 'Context words',
  });
  ctxInput.addEventListener('input', () => { state.context = ctxInput.value; refresh(); });

  const tempSlider = slider({
    label: 'temperature (for generation)',
    min: 0.2, max: 2, step: 0.05, value: 1,
    format: (v) => v.toFixed(2),
  });

  const genBtn = actionButton('Generate', () => {
    const { tokens: out, deadEnd } = generate(model, tokenize(state.context), {
      length: 28,
      temperature: tempSlider.value,
    });
    genEl.textContent =
      out.join(' ').replace(/ ([.,!?;])/g, '$1') +
      (deadEnd >= 0 ? '\n\n(stopped — ran into a context it had never seen)' : '');
  }, { primary: true });

  body.append(
    el('div', { class: 'control-row' }, orderPicker.node, tempSlider.node),
    el('label', { class: 'control-label' }, el('span', {}, 'context')),
    ctxInput,
    chartHost,
    infoEl,
    el('div', { class: 'control-row' }, genBtn,
      actionButton('Reset', () => { ctxInput.value = 'the cat'; state.context = 'the cat'; refresh(); })),
    genEl,
  );
  refresh();

  /* --- under the hood ----------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: perplexity, entropy, and the smoothing era', `
    <p><strong>Perplexity.</strong> The standard measure of a language model is
    the exponential of its average cross-entropy:</p>
    <div data-tex-block="\\text{PPL} = \\exp\\!\\left(-\\frac{1}{N}\\sum_{i=1}^{N} \\log p(x_i \\mid x_{<i})\\right)"></div>
    <p>It has a genuinely useful reading: <em>how many options was the model
    effectively choosing between at each step?</em> A perplexity of 1 is perfect
    prediction; a perplexity equal to the vocabulary size means the model learned
    nothing. Good models on English are in the low tens. Note that perplexity is
    only comparable between models sharing a tokenizer — a different tokenizer
    changes what a "step" is.</p>

    <p><strong>Shannon got here first.</strong> His 1948 paper defined entropy and
    gave <span data-tex="n"></span>-gram approximations to English. The famous
    experiment came three years later: in <em>Prediction and Entropy of Printed
    English</em> (1951), Shannon had people guess successive letters of a text and
    used their success rate to bound the entropy of English at roughly
    <strong>0.6 to 1.3 bits per character</strong>.</p>

    <p>Two things are worth stating precisely, because the number is often quoted
    carelessly. The <em>true entropy rate</em> of English is a floor on what any
    model can achieve; Shannon's experiment is an <em>estimate</em> of where that
    floor sits, derived from human predictors, and later work (Cover &amp; King,
    1978) put it nearer 1.3. Modern character-level models report figures below 1
    bit/char, which is not a paradox — it means the human-derived estimate was
    loose, not that the floor was broken.</p>

    <p>What has entirely survived is the framing: language modelling <em>is</em>
    compression, and a better model is a better compressor.</p>

    <p><strong>The smoothing era.</strong> Before neural language models, decades
    of work went into the zero-count problem — Laplace smoothing, Good–Turing,
    Katz back-off, and Kneser–Ney, which is still a strong baseline. All of them
    are principled ways to reserve probability mass for things you have not seen.
    Every one is a workaround for the fact that counting cannot generalise, and
    they were made largely obsolete by learned representations, which generalise
    natively because similar contexts have similar vectors.</p>

    <p><strong>Why cross-entropy and not accuracy.</strong> Accuracy — did the
    argmax match? — is a step function: almost everywhere flat, so its gradient is
    zero almost everywhere and it cannot train anything. Cross-entropy is smooth
    and rewards <em>moving probability mass in the right direction</em> even when
    the top prediction doesn't change. It also happens to be exactly the negative
    log-likelihood, so minimising it is maximum likelihood estimation, with all
    the statistical guarantees that brings.</p>

    <p><strong>The self-supervision insight.</strong> Cross-entropy on the next
    token needs no labels — the text <em>is</em> the label. That is what makes
    training on trillions of tokens of ordinary internet text possible at all, and
    it is the single economic fact that made large language models happen.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 1948,
      title: 'A Mathematical Theory of Communication',
      authors: 'Claude Shannon — entropy, and language modelling as compression',
      url: 'https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf',
    },
    {
      year: 1951,
      title: 'Prediction and Entropy of Printed English',
      authors: 'Claude Shannon — the letter-guessing experiment, and the 0.6–1.3 bits/char estimate',
      url: 'https://archive.org/details/bstj30-1-50',
    },
    {
      year: 2003,
      title: 'A Neural Probabilistic Language Model',
      authors: 'Yoshua Bengio et al. — learned embeddings to beat the sparsity problem',
      url: 'https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf',
    },
    {
      year: 1999,
      title: 'An Empirical Study of Smoothing Techniques for Language Modeling',
      authors: 'Stanley Chen & Joshua Goodman — the state of the art before neural models',
      url: 'https://aclanthology.org/P96-1041/',
    },
  ]));

  /* --- exercises -------------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'what-output',
      type: 'choice',
      prompt: '<p>When you give a language model a prompt, what does it produce?</p>',
      choices: [
        { text: 'The single most likely next word.',
          why: 'That is what a sampler might *choose* afterwards, but the model itself outputs the whole distribution. Picking one is a separate step, and chapter 15 shows that always picking the top one gives noticeably worse text.' },
        { text: 'A probability for every token in the vocabulary.',
          correct: true,
          why: 'Right — typically 100,000 or so numbers summing to 1, one per token. Everything downstream (sampling, temperature, top-p) operates on that distribution. The model never "chooses" anything.' },
        { text: 'A sentence.',
          why: 'A sentence comes from running the model many times, appending each sampled token. One forward pass produces one distribution.' },
        { text: 'A yes/no answer about whether the text is valid.',
          why: 'That is a classifier. A language model assigns probabilities over continuations.' },
      ],
    },
    {
      id: 'sparsity',
      type: 'choice',
      prompt:
        '<p>Why not just use a 10-gram model — condition on the previous nine words — instead ' +
        'of a bigram?</p>',
      choices: [
        { text: 'It would be too slow to count.',
          why: 'Counting is cheap and parallel. The problem shows up at prediction time, not training time.' },
        { text: 'The number of possible contexts explodes, so nearly every context you meet has been seen zero times and the model has nothing to say.',
          correct: true,
          why: 'Exactly. With a 50,000-token vocabulary there are 50,000⁹ possible 9-word contexts — vastly more than atoms in the observable universe. You will essentially never see a context twice. That is the sparsity problem, and it is why counting had to be replaced rather than scaled.' },
        { text: '10-gram models are less accurate on the training data.',
          why: 'They are *more* accurate on training data — that is part of the trouble. They memorise it and generalise to nothing.' },
        { text: 'Longer contexts contain too much irrelevant information.',
          why: 'Selecting relevant context is a genuine problem, and attention solves it — but it is not what stops n-grams. Sparsity does.' },
      ],
    },
    {
      id: 'predict-loss',
      type: 'predict',
      prompt:
        '<p>A model assigns probability <code>0.5</code> to the token that actually came next. ' +
        'What is the cross-entropy loss for that token, to two decimal places?</p>',
      answer: '0.69',
      accept: (v) => {
        const n = parseFloat(String(v).replace(/[^\d.]/g, ''));
        return Number.isFinite(n) && Math.abs(n - 0.693) < 0.02;
      },
      why:
        '<p><code>-log(0.5) = 0.693</code>. Useful anchors: probability 1.0 → loss 0; ' +
        '0.5 → 0.69; 0.1 → 2.30; 0.01 → 4.61. Note that loss is measured in nats here ' +
        '(natural log). Reported training losses around 2 mean the model is putting roughly ' +
        '13% on the correct token — which sounds poor until you remember it is choosing ' +
        'from 100,000.</p>',
      placeholder: 'e.g. 1.23',
    },
    {
      id: 'code-softmax',
      type: 'code',
      prompt:
        '<p>Implement <code>softmax(logits)</code> so it is <strong>numerically stable</strong> — ' +
        'it must not overflow on large inputs.</p>' +
        '<p>The trick: subtracting a constant from every logit leaves the result unchanged ' +
        '(the constant cancels between numerator and denominator), so subtract the maximum ' +
        'before exponentiating.</p>',
      starterSetup: 'import numpy as np\n',
      starter: `def softmax(logits):
    # Turn raw scores into probabilities that sum to 1, without overflowing.
    pass
`,
      solution: `def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    shifted = logits - logits.max()      # cancels out, but prevents overflow
    e = np.exp(shifted)
    return e / e.sum()
`,
      check: `
import numpy as np
p = softmax(np.array([2.0, 1.0, 0.1]))
assert p is not None, "softmax returned None — did you forget to return anything?"
p = np.asarray(p, dtype=float)
assert abs(p.sum() - 1.0) < 1e-9, f"probabilities must sum to 1, yours sum to {p.sum()}"
assert np.all(p > 0), "every probability must be positive"
assert p[0] > p[1] > p[2], "a larger logit must get a larger probability"
assert abs(p[0] - 0.6590) < 1e-3, f"expected P(first) around 0.659, got {p[0]:.4f}"

# The stability test: the SAME logits shifted up by 1000. Mathematically this
# must give an identical answer; naively it overflows to inf and returns nan.
big = np.asarray(softmax(np.array([1002.0, 1001.0, 1000.1])), dtype=float)
assert np.all(np.isfinite(big)), (
    "your softmax produced inf or nan on large logits — subtract the maximum before exp()"
)
assert abs(big.sum() - 1.0) < 1e-9, "must still sum to 1 on large logits"
assert np.allclose(big, p, atol=1e-9), (
    "adding a constant to every logit must leave the probabilities unchanged"
)

# Subtracting the MINIMUM also passes everything above, and is still broken:
# it shifts the largest logit UP, so exp() overflows exactly when it matters.
wide = np.asarray(softmax(np.array([1000.0, 0.0])), dtype=float)
assert np.all(np.isfinite(wide)), (
    "inf or nan on [1000, 0] — if you subtracted the minimum instead of the maximum, "
    "the largest logit is unchanged at 1000 and exp(1000) overflows. Subtract the max."
)
assert abs(wide[0] - 1.0) < 1e-9 and wide[1] < 1e-300, (
    f"softmax([1000, 0]) should be essentially [1, 0], got {wide}"
)
`,
      wrong: [
        {
          label: 'no shift at all — overflows',
          code: `def softmax(logits):
    e = np.exp(np.asarray(logits, dtype=float))
    return e / e.sum()
`,
        },
        {
          label: 'subtracts the minimum instead of the maximum',
          code: `def softmax(logits):
    logits = np.asarray(logits, dtype=float)
    e = np.exp(logits - logits.min())
    return e / e.sum()
`,
        },
      ],
      why:
        '<p>Correct — and the large-logit test is the real one. <code>exp(1000)</code> is ' +
        'infinity in float64, so the naive version returns <code>nan</code> and silently ' +
        'poisons everything downstream. Note that subtracting the <em>minimum</em> is not a ' +
        'substitute: it leaves the largest logit untouched, which is precisely the one that ' +
        'overflows. Every production softmax subtracts the max.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
