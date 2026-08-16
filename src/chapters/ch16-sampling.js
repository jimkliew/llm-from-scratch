/* Chapter 16 — Sampling and decoding.

   The model hands you a distribution. Everything after that is a choice, and
   the choice matters more than people expect. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { barChart } from '../viz/chart.js';
import { slider, segmented, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el, fmt } from '../core/dom.js';

const SLUG = 'sampling';

/* A plausible next-token distribution after "The capital of France is". */
const LOGITS = [
  { token: ' Paris', logit: 9.2 },
  { token: ' the', logit: 5.1 },
  { token: ' a', logit: 4.6 },
  { token: ' located', logit: 4.4 },
  { token: ' now', logit: 3.6 },
  { token: ' actually', logit: 3.2 },
  { token: ' Lyon', logit: 2.4 },
  { token: ' famous', logit: 2.1 },
  { token: ' quite', logit: 1.6 },
  { token: ' banana', logit: -1.4 },
  { token: ' xyzzy', logit: -3.1 },
];

const CELL_TEMP = `import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([9.2, 5.1, 4.6, 4.4, 3.6])
words  = ["Paris", "the", "a", "located", "now"]

for T in [0.1, 0.5, 1.0, 2.0, 10.0]:
    p = softmax(logits, T)
    bar = "  ".join(f"{w} {q:.1%}" for w, q in zip(words, p))
    print(f"T={T:<5} {bar}")

print()
print("T -> 0   : the top token takes everything (that is greedy decoding)")
print("T = 1    : the model's own beliefs, untouched")
print("T -> inf : everything becomes equally likely (pure noise)")
print()
print("Temperature divides the LOGITS before softmax, so it stretches or")
print("squashes the gaps between them. It is not a confidence dial —")
print("it is a contrast dial.")`;

const CELL_TOPK = `import numpy as np

def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

logits = np.array([9.2, 5.1, 4.6, 4.4, 3.6, 3.2, 2.4, 2.1, 1.6, -1.4, -3.1])
words = ["Paris","the","a","located","now","actually","Lyon","famous","quite","banana","xyzzy"]
p = softmax(logits)

def top_k(p, k):
    out = np.zeros_like(p)
    keep = np.argsort(p)[-k:]
    out[keep] = p[keep]
    return out / out.sum()

def top_p(p, thresh):
    order = np.argsort(p)[::-1]        # most likely first
    cum = np.cumsum(p[order])
    n = int(np.searchsorted(cum, thresh) + 1)   # smallest set clearing thresh
    out = np.zeros_like(p)
    out[order[:n]] = p[order[:n]]
    return out / out.sum(), n

print("full distribution:")
for w, q in sorted(zip(words, p), key=lambda x: -x[1])[:6]:
    print(f"   {w:>10} {q:6.2%}")

print()
print(f"tail mass (everything outside the top 5): {p[np.argsort(p)[:-5]].sum():.2%}")
print("Small — but there are thousands of such tokens in a real vocabulary,")
print("and their mass adds up. Sample 1000 tokens and you WILL hit one.")
print()
k5 = top_k(p, 5)
tp, n = top_p(p, 0.9)
print(f"top-k (k=5)   keeps 5 tokens,  P(banana) = {k5[9]:.1e}")
print(f"top-p (p=0.9) keeps {n} tokens,  P(banana) = {tp[9]:.1e}")`;

const CELL_GREEDY = `import numpy as np

# Why not always take the most likely token? Because the most likely
# CONTINUATION is not built from the most likely tokens, one at a time.
#
# A toy language: two paths from the start.
#
#   greedy step 1 picks "A" (0.6). Then it is stuck with a bad second step.
#   The overall best sequence starts with "B".

paths = {
    ("A",): 0.6, ("B",): 0.4,
    ("A", "x"): 0.6 * 0.2,     # 0.12
    ("A", "y"): 0.6 * 0.8,     # 0.48  -- but 'y' turns out to be a dead end
    ("B", "x"): 0.4 * 0.9,     # 0.36
    ("B", "y"): 0.4 * 0.1,     # 0.04
}
# ...and the third step, where the trap springs:
full = {
    ("A", "y", "1"): 0.48 * 0.05,
    ("B", "x", "1"): 0.36 * 0.95,
}

print("greedy picks A (0.60), then y (0.80), then is stuck:")
print(f"   P(A y 1) = {full[('A','y','1')]:.4f}")
print()
print("but the best whole sequence starts with the LESS likely first token:")
print(f"   P(B x 1) = {full[('B','x','1')]:.4f}")
print()
print(f"greedy is {full[('B','x','1')] / full[('A','y','1')]:.1f}x worse here.")
print("Greedy decoding is locally optimal and globally myopic. Beam search")
print("keeps several candidates alive to reduce this — at more compute.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Your model from chapter 15 does not produce text. It produces a
    <strong>probability for every token in the vocabulary</strong>, and then
    stops. Turning that into a word is a separate decision, made by your code,
    and it has a surprisingly large effect on what the system feels like.</p>

    <p>This chapter is that decision.</p>

    <h2>The obvious choice, and why it's wrong</h2>

    <p>Just take the most likely token every time — <strong>greedy
    decoding</strong>. It is deterministic, it is simple, and for open-ended
    text it is usually the worst option available.</p>

    <div data-mount="cell-greedy"></div>

    <p>Two separate problems. First, as the code shows, the highest-probability
    <em>token</em> at each step does not build the highest-probability
    <em>sequence</em> — a slightly worse first choice can open a much better
    continuation. Second, and more damaging in practice: greedy decoding
    produces text that is <strong>degenerate</strong>. It loops. Holtzman et al.
    (2019) found it repeating the same phrase indefinitely, because in a
    self-reinforcing sequence each repetition makes the next one more likely.</p>

    <div class="note">
      <span class="note-title">The counter-intuitive finding</span>
      <p>Human text is <em>not</em> the highest-probability text. When people
      write, they routinely choose words a model would rank fifth or twentieth.
      Text that maximises probability at every step reads as flat, repetitive
      and strange.</p>
      <p>So good generation is not about finding the most likely output. It is
      about sampling from the distribution in a way that keeps the plausible
      variety and cuts off the nonsense.</p>
    </div>

    <h2>Temperature</h2>

    <p>Divide the logits by a number before the softmax:</p>

    <div data-tex-block="p_i = \\frac{e^{z_i / T}}{\\sum_j e^{z_j / T}}"></div>

    <p>Dividing by a small <span data-tex="T"></span> stretches the gaps between
    logits, so the leader pulls away. Dividing by a large one squashes them
    together, flattening everything toward uniform.</p>

    <div data-mount="cell-temp"></div>

    <h2>Cutting off the tail</h2>

    <p>Temperature reshapes the <em>whole</em> distribution, including the
    absurd tail. A vocabulary of 100,000 tokens has a very long tail, and
    although each of those tokens is individually unlikely, together they hold
    real probability mass. Generate a thousand tokens and you will eventually
    draw one.</p>

    <p>Two standard fixes, and they differ in an important way:</p>

    <div class="two-col">
      <div class="card">
        <h4>Top-k</h4>
        <p>Keep the <strong>k most likely</strong> tokens, discard the rest,
        renormalise. Simple — but <em>k</em> is fixed, so it keeps 40 options
        even when the model is certain, and only 40 when it is genuinely torn
        between hundreds.</p>
      </div>
      <div class="card">
        <h4>Top-p (nucleus)</h4>
        <p>Keep the <strong>smallest set of tokens whose probability adds up
        to p</strong>. The size adapts: after "The capital of France is" it may
        keep one token; mid-sentence it may keep two hundred. This is what most
        systems use.</p>
      </div>
    </div>

    <div data-mount="cell-topk"></div>

    <h2>Try all three at once</h2>

    <p>Below is a realistic next-token distribution. Move the controls and watch
    which tokens survive.</p>

    <div data-mount="lab"></div>

    <p>Things worth doing here:</p>

    <ul>
      <li>Push temperature to <strong>0.1</strong>. Everything collapses onto
      "Paris" — you have reinvented greedy decoding.</li>
      <li>Push it to <strong>2.0</strong> with no cutoff. "xyzzy" becomes a real
      possibility. This is what "the model went off the rails" looks like
      mechanically.</li>
      <li>Set temperature <strong>2.0</strong> <em>and</em> top-p
      <strong>0.9</strong>. Varied, but the nonsense is gone — which is why
      these are used together rather than as alternatives.</li>
    </ul>

    <div class="note warn">
      <span class="note-title">When you want none of this</span>
      <p>For anything with a right answer — arithmetic, code, structured
      extraction, classification — sampling variety is a liability, not a
      feature. Set temperature to 0 and take the argmax. The degeneracy problem
      that makes greedy decoding bad for essays does not arise when the correct
      output is short and determined.</p>
      <p>Note that "temperature 0" is a special case rather than a real
      division: dividing by zero is undefined, so implementations detect it and
      switch to argmax.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-greedy', codeCell({ code: CELL_GREEDY, title: 'why greedy is myopic' }).node);
  mount(article, 'cell-temp', codeCell({ code: CELL_TEMP, title: 'temperature is a contrast dial' }).node);
  mount(article, 'cell-topk', codeCell({ code: CELL_TOPK, title: 'top-k and top-p' }).node);

  /* --- the interactive sampler ---------------------------------------------- */

  const labFig = figure({
    title: 'Reshaping a real distribution',
    hint: '"The capital of France is ___"',
    caption:
      'Bars are the probability of each token after temperature, top-k and top-p have been ' +
      'applied in that order. Tokens cut by a filter are removed entirely and the survivors ' +
      'are renormalised, so the remaining bars always sum to 1.',
    alt:
      'A bar chart of eleven candidate next tokens after the prompt "The capital of France ' +
      'is", with " Paris" far ahead. Sliders control temperature, top-k and top-p. Lowering ' +
      'temperature concentrates almost all probability on " Paris"; raising it flattens the ' +
      'distribution until implausible tokens such as " banana" and " xyzzy" become reachable. ' +
      'The top-k and top-p controls remove low-probability tokens outright, and a readout ' +
      'reports how many tokens survive and how much probability the top token holds.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');
  const chartHost = el('div');
  const readout = el('div', { class: 'readout' });
  const sampleOut = el('div', { class: 'readout', style: 'white-space:pre-wrap' }, 'press Sample');
  body.append(chartHost, readout);

  const state = { temp: 1.0, k: 0, p: 1.0 };

  function distribution() {
    const T = Math.max(0.01, state.temp);
    const scaled = LOGITS.map((d) => d.logit / T);
    const max = Math.max(...scaled);
    const exps = scaled.map((s) => Math.exp(s - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    let probs = exps.map((e) => e / sum);

    // Order matters, and matches what implementations actually do:
    // temperature, then top-k, then top-p.
    const idx = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);

    let allowed = new Set(idx);
    if (state.k > 0) allowed = new Set(idx.slice(0, state.k));

    if (state.p < 1) {
      const nucleus = new Set();
      let acc = 0;
      for (const i of idx) {
        if (!allowed.has(i)) continue;
        nucleus.add(i);
        acc += probs[i];
        if (acc >= state.p) break;
      }
      allowed = nucleus;
    }

    let kept = probs.map((v, i) => (allowed.has(i) ? v : 0));
    const z = kept.reduce((a, b) => a + b, 0) || 1;
    kept = kept.map((v) => v / z);
    return { probs: kept, allowed };
  }

  function redraw() {
    const { probs, allowed } = distribution();
    barChart(chartHost, {
      values: probs,
      labels: LOGITS.map((d) => d.token.trim()),
      title: 'P(next token)',
      highlight: 0,
      ylabel: 'probability',
    });
    const surviving = [...allowed].length;
    const top = Math.max(...probs);
    readout.innerHTML =
      `temperature <span class="hl">${fmt(state.temp, 2)}</span>   ` +
      `top-k <span class="hl">${state.k || 'off'}</span>   ` +
      `top-p <span class="hl">${fmt(state.p, 2)}</span>\n` +
      `${surviving} of ${LOGITS.length} tokens survive   ·   ` +
      `top token holds <span class="hl2">${fmt(top * 100, 1)}%</span>` +
      (probs[9] > 0.001 ? `   ·   <span class="hl2">"banana" is reachable at ${fmt(probs[9] * 100, 1)}%</span>` : '');
  }

  const tempSlider = slider({
    label: 'temperature', min: 0.1, max: 2.5, step: 0.05, value: 1,
    format: (v) => v.toFixed(2),
    onInput: (v) => { state.temp = v; redraw(); },
  });
  const kSlider = slider({
    label: 'top-k', min: 0, max: 11, step: 1, value: 0,
    format: (v) => (v === 0 ? 'off' : String(v)),
    onInput: (v) => { state.k = v; redraw(); },
  });
  const pSlider = slider({
    label: 'top-p', min: 0.1, max: 1, step: 0.01, value: 1,
    format: (v) => v.toFixed(2),
    onInput: (v) => { state.p = v; redraw(); },
  });

  function sample(n = 20) {
    const { probs } = distribution();
    const draws = [];
    for (let i = 0; i < n; i++) {
      const r = Math.random();
      let acc = 0;
      for (let j = 0; j < probs.length; j++) {
        acc += probs[j];
        if (r <= acc) { draws.push(LOGITS[j].token.trim()); break; }
      }
    }
    const counts = draws.reduce((m, t) => (m[t] = (m[t] || 0) + 1, m), {});
    sampleOut.textContent =
      `20 draws: ${draws.join(', ')}\n\n` +
      Object.entries(counts).sort((a, b) => b[1] - a[1])
        .map(([t, c]) => `${t} ×${c}`).join('   ');
  }

  body.append(
    el('div', { class: 'control-row' }, tempSlider.node, kSlider.node, pSlider.node),
    el('div', { class: 'control-row' },
      actionButton('Sample 20 times', () => sample(), { primary: true }),
      actionButton('Greedy (T→0)', () => {
        state.temp = 0.1; state.k = 0; state.p = 1;
        tempSlider.value = 0.1; kSlider.value = 0; pSlider.value = 1;
        redraw();
      }),
      actionButton('Creative but safe', () => {
        state.temp = 1.4; state.k = 0; state.p = 0.9;
        tempSlider.value = 1.4; kSlider.value = 0; pSlider.value = 0.9;
        redraw();
      }),
      actionButton('Off the rails', () => {
        state.temp = 2.4; state.k = 0; state.p = 1;
        tempSlider.value = 2.4; kSlider.value = 0; pSlider.value = 1;
        redraw();
      })),
    sampleOut,
  );
  redraw();

  mount(article, 'hood', underTheHood('Under the hood: beam search, repetition penalties, and what an API is doing', `
    <p><strong>Beam search</strong> keeps the <span data-tex="B"></span> most
    likely partial sequences at every step rather than one, and returns the best
    complete sequence. It genuinely finds higher-probability output — and for
    open-ended generation that makes the text <em>worse</em>, more repetitive and
    flatter, precisely because high-probability text is not human-like. It
    remains standard for translation and summarisation, where there is roughly
    one correct output and you want to find it.</p>

    <p><strong>Why the length bias.</strong> Sequence probability is a product of
    per-token probabilities, so every additional token multiplies by something
    less than 1. Longer sequences are always less probable, and beam search
    therefore favours short output unless you divide by length — usually
    <span data-tex="\\text{score} = \\log P / |y|^\\alpha"></span> with
    <span data-tex="\\alpha \\approx 0.6"></span>, a correction with no
    principled derivation that simply works.</p>

    <p><strong>Repetition penalties.</strong> A common patch divides the logit of
    any already-emitted token by a factor (typically 1.1–1.2) before the softmax.
    It is crude and can misfire badly — it punishes "the" as readily as it
    punishes a looping phrase — which is why nucleus sampling is generally
    preferred to leaning on it.</p>

    <p><strong>Min-p</strong>, a more recent alternative, keeps tokens whose
    probability is at least some fraction of the top token's. Where top-p
    measures cumulative mass, min-p scales its threshold with the model's
    confidence, which behaves better at high temperature.</p>

    <p><strong>What an API's parameters map to.</strong> The <code>temperature</code>
    and <code>top_p</code> fields you see in an inference API are exactly the
    operations above, applied server-side between the model's logits and the
    token it returns. Some providers now remove them: several of the newest
    models reject <code>temperature</code> and <code>top_p</code> outright,
    because their decoding is tuned as part of the model rather than left to the
    caller.</p>

    <p><strong>Determinism is not free even at temperature 0.</strong> Argmax is
    deterministic in exact arithmetic, but floating-point reductions on a GPU are
    not associative, and batching changes the order they happen in. Two identical
    requests can produce different logits in the last decimal places, and if two
    tokens are nearly tied that flips the argmax. "Temperature 0" means "no
    deliberate randomness", not "reproducible".</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2019,
      title: 'The Curious Case of Neural Text Degeneration',
      authors: 'Ari Holtzman et al. — nucleus sampling, and why likely text reads badly',
      url: 'https://arxiv.org/abs/1904.09751',
    },
    {
      year: 2018,
      title: 'Hierarchical Neural Story Generation',
      authors: 'Angela Fan, Mike Lewis & Yann Dauphin — top-k sampling',
      url: 'https://arxiv.org/abs/1805.04833',
    },
    {
      year: 2016,
      title: 'Google\'s Neural Machine Translation System',
      authors: 'Yonghui Wu et al. — the length-normalised beam search still used in translation',
      url: 'https://arxiv.org/abs/1609.08144',
    },
  ]));

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'temp-effect',
      type: 'choice',
      prompt: '<p>What does raising the temperature actually do to the logits?</p>',
      choices: [
        { text: 'It makes the model less confident in its predictions.',
          why: 'The model\'s predictions do not change at all — the logits are identical. Only what you do with them afterwards changes. This distinction matters: temperature is applied outside the model.' },
        { text: 'It divides them by a larger number, shrinking the gaps between them, so the softmax output moves toward uniform.',
          correct: true,
          why: 'Exactly. Because softmax responds to differences between logits, shrinking those differences flattens the result. It is a contrast dial on a fixed image, not a change to the image.' },
        { text: 'It adds random noise to them.',
          why: 'No noise is added. The randomness comes from sampling afterwards; temperature only reshapes what you sample from.' },
        { text: 'It makes the model consider more tokens before deciding.',
          why: 'The model computes a score for every token regardless. Temperature changes how those scores translate into probabilities.' },
      ],
    },
    {
      id: 'topk-vs-topp',
      type: 'choice',
      prompt:
        '<p>After "The capital of France is", the model is nearly certain. Why does top-p ' +
        'handle this better than top-k?</p>',
      choices: [
        { text: 'Top-p is faster to compute.',
          why: 'Top-p needs a sort and a cumulative sum, so it is marginally slower. Speed is not the argument.' },
        { text: 'Top-k always keeps exactly k tokens, so it keeps 39 bad options here; top-p keeps however few are needed to reach the mass threshold — possibly just one.',
          correct: true,
          why: 'Right. The size of the sensible candidate set varies enormously with context: sometimes one token, sometimes hundreds. A fixed k is wrong in both directions, while top-p adapts to the model\'s actual confidence. That adaptivity is the whole argument for nucleus sampling.' },
        { text: 'Top-p never excludes any token.',
          why: 'It excludes plenty — that is its purpose. It just decides *how many* to exclude based on the distribution.' },
        { text: 'Top-k does not work with temperature.',
          why: 'They compose fine, and are routinely used together.' },
      ],
    },
    {
      id: 'predict-greedy',
      type: 'predict',
      prompt:
        '<p>You are extracting a date from a document into a fixed JSON field. What ' +
        'temperature should you use?</p>',
      answer: '0',
      accept: (v) => /^0(\.0+)?$|zero|greedy|argmax|lowest/i.test(String(v).trim()),
      why:
        '<p><strong>0</strong> — greedy/argmax. There is exactly one correct answer, so ' +
        'variety is pure downside: every alternative sample is a chance to be wrong. The ' +
        'degeneracy that makes greedy decoding bad for essays needs a long open-ended ' +
        'generation to appear, and a date field has neither.</p>',
      placeholder: 'a number',
    },
    {
      id: 'code-topp',
      type: 'code',
      prompt:
        '<p>Implement <code>top_p(probs, p)</code>: return a new distribution keeping only ' +
        'the <strong>smallest set of highest-probability tokens whose total reaches ' +
        '<code>p</code></strong>, renormalised to sum to 1. Everything else must be exactly ' +
        'zero.</p>' +
        '<p>Careful with the boundary: the token that <em>crosses</em> the threshold is kept.</p>',
      starterSetup: `import numpy as np
probs = np.array([0.5, 0.25, 0.13, 0.07, 0.03, 0.02])
`,
      starter: `def top_p(probs, p):
    # Keep the fewest top tokens whose probability sums to at least p.
    pass
`,
      solution: `def top_p(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1]         # most likely first
    cum = np.cumsum(probs[order])
    n = int(np.searchsorted(cum, p) + 1)    # +1 keeps the crossing token
    n = min(n, len(probs))
    out = np.zeros_like(probs)
    out[order[:n]] = probs[order[:n]]
    return out / out.sum()
`,
      check: `
import numpy as np
r = top_p(probs, 0.9)
assert r is not None, "top_p returned None — did you forget to return the distribution?"
r = np.asarray(r, dtype=float)
assert abs(r.sum() - 1.0) < 1e-9, f"the result must sum to 1, yours sums to {r.sum()}"

# 0.5 + 0.25 + 0.13 = 0.88 < 0.9, so the 4th token (0.07) is needed and kept.
assert np.count_nonzero(r) == 4, (
    f"expected 4 surviving tokens for p=0.9, got {np.count_nonzero(r)} — the token that "
    "crosses the threshold must be KEPT, not dropped"
)
assert r[4] == 0 and r[5] == 0, "the two least likely tokens should be zeroed"
assert abs(r[0] - 0.5/0.95) < 1e-9, "survivors must be renormalised by their own total"

# A tight threshold keeps only the leader.
one = np.asarray(top_p(probs, 0.4), dtype=float)
assert np.count_nonzero(one) == 1 and abs(one[0] - 1.0) < 1e-9, (
    "with p below the top token's own probability, only that token should survive, at 100%"
)

# p = 1.0 must keep everything.
allk = np.asarray(top_p(probs, 1.0), dtype=float)
assert np.count_nonzero(allk) == len(probs), "p=1.0 should keep every token"
assert np.allclose(allk, probs), "p=1.0 should leave the distribution unchanged"
`,
      wrong: [
        {
          label: 'drops the token that crosses the threshold',
          code: `def top_p(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1]
    cum = np.cumsum(probs[order])
    n = int(np.searchsorted(cum, p))
    out = np.zeros_like(probs)
    out[order[:n]] = probs[order[:n]]
    return out / out.sum()
`,
        },
        {
          label: 'forgets to renormalise',
          code: `def top_p(probs, p):
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(probs)[::-1]
    cum = np.cumsum(probs[order])
    n = int(np.searchsorted(cum, p) + 1)
    out = np.zeros_like(probs)
    out[order[:n]] = probs[order[:n]]
    return out
`,
        },
      ],
      why:
        '<p>Correct, including the boundary. Dropping the crossing token instead of keeping ' +
        'it is the standard off-by-one here, and at <code>p</code> below the top token\'s own ' +
        'probability it leaves you with an empty set and a division by zero.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
