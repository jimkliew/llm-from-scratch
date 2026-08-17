/* Chapter 17 — Scaling and pretraining.

   The chapter that explains why the field looks the way it does. The technical
   content of chapters 11–15 was largely settled by 2017; what changed after
   that was scale, and the discovery that scale behaves predictably.

   Two things must land here, and they pull in opposite directions:
     · scaling laws are astonishingly regular, which is why anyone dares spend
       a hundred million dollars on a single training run
     · they are power laws, which means diminishing returns are guaranteed and
       "emergence" is a much more contested idea than headlines suggest
*/

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { breakthroughFigure } from '../viz/breakthrough.js';
import { neighbours } from './index.js';

const SLUG = 'scaling';
const NS = 'scaling';

const CELL_LAW = `import numpy as np
import viz

# The Chinchilla-style fit: loss falls as a POWER LAW in model size.
#
#     L(N) = A / N**alpha  +  E
#
# N     = parameters
# alpha ~ 0.34 (empirical)
# E     = irreducible loss — the entropy of language itself. You never beat it.

A, alpha, E = 406.4, 0.34, 1.69      # Hoffmann et al. 2022, model-size term

N = np.logspace(6, 12, 60)           # a million to a trillion parameters
L = A / N**alpha + E

viz.line([
    {"label": "loss", "values": L.tolist()},
    {"label": "irreducible floor", "values": [E]*len(N)},
], title="loss vs model size (log-spaced from 1e6 to 1e12 params)",
   xlabel="index over 1e6 .. 1e12 parameters")

print("params        loss     gap above the floor")
for n in [1e6, 1e8, 1e9, 1e10, 1e11, 1e12]:
    l = A / n**alpha + E
    print(f"{n:>9.0e}   {l:7.3f}   {l - E:7.3f}")

print()
print("Every 10x in parameters buys a FIXED subtraction, not a fixed fraction.")
print("That is what a power law feels like: reliable, and relentlessly")
print("diminishing. The floor E is the entropy of the text itself.")`;

const CELL_CHINCHILLA = `import numpy as np

# Given a fixed compute budget, how big should the model be?
#
# Compute (FLOPs) for a transformer training run is approximately
#     C = 6 * N * D
# N = parameters, D = training tokens. The 6 is 2 for the forward pass and
# 4 for the backward pass, per parameter per token.
#
# So for a fixed C you may pick a big model on few tokens, or a small model
# on many. Chinchilla's finding: the best split is roughly D = 20 * N.

def loss(N, D):
    """Hoffmann et al. 2022, equation 4."""
    return 1.69 + 406.4 / N**0.34 + 410.7 / D**0.28

C = 1e23                       # a fixed budget, roughly a 2022-era large run

print("  params        tokens   tokens/param     loss")
best = None
for N in np.logspace(8.5, 11.5, 13):
    D = C / (6 * N)
    l = loss(N, D)
    star = ""
    if best is None or l < best[2]:
        best, star = (N, D, l), ""
    print(f"{N:>9.2e}   {D:>9.2e}   {D/N:>10.1f}   {l:7.4f}")

print()
print(f"best: {best[0]:.2e} params on {best[1]:.2e} tokens "
      f"({best[1]/best[0]:.0f} tokens per parameter)")
print()
print("This is why GPT-3 (175B params, 300B tokens -> 1.7 tokens/param) was")
print("badly undertrained, and why Chinchilla (70B params, 1.4T tokens) beat it")
print("using the SAME compute. A 2.5x smaller model that was actually fed.")`;

const CELL_COST = `# What it costs, in the only units that matter: chips and time.

def flops(N, D):
    return 6 * N * D

def gpu_years(N, D, tflops=400, utilisation=0.4):
    """tflops = peak throughput of one accelerator; utilisation is realistic MFU."""
    seconds = flops(N, D) / (tflops * 1e12 * utilisation)
    return seconds / (3600 * 24 * 365)

runs = [
    ("our chapter-15 model",      9_760,        50_000),
    ("GPT-2 (2019)",          1_500_000_000,  10_000_000_000),
    ("GPT-3 (2020)",        175_000_000_000, 300_000_000_000),
    ("Chinchilla (2022)",    70_000_000_000, 1_400_000_000_000),
]

print(f"{'run':<24}{'FLOPs':>10}{'GPU-years':>12}{'~2048 chips':>14}")
for name, N, D in runs:
    f = flops(N, D)
    y = gpu_years(N, D)
    print(f"{name:<24}{f:>10.1e}{y:>12.1f}{y/2048*365:>12.1f} d")

print()
print("The last column is why frontier training is a datacentre activity:")
print("even on two thousand accelerators these are weeks of wall-clock time,")
print("and a failure at week three is very expensive indeed.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Everything in Part III was essentially settled by 2017. The transformer
    you built in chapter 15 has the same architecture as a frontier model today —
    attention, residuals, normalisation, a feed-forward layer, repeated.</p>

    <p>So what changed?</p>

    <p>Scale. And, more importantly, the discovery that <strong>scale behaves
    predictably enough to bet on</strong>. That single empirical fact is why the
    field went from a research curiosity to a capital-intensive industry in about
    four years.</p>

    <div data-mount="bt-scaling"></div>

    <h2>The surprise: it's a straight line</h2>

    <p>Take a model architecture. Train it at many different sizes. Plot the loss
    against the size on log-log axes.</p>

    <p>You get a straight line. Over <em>seven orders of magnitude</em>.</p>

    <div data-mount="cell-law"></div>

    <p>Look at the numbers. Each 10× in parameters subtracts a roughly constant
    amount from the loss. That is what a power law does, and it has two faces:</p>

    <ul>
      <li><strong>The optimistic face.</strong> It is <em>predictable</em>. You
      can train small models, fit the curve, and forecast what a model 1,000×
      larger will achieve — before spending the money. No other part of deep
      learning is this well behaved.</li>
      <li><strong>The sobering face.</strong> Returns diminish, guaranteed and
      forever. Getting the next fixed improvement always costs another 10×. And
      there is a floor, <span data-tex="E"></span>, that no amount of scale
      crosses.</li>
    </ul>

    <div class="note">
      <span class="note-title">What that floor actually is</span>
      <p>The irreducible term is the <strong>entropy of language itself</strong> —
      chapter 10's idea, returning. Given "the cat sat on the ___", several
      continuations are genuinely valid. A perfect model still cannot know which
      one this author chose.</p>
      <p>A loss of zero would mean text is deterministic. It isn't. So the curve
      flattens towards a floor set by the data, not by the model.</p>
    </div>

    <h2>Three dials, one budget</h2>

    <p>You can spend compute on <strong>parameters</strong>, on
    <strong>data</strong>, or on <strong>steps</strong>. For a transformer the
    total is approximately</p>

    <div data-tex-block="C \\approx 6 \\, N \\, D"></div>

    <p>where <span data-tex="N"></span> is parameters and
    <span data-tex="D"></span> is training tokens. (The 6 is 2 units of work per
    parameter per token going forward, and 4 coming back — chapter 7's
    asymmetry, showing up in a budget.)</p>

    <p>Which means the interesting question is not "how big?" but <strong>"given
    this budget, what is the best split?"</strong></p>

    <div data-mount="cell-chinchilla"></div>

    <div data-mount="bt-chinchilla"></div>

    <p>This correction was worth an enormous amount. GPT-3 used 175 billion
    parameters on 300 billion tokens — under two tokens per parameter.
    Chinchilla used 70 billion parameters on 1.4 trillion tokens, the
    <em>same</em> compute, and won comfortably. A smaller model, properly fed.</p>

    <p>Every model released since has been trained on far more tokens per
    parameter than GPT-3, and current practice pushes well past 20:1 — because
    if a model is going to serve billions of requests, a smaller model that is
    cheaper to <em>run</em> is worth overtraining well past the
    compute-optimal point.</p>

    <h2>What it costs</h2>

    <div data-mount="cell-cost"></div>

    <p>Those numbers explain a lot about the industry. Runs measured in
    thousands-of-chips-weeks mean a hardware failure in week three is a
    genuine financial event, which is why checkpointing, fault tolerance and
    careful loss-curve monitoring are as much a part of the craft as the
    architecture.</p>

    <h2>Emergence, and why it is contested</h2>

    <p>Some capabilities appear to switch on abruptly. Plot arithmetic accuracy
    against model size and you may see near-zero, near-zero, near-zero, then
    suddenly working.</p>

    <p>This got called <strong>emergence</strong>, and it was read as evidence
    that scale produces qualitative jumps. It is worth being careful here,
    because the picture is genuinely disputed.</p>

    <div data-mount="emergence"></div>

    <div class="note warn">
      <span class="note-title">The metric may be creating the cliff</span>
      <p>Schaeffer, Miranda &amp; Koyejo (2023) argued that many emergent curves
      are artefacts of <strong>discontinuous metrics</strong>. "Exact match on a
      5-digit sum" is all-or-nothing: getting 4 of 5 digits right scores zero.
      Under that metric, smooth improvement in per-digit accuracy looks like a
      sudden jump.</p>
      <p>Re-measure the same runs with a continuous metric — per-token
      probability, edit distance — and many of the cliffs turn into the smooth
      curves the scaling laws predict.</p>
      <p>This does not mean nothing interesting happens with scale. It means
      "emergent ability" is a claim about a <em>measurement</em> as much as about
      a model, and you should ask which metric produced the graph.</p>
    </div>

    <h2>What pretraining actually is</h2>

    <p>Concretely, the process that produced every model you have used:</p>

    <ol>
      <li><strong>Collect text.</strong> Web crawl, books, code, papers.
      Trillions of tokens.</li>
      <li><strong>Filter it.</strong> Deduplicate, drop machine-generated
      sludge, remove the benchmark test sets if you can find them. This stage is
      unglamorous and matters enormously — data quality moves the curve more
      reliably than architecture tweaks.</li>
      <li><strong>Tokenize.</strong> Chapter 8.</li>
      <li><strong>Predict the next token.</strong> Chapter 15, for months, on
      thousands of accelerators.</li>
      <li><strong>Watch the loss.</strong> If it spikes, roll back to a
      checkpoint, lower the learning rate, or skip the offending data batch.</li>
    </ol>

    <p>That is it. The objective never changes from "guess the next token". Every
    capability — translation, arithmetic, code, argument — is a side effect of
    getting very good at that one thing on a large enough and varied enough
    sample of human writing.</p>

    <div class="note">
      <span class="note-title">Why next-token prediction is enough</span>
      <p>It seems too weak an objective to produce what it produces. The reason
      it isn't: to predict the next token well <em>across all of human text</em>,
      you have to model whatever generated that text. Predicting the next move in
      a chess transcript requires modelling chess. Predicting the conclusion of a
      proof requires modelling the argument. Predicting a punchline requires
      modelling what a person finds funny.</p>
      <p>The objective is narrow. The <em>data</em> is not, and that is where the
      capability comes from.</p>
    </div>

    <p>But a model trained this way is not an assistant. Ask it a question and it
    may continue with three more questions, because that is a perfectly good
    prediction of what follows a question in web text. Fixing that is the next
    chapter.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-law', codeCell({ code: CELL_LAW, title: 'the scaling law, plotted', nsKey: NS }).node);
  mount(article, 'cell-chinchilla', codeCell({ code: CELL_CHINCHILLA, title: 'how to spend a compute budget', nsKey: NS }).node);
  mount(article, 'cell-cost', codeCell({ code: CELL_COST, title: 'what a training run costs', nsKey: NS }).node);

  /* --- contribution cards --------------------------------------------------- */

  mount(article, 'bt-scaling', breakthroughFigure({
    year: 2020,
    what: 'Model performance follows a predictable power law in size, data and compute',
    headline: 'scaling laws',
    who: 'Jared Kaplan, Sam McCandlish et al. (OpenAI) — Scaling Laws for Neural Language Models',
    wall: {
      glyph: 'stuck-loss',
      text:
        'Nobody could tell whether a bigger model would be better, or how much better. '
        + 'Scaling up was a gamble, so runs stayed small and progress was guesswork.',
    },
    move: {
      glyph: 'scaling-curve',
      text:
        'Train many sizes, plot loss against scale on log-log axes, and find a straight '
        + 'line. Loss is a smooth power law in parameters, data and compute — over seven '
        + 'orders of magnitude.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'You can now forecast a huge model\'s performance from small cheap ones, before '
        + 'spending anything. Scale became an engineering decision rather than a bet.',
    },
    unlocked: [
      'The confidence to fund single training runs costing tens of millions',
      'GPT-3, and the demonstration that scale alone yields new capability',
      'A principled way to compare architectures: does it move the curve?',
    ],
    legacy:
      'every frontier lab fits scaling curves on small models before committing to a '
      + 'large run; it is standard practice, not a research result',
    paper: { title: 'Scaling Laws for Neural Language Models', url: 'https://arxiv.org/abs/2001.08361' },
    caption:
      'The claim that made the modern industry possible: not "bigger is better", but '
      + '"bigger is better <em>by a predictable amount</em>".',
  }, { title: 'The breakthrough: performance you can predict in advance' }));

  mount(article, 'bt-chinchilla', breakthroughFigure({
    year: 2022,
    what: 'For a fixed compute budget, models should be far smaller and trained on far more data',
    headline: 'the Chinchilla correction',
    who: 'Jordan Hoffmann, Sebastian Borgeaud et al. (DeepMind) — Training Compute-Optimal Large Language Models',
    wall: {
      glyph: 'bottleneck',
      text:
        'Kaplan\'s laws were read as "make the model bigger". So the largest models were '
        + 'enormous and undertrained — GPT-3 saw under two tokens per parameter.',
    },
    move: {
      glyph: 'scaling-curve',
      text:
        'Fit loss as a function of parameters AND tokens separately, then minimise under '
        + 'the constraint C ≈ 6ND. The optimum is a balanced split: roughly 20 tokens per '
        + 'parameter.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'A 70B model trained on 1.4T tokens beat a 175B model on the same compute. '
        + 'Smaller, better, and dramatically cheaper to serve.',
    },
    unlocked: [
      'Capable open models small enough to run on one machine',
      'The realisation that inference cost, not training cost, dominates a deployed model',
      'Current practice of deliberately overtraining well past 20:1 for cheap serving',
    ],
    legacy:
      'every model released since is trained on far more tokens per parameter than '
      + 'GPT-3 was — the correction stuck immediately and permanently',
    paper: { title: 'Training Compute-Optimal Large Language Models', url: 'https://arxiv.org/abs/2203.15556' },
    caption:
      'A rare case of a single paper changing what everyone built within months. The lesson ' +
      'was not "scale less" but "scale the right dial".',
  }, { title: 'The correction: the same compute, spent better' }));

  /* --- emergence ------------------------------------------------------------ */

  const emFig = figure({
    title: 'The same runs, two metrics',
    caption:
      'Left: accuracy under an all-or-nothing metric — a cliff. Right: the identical models ' +
      'scored on per-token probability — a smooth curve. Neither graph is wrong; they measure ' +
      'different things, and only one of them looks like a phase transition.',
    alt:
      'A comparison of two ways of scoring the same set of models across increasing scale. ' +
      'Under exact-match accuracy the scores stay near zero for several model sizes and then ' +
      'rise steeply, appearing to switch on abruptly. Under a continuous metric such as ' +
      'per-token probability, the same models show steady incremental improvement at every ' +
      'size, with no discontinuity.',
  });
  mount(article, 'emergence', emFig);

  const emTable = document.createElement('div');
  emTable.className = 'scroll-x';
  emTable.innerHTML = `
    <table class="viz-table">
      <thead><tr>
        <th>model scale</th>
        <th>exact-match accuracy<br><span class="fig-hint">all-or-nothing</span></th>
        <th>per-digit accuracy<br><span class="fig-hint">continuous</span></th>
      </tr></thead>
      <tbody>
        <tr><td>1×</td><td>0%</td><td>31%</td></tr>
        <tr><td>10×</td><td>0%</td><td>48%</td></tr>
        <tr><td>100×</td><td>1%</td><td>66%</td></tr>
        <tr><td>1,000×</td><td>21%</td><td>81%</td></tr>
        <tr><td>10,000×</td><td>68%</td><td>93%</td></tr>
      </tbody>
    </table>`;
  emFig.querySelector('.fig-body').append(emTable);
  emFig.querySelector('.fig-body').append(Object.assign(document.createElement('div'), {
    className: 'readout',
    textContent:
      'Illustrative numbers, chosen to show the mechanism: getting 4 of 5 digits right '
      + 'scores 0 on exact match. The left column looks like emergence. The right column '
      + 'shows steady progress the whole way. Same models.',
  }));

  /* --- under the hood -------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: what the laws do and do not say', `
    <p><strong>The functional form, and its limits.</strong> The Chinchilla fit
    is <span data-tex="L(N, D) = E + A/N^{\\alpha} + B/D^{\\beta}"></span> with
    <span data-tex="\\alpha \\approx 0.34"></span>,
    <span data-tex="\\beta \\approx 0.28"></span>. This is a curve fitted to
    observations, not a theorem. It is not derived from anything, it has no
    accepted theoretical explanation, and there is no guarantee it holds outside
    the range where it was measured. Its predictive success is remarkable and
    remains unexplained.</p>

    <p><strong>Kaplan and Chinchilla differ, and the reason is mundane.</strong>
    The two papers give different optimal ratios largely because Kaplan et al.
    used a fixed learning-rate schedule across model sizes, which penalises
    smaller models unfairly. Chinchilla tuned the schedule per run. A
    hyperparameter choice, not a conceptual disagreement — a good illustration of
    how much empirical scaling work depends on getting the training setup right.</p>

    <p><strong>Compute-optimal is not deployment-optimal.</strong> Chinchilla
    minimises loss for a given <em>training</em> budget. If a model will serve
    billions of requests, inference cost dominates total cost, and it is rational
    to train a smaller model far past its compute-optimal token count — accepting
    a worse loss-per-FLOP-of-training in exchange for permanently cheaper
    serving. This is why current open models are trained at ratios of 100:1 or
    more.</p>

    <p><strong>The 6ND estimate, and what it omits.</strong>
    <span data-tex="C \\approx 6ND"></span> counts matrix-multiply FLOPs in the
    parameterised layers. It ignores attention's
    <span data-tex="O(L^2)"></span> term, which is negligible while
    <span data-tex="L \\ll d_{model}"></span> and decidedly not negligible at
    long context. It also ignores optimiser overhead, activation recomputation,
    and communication — real runs achieve perhaps 30–50% of peak throughput
    (model FLOPs utilisation), which is the number that actually determines
    wall-clock time.</p>

    <p><strong>Data is now a binding constraint.</strong> High-quality text is
    finite. Estimates of the usable public web text stock are in the low tens of
    trillions of tokens, which the largest runs are already approaching. This
    reframes the field's direction: repeated epochs (which help less than fresh
    data), synthetic data (which risks compounding model errors), multimodal data,
    and spending compute at inference time rather than training time.</p>

    <p><strong>Loss is not capability.</strong> The laws predict cross-entropy on
    held-out text, which is not what anyone actually wants. The mapping from loss
    to downstream benchmark performance is empirical, noisy, and task-dependent —
    and benchmark contamination makes it harder still to measure honestly. A
    model with lower loss is usually better; "usually" is doing real work in that
    sentence.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2020,
      title: 'Scaling Laws for Neural Language Models',
      authors: 'Kaplan, McCandlish et al. — the straight line that started it',
      url: 'https://arxiv.org/abs/2001.08361',
    },
    {
      year: 2020,
      title: 'Language Models are Few-Shot Learners (GPT-3)',
      authors: 'Brown et al. — scale, demonstrated at 175B parameters',
      url: 'https://arxiv.org/abs/2005.14165',
    },
    {
      year: 2022,
      title: 'Training Compute-Optimal Large Language Models (Chinchilla)',
      authors: 'Hoffmann, Borgeaud et al. — the correction everyone adopted',
      url: 'https://arxiv.org/abs/2203.15556',
    },
    {
      year: 2022,
      title: 'Emergent Abilities of Large Language Models',
      authors: 'Wei et al. — the original emergence claim',
      url: 'https://arxiv.org/abs/2206.07682',
    },
    {
      year: 2023,
      title: 'Are Emergent Abilities of Large Language Models a Mirage?',
      authors: 'Schaeffer, Miranda & Koyejo — the metric critique. Read both.',
      url: 'https://arxiv.org/abs/2304.15004',
    },
    {
      year: 2022,
      title: 'Will we run out of data? Limits of LLM scaling based on human-generated data',
      authors: 'Villalobos et al. — the data ceiling',
      url: 'https://arxiv.org/abs/2211.04325',
    },
  ]));

  /* --- exercises -------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'power-law',
      type: 'choice',
      prompt:
        '<p>Loss follows <span data-tex="L = A/N^{0.34} + E"></span>. You scale your model ' +
        '10× and the loss drops by 0.3. What does the <em>next</em> 10× buy you?</p>',
      choices: [
        { text: 'Roughly another 0.3 — each 10× subtracts about the same amount.',
          correct: true,
          why: 'Yes. That is exactly what a power law does on log axes: equal multiplicative steps in size give equal additive drops in loss. It is why scaling is both reliable and relentlessly expensive — and why you cannot reach the floor E, only approach it.' },
        { text: 'Roughly 0.03 — ten times less, since returns diminish tenfold.',
          why: 'Too pessimistic. Returns do diminish, but per 10× step they are roughly constant, not divided by ten. That is the difference between a power law and exponential decay.' },
        { text: 'Roughly 3.0 — gains accelerate as models get larger.',
          why: 'The opposite of what is observed. Nothing about scaling accelerates; the whole point is smooth, decelerating, predictable improvement.' },
        { text: 'Nothing — the curve has already flattened.',
          why: 'The curve approaches E asymptotically and never truly flattens. There is always another fixed gain available for another 10× — the question is whether you can afford it.' },
      ],
    },
    {
      id: 'chinchilla',
      type: 'choice',
      prompt:
        '<p>You have a fixed compute budget. Chinchilla says GPT-3 was misconfigured. How?</p>',
      choices: [
        { text: 'Too many parameters and too few training tokens for its budget.',
          correct: true,
          why: 'Right — 175B parameters on 300B tokens is under 2 tokens per parameter, where the compute-optimal split is nearer 20. Chinchilla got better results with 70B parameters on 1.4T tokens using the same compute: a smaller model that was actually fed enough data.' },
        { text: 'Too few parameters — it should have been larger still.',
          why: 'Backwards. Making it larger on the same budget would mean even fewer tokens per parameter, which is the direction that was already hurting it.' },
        { text: 'The architecture was wrong.',
          why: 'Chinchilla used essentially the same architecture. The finding was purely about how to allocate a budget between size and data — which is what makes it such a clean result.' },
        { text: 'The learning rate was too high.',
          why: 'Learning-rate schedules do explain part of why Kaplan and Chinchilla disagree on the exact ratio, but the headline finding is about the parameters-to-tokens split.' },
      ],
    },
    {
      id: 'emergence-q',
      type: 'choice',
      prompt:
        '<p>A graph shows accuracy at 0% for three model sizes, then jumping to 60%. What ' +
        'should you check first?</p>',
      choices: [
        { text: 'Whether the metric is all-or-nothing, which can turn smooth progress into an apparent cliff.',
          correct: true,
          why: 'Exactly the right instinct. Exact-match on a multi-digit answer scores 0 for being nearly right, so steady per-digit improvement shows up as a sudden jump. Re-scored continuously, many "emergent" curves become smooth. Ask what the y-axis is actually measuring.' },
        { text: 'Nothing — abrupt jumps are the well-established signature of emergence.',
          why: 'This was the initial interpretation and it is now genuinely contested. Treating the graph as settled evidence skips the question that matters.' },
        { text: 'Whether the models were trained on enough tokens.',
          why: 'Worth knowing, but it would not produce a discontinuity — undertraining shifts the curve rather than creating a cliff.' },
        { text: 'Whether the largest model is overfitting.',
          why: 'Overfitting would hurt held-out performance, not create a sudden improvement on it.' },
      ],
    },
    {
      id: 'compute-predict',
      type: 'predict',
      prompt:
        '<p>Using <span data-tex="C \\approx 6ND"></span>: a 1-billion-parameter model trained ' +
        'on 20 billion tokens. Roughly how many FLOPs, as a power of ten?</p>',
      answer: '1.2e20',
      accept: (v) => {
        const s = String(v).toLowerCase().replace(/[,\s]/g, '');
        const m = s.match(/(\d+(?:\.\d+)?)?(?:e|x?10\^?|\*10\^?)(\d+)/);
        if (m) return Math.abs(Number(m[2]) - 20) < 0.5;
        const n = Number(s);
        return Number.isFinite(n) && n > 1e19 && n < 1e21;
      },
      why:
        '<p><span data-tex="6 \\times 10^9 \\times 2 \\times 10^{10} = 1.2 \\times 10^{20}"></span> ' +
        'FLOPs — so anything around <strong>1e20</strong> is right.</p>' +
        '<p>For scale: that is a few GPU-weeks, entirely feasible for a small lab. A frontier ' +
        'run is 1e25 to 1e26 — five or six orders of magnitude more, which is thousands of ' +
        'accelerators for months.</p>',
      placeholder: 'e.g. 1e20',
    },
    {
      id: 'code-optimal',
      type: 'code',
      prompt:
        '<p>Write <code>best_split(C)</code> which, for a compute budget <code>C</code>, ' +
        'returns the <code>(N, D)</code> pair minimising the Chinchilla loss subject to ' +
        '<span data-tex="C = 6ND"></span>.</p>' +
        '<p>Search <code>N</code> over <code>np.logspace(7, 12, 300)</code>, set ' +
        '<code>D = C / (6*N)</code>, and return the best pair as a tuple.</p>',
      starterSetup: `import numpy as np

def loss(N, D):
    """Hoffmann et al. 2022, equation 4."""
    return 1.69 + 406.4 / N**0.34 + 410.7 / D**0.28
`,
      starter: `def best_split(C):
    # Return (N, D) minimising loss(N, D) subject to C = 6*N*D.
    return (0.0, 0.0)
`,
      solution: `def best_split(C):
    grid = np.logspace(7, 12, 300)
    best = None
    for N in grid:
        D = C / (6 * N)
        l = loss(N, D)
        if best is None or l < best[0]:
            best = (l, N, D)
    return (best[1], best[2])
`,
      check: `
import numpy as np

N, D = best_split(1e23)
assert N > 0 and D > 0, "return a positive (N, D) pair"

# It must actually respect the budget constraint.
assert abs(6 * N * D - 1e23) / 1e23 < 0.02, (
    f"6*N*D should equal the budget 1e23, got {6*N*D:.3e}"
)

# The optimum should land near the Chinchilla ratio, not at a grid edge.
ratio = D / N
assert 4 < ratio < 100, (
    f"tokens-per-parameter came out at {ratio:.1f}; the compute-optimal ratio for "
    "this fit is around 20. A value at the extreme suggests the search returned a "
    "grid endpoint rather than a real minimum."
)

# And it must beat clearly-worse splits, i.e. it is genuinely a minimum.
best_l = loss(N, D)
for bad_N in [1e8, 5e9, 1e11]:
    bad_D = 1e23 / (6 * bad_N)
    assert best_l <= loss(bad_N, bad_D) + 1e-9, (
        f"loss at your split ({best_l:.4f}) is worse than at N={bad_N:.0e} "
        f"({loss(bad_N, bad_D):.4f}) — that is not the minimum"
    )

# Scaling the budget up must move the optimum up too.
N2, D2 = best_split(1e24)
assert N2 > N, "a 10x larger budget should choose a larger model, not the same one"
assert D2 > D, "a 10x larger budget should also use more tokens"
`,
      wrong: [
        {
          label: 'ignores the budget constraint and just picks the biggest model',
          code: `def best_split(C):
    return (1e12, C / (6 * 1e12) * 10)
`,
        },
        {
          label: 'returns a fixed answer that happens to be near-optimal for 1e23',
          code: `def best_split(C):
    N = 4.0e9
    return (N, C / (6 * N))
`,
        },
        {
          label: 'maximises instead of minimising the loss',
          code: `def best_split(C):
    grid = np.logspace(7, 12, 300)
    best = None
    for N in grid:
        D = C / (6 * N)
        l = loss(N, D)
        if best is None or l > best[0]:
            best = (l, N, D)
    return (best[1], best[2])
`,
        },
      ],
      why:
        '<p>You have just re-derived the Chinchilla result. The optimum sits near 20 tokens ' +
        'per parameter, and it <em>scales</em> — a bigger budget buys a bigger model ' +
        '<strong>and</strong> more data, in step.</p>' +
        '<p>Note the last assertion in the checker: a hardcoded answer tuned for one budget ' +
        'fails as soon as the budget changes. That is the difference between fitting the test ' +
        'and solving the problem.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
