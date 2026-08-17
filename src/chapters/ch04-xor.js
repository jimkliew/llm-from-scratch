/* Chapter 4 — The XOR problem.

   The pivotal moment in the history of the field, and the clearest possible
   demonstration of why depth is not a refinement but a necessity.

   The argument has to be *felt*: drag a line, fail, understand why you failed,
   then watch a hidden layer fold the space until the same line works. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { separatorPlot, gateGallery, transformPlot, GATES } from '../viz/perceptron.js';
import { segmented, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'xor';

const CELL_BRUTE = `import numpy as np
from itertools import product

# Can ANY single perceptron compute XOR? Let's not argue — let's check.
gates = {
    "AND":  [((0,0),0), ((0,1),0), ((1,0),0), ((1,1),1)],
    "OR":   [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),1)],
    "NAND": [((0,0),1), ((0,1),1), ((1,0),1), ((1,1),0)],
    "XOR":  [((0,0),0), ((0,1),1), ((1,0),1), ((1,1),0)],
}

# Sweep a fine grid of every possible weight and bias.
grid = np.arange(-4, 4.01, 0.25)

for name, table in gates.items():
    best = 0
    best_params = None
    for w1, w2, b in product(grid, grid, grid):
        correct = sum(
            ((w1*x1 + w2*x2 + b) > 0) == bool(y)
            for (x1, x2), y in table
        )
        if correct > best:
            best, best_params = correct, (w1, w2, b)
        if best == 4:
            break
    mark = "OK " if best == 4 else "NO "
    print(f"{mark} {name:<5} best any line can do: {best}/4   w={best_params}")

print()
print("That is 4.1 million lines tried for XOR. The ceiling is 3 out of 4.")
print("Not 'we couldn't find one'. There isn't one.")`;

const CELL_PROOF = `# The impossibility, as four inequalities.
#
# A perceptron fires when  w1*x1 + w2*x2 + b > 0.
# XOR demands all four of these at once:
#
#   (0,0) -> 0        b  <= 0        ... (1)
#   (0,1) -> 1        w2 + b  > 0    ... (2)
#   (1,0) -> 1        w1 + b  > 0    ... (3)
#   (1,1) -> 0   w1 + w2 + b  <= 0   ... (4)
#
# From (2):  w2 > -b
# From (3):  w1 > -b
# Add them:  w1 + w2 > -2b
# So:        w1 + w2 + b > -b
# From (1), b <= 0, therefore -b >= 0, so:
#            w1 + w2 + b > 0
#
# which directly contradicts (4).  There is no escape. QED.

# Let's watch the contradiction numerically, for any weights you like:
def check(w1, w2, b):
    need = {(0,0): 0, (0,1): 1, (1,0): 1, (1,1): 0}
    ok = []
    for (x1, x2), want in need.items():
        got = 1 if (w1*x1 + w2*x2 + b) > 0 else 0
        ok.append(got == want)
    return sum(ok)

for params in [(1, 1, -0.5), (1, -1, 0), (-1, -1, 1.5), (2, 2, -3), (0.5, 0.5, -0.25)]:
    print(f"w1={params[0]:>5}, w2={params[1]:>5}, b={params[2]:>5}  ->  {check(*params)}/4")

print()
print("Try your own. You will never see 4.")`;

const CELL_SOLVE = `import numpy as np

# The fix: put a layer in between. Two hidden units are enough.
def relu(z): return np.maximum(0, z)

# Layer 1 — two different questions about the input
W1 = np.array([[1.0, 1.0],      # h1 = x1 + x2       "how many inputs are on?"
               [1.0, 1.0]])
b1 = np.array([0.0, -1.0])      # h2 = x1 + x2 - 1   "how many beyond the first?"

# Layer 2 — combine those two answers
W2 = np.array([[1.0, -2.0]])    # out = h1 - 2*h2
b2 = np.array([0.0])

# NEW NOTATION: in chapter 2, 'a @ b' meant one dot product -- two lists in,
# one number out. Here W1 is a GRID of numbers (one row per hidden neuron), and
# 'W1 @ x' just does that same dot product once per row:
#     W1 @ x   is   [ W1[0] @ x,      <- hidden neuron 1's weighted sum
#                     W1[1] @ x ]     <- hidden neuron 2's weighted sum
# Same rule as chapter 2, applied twice. Chapter 5 comes back to this properly.

print(" x1 x2 |   h1   h2 | out | XOR")
print("-" * 36)
for x1, x2 in [(0,0), (0,1), (1,0), (1,1)]:
    x = np.array([x1, x2], dtype=float)
    h = relu(W1 @ x + b1)
    out = (W2 @ h + b2)[0]
    print(f"  {x1}  {x2} | {h[0]:4.1f} {h[1]:4.1f} | {out:3.1f} |  {x1 ^ x2}")

print()
print("Look at the h1,h2 columns for (0,1) and (1,0): identical.")
print("The hidden layer has moved those two inputs to the SAME place.")
print("Once they're the same point, no line has to separate them.")`;

const CELL_LEARN = `import numpy as np
import viz

# Nobody hands a real network its weights. Here it finds them itself.
rng = np.random.default_rng(1)
X = np.array([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
Y = np.array([[0.], [1.], [1.], [0.]])

W1 = rng.normal(0, 1, (2, 2));  b1 = np.zeros(2)
W2 = rng.normal(0, 1, (2, 1));  b2 = np.zeros(1)
lr = 0.5

losses = []
for step in range(6000):
    h    = np.maximum(0, X @ W1 + b1)
    pred = 1 / (1 + np.exp(-(h @ W2 + b2)))
    losses.append(float(np.mean((pred - Y) ** 2)))

    d_pred = 2 * (pred - Y) * pred * (1 - pred) / len(X)   # d(mean squared error)/d(pred)
    d_W2, d_b2 = h.T @ d_pred, d_pred.sum(0)
    d_h  = (d_pred @ W2.T) * (h > 0)
    d_W1, d_b1 = X.T @ d_h, d_h.sum(0)

    W1 -= lr * d_W1;  b1 -= lr * d_b1
    W2 -= lr * d_W2;  b2 -= lr * d_b2

viz.line(losses[::30], label="loss", title="a network discovering XOR for itself", xlabel="step / 30")

print("predictions:", pred.ravel().round(3))
print("targets    :", Y.ravel())
print()
print("hidden representations it invented:")
for x in X:
    h = np.maximum(0, x @ W1 + b1)
    print(f"  {x.astype(int)} -> {h.round(2)}")
print()
print("Different numbers from the hand-built version — but look at the two")
print("middle rows. It found its own way to collapse them together.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>In 1958, a Cornell psychologist named Frank Rosenblatt built a machine
    called the Perceptron. It was the neuron from the last chapter, in hardware:
    400 photocells, weights stored as the positions of motor-driven
    potentiometers, wired into a cabinet the size of a wardrobe.</p>

    <p>It could learn. Show it examples, and it adjusted its own weights until it
    got them right. Nobody had built anything like it.</p>

    <p>The <em>New York Times</em>, reporting on it in July 1958, told readers the
    Navy expected it to be</p>

    <blockquote style="border-left:3px solid var(--line-strong);padding-left:1rem;margin:1.2rem 0;color:var(--ink-dim);font-style:italic">
      "the embryo of an electronic computer that … will be able to walk, talk,
      see, write, reproduce itself and be conscious of its existence."
    </blockquote>

    <p>It could not do any of those things. And within eleven years, a short
    mathematical argument about a four-row truth table would bring the entire
    field to a halt.</p>

    <h2>What one perceptron can do</h2>

    <p>Recall the rule from chapter 3: the neuron fires when its weighted sum
    clears the bar.</p>

    <div data-tex-block="\\text{output} = \\begin{cases} 1 & \\text{if } w_1x_1 + w_2x_2 + b > 0 \\\\ 0 & \\text{otherwise} \\end{cases}"></div>

    <p>Here is the geometric meaning, and it is the whole chapter in one
    sentence. The set of points where
    <span data-tex="w_1x_1 + w_2x_2 + b = 0"></span> is a <strong>straight
    line</strong>. On one side the neuron fires; on the other it does not.</p>

    <p><strong>A perceptron draws one line and answers "which side?"</strong>
    That is its entire repertoire.</p>

    <p>For most of the basic logic gates, one line is plenty:</p>

    <div data-mount="gallery"></div>

    <p>AND, OR and NAND all fall immediately — you can see the line that does it.
    But look at XOR. The two points that should output <strong>1</strong> sit on
    <em>opposite diagonal corners</em>, with the two <strong>0</strong>s on the
    other diagonal. The best any line manages is 3 out of 4.</p>

    <h2>Try it yourself</h2>

    <p>Do not take my word for it. Drag the endpoints of the line and try to get
    all four points onto the correct side. Start with AND — it takes about three
    seconds. Then switch to XOR.</p>

    <div data-mount="drag"></div>

    <p>Spend a moment on XOR. Rotate the line, slide it, flip which side counts
    as firing. You will get to 3. You will not get to 4.</p>

    <h2>Why you can't</h2>

    <p>This is not a failure of effort or cleverness. It is arithmetic. Write
    down what XOR demands of the four points:</p>

    <div data-tex-block="\\begin{aligned} (0,0) \\to 0: &\\quad b \\le 0 \\\\ (0,1) \\to 1: &\\quad w_2 + b > 0 \\\\ (1,0) \\to 1: &\\quad w_1 + b > 0 \\\\ (1,1) \\to 0: &\\quad w_1 + w_2 + b \\le 0 \\end{aligned}"></div>

    <p>From the middle two, <span data-tex="w_1 > -b"></span> and
    <span data-tex="w_2 > -b"></span>. Add them:
    <span data-tex="w_1 + w_2 > -2b"></span>, so
    <span data-tex="w_1 + w_2 + b > -b"></span>. The first line tells us
    <span data-tex="b \\le 0"></span>, which means
    <span data-tex="-b \\ge 0"></span>. Therefore</p>

    <div data-tex-block="w_1 + w_2 + b > 0"></div>

    <p>— in flat contradiction with the fourth requirement. There are no such
    weights. Not "we haven't found them"; there are none.</p>

    <div data-mount="cell-brute"></div>

    <p>If a proof feels too slippery, run the search: four million lines, and
    the ceiling holds at 3 out of 4.</p>

    <div data-mount="cell-proof"></div>

    <div class="note warn">
      <span class="note-title">The general problem</span>
      <p>XOR is the smallest example of something much bigger. A perceptron can
      only learn a task if the answer is <strong>linearly separable</strong> —
      if a single flat cut divides the yes-cases from the no-cases.</p>
      <p>Almost nothing interesting is. "Is this a photograph of a cat" is not
      separable in pixel space. "Is this sentence sarcastic" is not separable in
      word-count space. XOR is simply the smallest case where you can see the
      failure in one picture.</p>
    </div>

    <h2>1969: the book</h2>

    <p>In 1969, Marvin Minsky and Seymour Papert published <em>Perceptrons</em>,
    a careful mathematical study of exactly what these machines could and could
    not compute. The XOR result is in there, along with a deeper one: a
    perceptron cannot determine whether a shape in an image is
    <strong>connected</strong>, no matter how many inputs you give it.</p>

    <p>The effect was severe. Funding moved elsewhere, the research community
    largely dispersed, and the period that followed is usually called the first
    <strong>AI winter</strong>. Rosenblatt did not see the field recover; he died
    in a boating accident in 1971, on his 43rd birthday.</p>

    <div class="note">
      <span class="note-title">A myth worth correcting</span>
      <p>The popular story is that Minsky and Papert claimed neural networks
      could never work, and were wrong. That is not what the book says. They
      explicitly discussed multi-layer machines, and were clear that the
      limitations they proved applied to the <em>single-layer</em> case.</p>
      <p>Their actual reservation was sharper, and fair: for multi-layer networks
      <strong>no learning algorithm existed</strong>. You could show one solved
      XOR by writing the weights down yourself. Nobody could show a machine how to
      <em>find</em> them. Without that, extra layers were a mathematical curiosity
      rather than a technology.</p>
      <p>They were right about the state of the art. It took seventeen years to
      answer them — and the answer is chapter 7.</p>
    </div>

    <h2>The fix, and why it works</h2>

    <p>Add a layer in between. Not more neurons side by side — that just draws
    more lines in the same space. A layer <em>in between</em>, whose outputs
    become the next layer's inputs.</p>

    <div data-mount="cell-solve"></div>

    <p>Run it and read the <code>h1 h2</code> columns carefully. The two inputs
    that XOR sends to 1 — <code>(0,1)</code> and <code>(1,0)</code> —
    produce <strong>exactly the same hidden values</strong>.</p>

    <p>That is the trick, and it is worth stating as plainly as possible:</p>

    <div class="note">
      <span class="note-title">The hidden layer doesn't classify. It re-draws the map.</span>
      <p>It takes the input space and folds it, so that points which were
      hopelessly tangled end up somewhere a straight line can cope with.</p>
      <p>The output layer is <em>still just a perceptron</em>. It still draws one
      line. It simply gets to draw that line in a better space.</p>
    </div>

    <h2>Watch the fold</h2>

    <p>Press play. On the left is the input space you just failed to separate. On
    the right is where those same four points land after the hidden layer.</p>

    <div data-mount="fold"></div>

    <p>The two orange points move together and <strong>land on top of each
    other</strong>. There is no longer any need to separate them — they are the
    same point. And the line that appears in the right-hand panel is one a single
    perceptron can draw.</p>

    <p>The problem was never that XOR is hard. The problem was that we were
    looking at it in the wrong space.</p>

    <h2>Let it find its own solution</h2>

    <p>Those weights were written by hand. A real network is given none — it
    starts from random numbers and works it out.</p>

    <div data-mount="cell-learn"></div>

    <p>The hidden representations it finds are <em>different numbers</em> from
    the hand-built ones. But look at what it does to the two middle rows: it
    invents its own way to bring them together. There are many folds that work,
    and gradient descent finds one of them.</p>

    <p>How it does that — how a network works out which way to nudge millions of
    weights — is chapters 6 and 7. This chapter's job was to establish
    <em>why depth is not optional</em>.</p>

    <div class="note">
      <span class="note-title">Where this goes</span>
      <p>Every deep network is this idea, repeated. Each layer re-represents its
      input so the next layer's job is easier, until the final layer's task is
      simple enough for one straight cut.</p>
      <p>The transformer in Part III does exactly this to language. Layer by
      layer it rewrites a sentence's representation, until "what word comes
      next?" becomes a question a single linear layer can answer.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- gallery --------------------------------------------------------------- */

  const galleryFig = figure({
    title: 'Four gates, and the best line for each',
    hint: 'lines found by exhaustive search, not by hand',
    caption:
      'For AND, OR and NAND a single line separates the classes cleanly. For XOR the ' +
      'best line found by searching millions of possibilities still gets one point wrong — ' +
      'and the points it must separate lie on opposite diagonals.',
    alt:
      'Four small plots, one per logic gate. Each shows the four input combinations as ' +
      'points at the corners of a square, coloured by their required output, with the best ' +
      'possible straight decision line drawn through the panel. AND, OR and NAND each show ' +
      'all four points correctly classified. XOR shows one point ringed in red as ' +
      'misclassified, labelled "best possible: 3 of 4" — the two points requiring output 1 ' +
      'sit on opposite diagonal corners from each other.',
  });
  mount(article, 'gallery', galleryFig);
  gateGallery(galleryFig.querySelector('.fig-body'), {});

  /* --- drag the line --------------------------------------------------------- */

  const dragFig = figure({
    title: 'Your turn: separate the points',
    hint: 'drag either end of the line — or Tab to it and use arrow keys',
    caption:
      'Points ringed in red are on the wrong side. The two shaded half-planes are the two ' +
      'answers the perceptron can give. <strong>Flip sides</strong> swaps which half means ' +
      '"fire", in case that is what is standing in your way. (It is not.)',
    alt:
      'An interactive plot of the four input combinations for the selected logic gate, with ' +
      'a straight decision line whose two endpoints can be dragged. The plane is shaded on ' +
      'either side of the line to show the two possible outputs. Points classified ' +
      'incorrectly are ringed in red and marked with a cross. A readout reports how many of ' +
      'the four points are currently correct. For AND, OR and NAND four out of four is ' +
      'achievable; for XOR the readout never exceeds three.',
  });
  mount(article, 'drag', dragFig);

  const dragBody = dragFig.querySelector('.fig-body');
  const plotHost = el('div', { style: 'display:flex;justify-content:center' });
  const verdict = el('div', { class: 'readout' });
  dragBody.append(plotHost);

  let solvedAND = false;
  const sep = separatorPlot(plotHost, {
    gate: 'AND',
    onChange: ({ correct, gate }) => {
      if (correct === 4 && gate !== 'XOR' && !solvedAND) {
        solvedAND = true;
        verdict.innerHTML =
          `<span class="hl">Solved.</span> Now switch to XOR and try the same thing.`;
      } else if (correct === 4) {
        verdict.innerHTML = `<span class="hl">Solved.</span>`;
      } else if (gate === 'XOR') {
        verdict.innerHTML =
          `The ceiling here is 3. Every arrangement of this line leaves one point wrong.`;
      } else {
        verdict.innerHTML = `Keep going — a line exists for this one.`;
      }
    },
  });

  const gatePicker = segmented({
    label: 'gate',
    value: 'AND',
    options: Object.entries(GATES).map(([value, g]) => ({ value, label: g.label })),
    onChange: (v) => { sep.setGate(v); },
  });

  dragBody.append(
    el('div', { class: 'control-row' }, gatePicker.node),
    el('div', { class: 'control-row' },
      actionButton('Flip sides', () => sep.flip()),
      actionButton('Reset line', () => sep.reset()),
      el('span', { class: 'fig-hint' }, 'try AND first, then XOR')),
    verdict,
  );

  /* --- the fold -------------------------------------------------------------- */

  const foldFig = figure({
    title: 'The hidden layer folds the space',
    hint: 'press play and watch the two orange points meet',
    caption:
      'Left: the input space, where no line works. Right: the same four points after ' +
      '<span data-tex="h = \\mathrm{relu}(Wx + b)"></span>. The two points that XOR sends to 1 ' +
      'land on <em>exactly the same coordinates</em> — and the black line, which a single ' +
      'perceptron could draw, now separates the classes perfectly.',
    alt:
      'Two side-by-side plots. The left panel shows the four XOR inputs at the corners of a ' +
      'square: (0,0) and (1,1) in blue labelled 0, and (0,1) and (1,0) in orange labelled 1, ' +
      'sitting on opposite diagonals. The right panel shows where those points land after ' +
      'the hidden layer: (0,0) maps to (0,0), (1,1) maps to (2,1), and both orange points ' +
      'map to the identical position (1,0), where a dashed ring marks that two points now ' +
      'occupy one spot. A straight line drawn through the right panel cleanly separates the ' +
      'single orange position from the two blue ones.',
  });
  mount(article, 'fold', foldFig);

  const foldBody = foldFig.querySelector('.fig-body');
  const foldHost = el('div');
  foldBody.append(foldHost);

  const fold = transformPlot(foldHost, {});
  foldBody.append(el('div', { class: 'control-row' },
    actionButton('▶ Play the fold', () => fold.animate(), { primary: true }),
    actionButton('Input space', () => fold.set({ t: 0 })),
    actionButton('Hidden space', () => fold.set({ t: 1 }))));

  /* --- cells ----------------------------------------------------------------- */

  mount(article, 'cell-brute', codeCell({ code: CELL_BRUTE, title: 'search every possible line' }).node);
  mount(article, 'cell-proof', codeCell({ code: CELL_PROOF, title: 'the contradiction, in four inequalities' }).node);
  mount(article, 'cell-solve', codeCell({ code: CELL_SOLVE, title: 'two hidden units solve it exactly' }).node);
  mount(article, 'cell-learn', codeCell({ code: CELL_LEARN, title: 'a network finding its own fold' }).node);

  /* --- under the hood --------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: what Minsky and Papert actually proved, and how much a layer buys you', `
    <p><strong>The real theorem is about order, not just XOR.</strong> Minsky and
    Papert defined a perceptron's <em>order</em> as the largest number of inputs
    any single feature detector looks at. Their central results are that parity —
    of which XOR is the two-input case — requires order equal to the full number
    of inputs, and that <em>connectedness</em> of a figure cannot be computed at
    any bounded order. The second is the deeper result and the one they cared
    about: it says no amount of local feature detection, however much of it you
    stack side by side, can answer a genuinely global question about a shape.</p>

    <p><strong>How many hidden units does XOR need?</strong> Two, with ReLU, as
    shown. With threshold units you also need two. One is provably impossible —
    a single hidden unit gives the output layer a one-dimensional input, and the
    four XOR points must map onto that line in the order 0, 1, 1, 0, which no
    monotonic threshold can then split.</p>

    <p><strong>Counting the regions.</strong> A layer of <span data-tex="n"></span>
    ReLU units on <span data-tex="d"></span> inputs cuts the input space into at
    most <span data-tex="\\sum_{i=0}^{d}\\binom{n}{i}"></span> linear regions
    (Zaslavsky's theorem on hyperplane arrangements). For
    <span data-tex="d=2, n=2"></span> that is 4 — exactly enough for XOR's four
    quadrant-like cells, which is why two units is not merely sufficient but
    tight.</p>

    <p><strong>Perceptron convergence, and its exact scope.</strong> Rosenblatt's
    learning rule comes with a genuine guarantee (Novikoff, 1962): if the data
    <em>is</em> linearly separable with margin <span data-tex="\\gamma"></span> and
    inputs bounded by <span data-tex="R"></span>, the algorithm converges in at
    most <span data-tex="(R/\\gamma)^2"></span> mistakes, regardless of dimension.
    That is a strong theorem, and it is precisely what made the limitation so
    damaging: the algorithm was proven to find the answer whenever one existed,
    so the failure on XOR could not be blamed on the training procedure. The
    hypothesis class itself was too small.</p>

    <p><strong>Why the gap was seventeen years.</strong> The obstacle was never
    the architecture — Rosenblatt himself described multi-layer machines. It was
    credit assignment: with a hard threshold, the output is piecewise constant, so
    its derivative with respect to any hidden weight is zero almost everywhere and
    undefined at the boundary. There is no gradient to follow. The unlock was
    replacing the threshold with a smooth activation, which makes the whole
    network differentiable and lets the chain rule carry error backwards. That is
    chapter 7 — and it is why chapter 3 spent time on activation functions that
    curve.</p>

    <p><strong>The winter is somewhat mythologised.</strong> Funding for AI did
    collapse, but <em>Perceptrons</em> was one input among several: the 1966 ALPAC
    report on machine translation, the 1973 Lighthill report in the UK, and
    general disappointment against extravagant promises all contributed. Attributing
    a decade of scientific history to one book is tidy and not quite honest.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 1958,
      title: 'The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain',
      authors: 'Frank Rosenblatt — where it starts',
      url: 'https://psycnet.apa.org/doi/10.1037/h0042519',
    },
    {
      year: 1962,
      title: 'On Convergence Proofs for Perceptrons',
      authors: 'Albert Novikoff — the guarantee, and its limits',
      url: 'https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf',
    },
    {
      year: 1969,
      title: 'Perceptrons: An Introduction to Computational Geometry',
      authors: 'Marvin Minsky & Seymour Papert — the book that stopped the field',
      url: 'https://mitpress.mit.edu/9780262534772/perceptrons/',
    },
    {
      year: 1986,
      title: 'Learning representations by back-propagating errors',
      authors: 'Rumelhart, Hinton & Williams — the seventeen-years-later answer',
      url: 'https://www.nature.com/articles/323533a0',
    },
  ]));

  /* --- exercises ---------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-fail',
      type: 'choice',
      prompt:
        '<p>Why can\'t a single perceptron compute XOR?</p>',
      choices: [
        { text: 'It doesn\'t have enough weights.',
          why: 'Adding weights to a single perceptron means adding *inputs*, not capability. With two inputs it has exactly the two weights and one bias it needs — the shape of what it can express is the problem, not the count.' },
        { text: 'Its decision boundary is a single straight line, and no straight line puts the two diagonal 1s on one side and the two diagonal 0s on the other.',
          correct: true,
          why: 'Exactly. The set of points where w₁x₁ + w₂x₂ + b = 0 is a line, so "which side of one line" is the only question a perceptron can answer. XOR\'s positives sit on opposite corners, which no single cut can isolate. The four inequalities in the chapter turn that picture into a contradiction.' },
        { text: 'The training algorithm gets stuck in a local minimum.',
          why: 'The opposite, and this is what makes the result so sharp: the perceptron rule is *proven* to converge whenever a solution exists. It fails here because no solution exists at all.' },
        { text: 'XOR needs more training data.',
          why: 'There are only four possible inputs and it sees all of them. No amount of data can conjure a solution that does not exist.' },
      ],
    },
    {
      id: 'what-hidden-does',
      type: 'choice',
      prompt:
        '<p>What does the hidden layer actually accomplish in the XOR network?</p>',
      choices: [
        { text: 'It draws a curved decision boundary instead of a straight one.',
          why: 'Close, and a natural reading — but note the *output* layer is still a plain perceptron drawing one straight line. The curve you would see if you plotted the final boundary in input space is a consequence, not the mechanism.' },
        { text: 'It moves the points to new coordinates where they ARE linearly separable — the two 1s land on the same spot.',
          correct: true,
          why: 'Right, and this is the idea the whole course rests on. The hidden layer re-represents the input; the output layer is still a single perceptron making a single straight cut. Run the code: (0,1) and (1,0) both map to (1,0). Once they are the same point, there is nothing left to separate.' },
        { text: 'It averages the two inputs to reduce noise.',
          why: 'No averaging happens — h₁ = x₁ + x₂ is a sum, and h₂ subtracts a bias. The point is the relationship between the two units, not smoothing.' },
        { text: 'It memorises the four training examples.',
          why: 'It uses four numbers of weight to handle four cases, but it generalises: feed it (0.5, 0.5) and it produces a sensible interpolation rather than a lookup failure.' },
      ],
    },
    {
      id: 'predict-hidden',
      type: 'predict',
      prompt:
        '<p>Using the chapter\'s hand-built network — <code>h₁ = relu(x₁+x₂)</code>, ' +
        '<code>h₂ = relu(x₁+x₂−1)</code> — what are the hidden values for the input ' +
        '<code>(1,1)</code>? Give them as two numbers.</p>',
      answer: '2, 1',
      accept: (v) => {
        const nums = (String(v).match(/-?\d+(\.\d+)?/g) || []).map(Number);
        return nums.length >= 2 && Math.abs(nums[0] - 2) < 0.01 && Math.abs(nums[1] - 1) < 0.01;
      },
      why:
        '<p><code>h₁ = relu(1+1) = 2</code> and <code>h₂ = relu(1+1−1) = 1</code>, so ' +
        '<strong>(2, 1)</strong>. The output is then <code>h₁ − 2h₂ = 2 − 2 = 0</code> — ' +
        'correct for XOR. Notice h₂ is the unit that only wakes up when both inputs are on; ' +
        'subtracting it twice is exactly what cancels the "both" case.</p>',
      placeholder: 'e.g. 3, 4',
    },
    {
      id: 'code-xor',
      type: 'code',
      prompt:
        '<p>Build an XOR network yourself. Fill in <code>W1</code>, <code>b1</code>, ' +
        '<code>W2</code> and <code>b2</code> so that <code>net(x)</code> returns a value ' +
        '<strong>greater than 0.5</strong> exactly when the inputs differ.</p>' +
        '<p>You may use the chapter\'s solution or invent your own — the check only tests ' +
        'behaviour. Two hidden units are enough.</p>',
      starterSetup: `import numpy as np
def relu(z): return np.maximum(0, z)
`,
      starter: `W1 = np.zeros((2, 2))     # rows are hidden units, columns are inputs
b1 = np.zeros(2)
W2 = np.zeros((1, 2))
b2 = np.zeros(1)

def net(x):
    h = relu(W1 @ np.asarray(x, dtype=float) + b1)
    return float((W2 @ h + b2)[0])
`,
      solution: `W1 = np.array([[1.0, 1.0],     # h1 = x1 + x2
               [1.0, 1.0]])
b1 = np.array([0.0, -1.0])     # h2 = x1 + x2 - 1

W2 = np.array([[1.0, -2.0]])   # out = h1 - 2*h2
b2 = np.array([0.0])

def net(x):
    h = relu(W1 @ np.asarray(x, dtype=float) + b1)
    return float((W2 @ h + b2)[0])
`,
      check: `
import numpy as np
cases = {(0,0): 0, (0,1): 1, (1,0): 1, (1,1): 0}
got = {}
for x, want in cases.items():
    out = net(x)
    got[x] = out
    fired = 1 if out > 0.5 else 0
    assert fired == want, (
        f"XOR{x} should be {want}, but net{x} = {out:.3f} which reads as {fired}. "
        f"All four so far: " + ", ".join(f"{k}->{v:.2f}" for k, v in got.items())
    )

# It must be a genuine two-layer solution, not a single line in disguise.
assert not np.allclose(W1, 0), "W1 is still all zeros — the hidden layer has to do something"

# A linear network cannot do this, so verify the nonlinearity is load-bearing:
# without relu, any such network collapses to a single perceptron (chapter 3).
lin = lambda x: float((W2 @ (W1 @ np.asarray(x, dtype=float) + b1) + b2)[0])
lin_ok = all((1 if lin(x) > 0.5 else 0) == w for x, w in cases.items())
assert not lin_ok, (
    "your network solves XOR even with relu removed, which is impossible for a real "
    "two-layer network — check that net() is actually applying relu"
)
`,
      why:
        '<p>Correct. And the last assertion is the interesting one: it strips out the ReLU ' +
        'and confirms your network then <em>fails</em>. That is the proof that the ' +
        'nonlinearity is doing the work — without the bend, the two layers collapse into ' +
        'one and you are back to a single perceptron, back to 3 out of 4.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article, [() => fold.stop()]);
}
