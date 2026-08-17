/* Chapter 5 — Loss and gradient descent.

   Two ideas: measure how wrong you are with a single number, then repeatedly
   step downhill. Everything about training is these two things. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { lossCurve1D, lossSurface2D, SURFACES } from '../viz/losslandscape.js';
import { MLP, DATASETS, boundaryPlot } from '../viz/network.js';
import { slider, segmented, controlRow, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'gradient-descent';

const CELL_LOSS = `import numpy as np

# The model's guesses, and what the answers should have been.
pred   = np.array([0.9, 0.2, 0.8, 0.3])
actual = np.array([1.0, 0.0, 1.0, 0.0])

# Mean squared error: how far off, squared, averaged.
mse = np.mean((pred - actual) ** 2)
print("MSE :", mse)

# Squaring does two jobs: it makes every error positive (so +2 and -2 don't
# cancel out), and it punishes big mistakes far more than small ones.
print()
print("error of 0.1 costs", 0.1**2)
print("error of 1.0 costs", 1.0**2, "-- 100x more, not 10x")`;

const CELL_SLOPE = `import numpy as np

def loss(w):
    return (w - 1.5) ** 2 + 0.4        # a made-up loss for one weight

def slope_numerically(w, h=1e-5):
    """How much does the loss change if I nudge w a tiny bit?"""
    return (loss(w + h) - loss(w - h)) / (2 * h)

for w in [-1.0, 0.0, 1.5, 3.0]:
    s = slope_numerically(w)
    direction = "decrease w" if s > 0 else "increase w" if s < 0 else "stop"
    print(f"w={w:5.1f}  loss={loss(w):6.3f}  slope={s:+7.3f}  ->  {direction}")

# The slope always points UPHILL. So to go downhill: move the OPPOSITE way.
# That single sentence is gradient descent.`;

const CELL_DESCENT = `import numpy as np
import viz

def loss(w):  return (w - 1.5) ** 2 + 0.4
def grad(w):  return 2 * (w - 1.5)

w  = -2.5        # start somewhere wrong
lr = 0.1         # the learning rate: how big a step to take

history = []
for step in range(40):
    history.append(loss(w))
    w = w - lr * grad(w)          # <-- the whole algorithm, one line

print("final w    :", round(w, 4), " (the true minimum is 1.5)")
print("final loss :", round(loss(w), 6))

viz.line(history, label="loss", title="loss over 40 steps", xlabel="step")

# Try lr = 0.9  -> still works, but it oscillates wildly on the way down.
# Try lr = 1.1  -> the loss multiplies by 1.44 every step, forever.
# Try lr = 0.01 -> perfectly stable and far too slow to arrive.`;

const CELL_TRAIN = `import numpy as np
import viz

# A tiny network learning XOR, written out in full. No frameworks.
rng = np.random.default_rng(0)
X = np.array([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
Y = np.array([[0.], [1.], [1.], [0.]])

W1 = rng.normal(0, 1, (2, 4));  b1 = np.zeros(4)
W2 = rng.normal(0, 1, (4, 1));  b2 = np.zeros(1)
lr = 0.5

losses = []
for step in range(4000):
    # forward
    h    = np.maximum(0, X @ W1 + b1)
    pred = 1 / (1 + np.exp(-(h @ W2 + b2)))
    losses.append(float(np.mean((pred - Y) ** 2)))

    # backward (chapter 6 derives every one of these lines)
    d_pred = 2 * (pred - Y) * pred * (1 - pred) / len(X)   # d(mean squared error)/d(pred)
    d_W2, d_b2 = h.T @ d_pred, d_pred.sum(0)
    d_h  = (d_pred @ W2.T) * (h > 0)
    d_W1, d_b1 = X.T @ d_h, d_h.sum(0)

    # step downhill
    W1 -= lr * d_W1;  b1 -= lr * d_b1
    W2 -= lr * d_W2;  b2 -= lr * d_b2

viz.line(losses[::20], label="loss", title="XOR being learned", xlabel="step / 20")
print("predictions:", pred.ravel().round(3))
print("targets    :", Y.ravel())`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Chapter 4 ended with a problem: a network can express the right shape, but
    random weights essentially never find it. We need a way to <em>improve</em> a
    guess rather than replace it.</p>

    <p>That takes two ingredients, and this chapter is just those two.</p>

    <h2>1. Measure the wrongness</h2>

    <p>First, collapse "how badly is this model doing?" into a single number,
    called the <strong>loss</strong>. Lower is better; zero is perfect. The
    simplest version squares each mistake and averages:</p>

    <div data-tex-block="L = \\frac{1}{n}\\sum_{i=1}^{n} (\\hat{y}_i - y_i)^2"></div>

    <div data-mount="cell-loss"></div>

    <p>Squaring is doing real work there. It makes every error count as positive,
    so being 2 too high and 2 too low don't cancel into "perfect". And it punishes
    large mistakes disproportionately, which tells the model that one catastrophic
    error matters more than ten small ones.</p>

    <h2>2. Find which way is downhill</h2>

    <p>Now the key move. Change one weight slightly and the loss changes a
    little. The ratio — how much the loss moves per unit of weight — is the
    <strong>slope</strong>, or in more dimensions, the <strong>gradient</strong>.</p>

    <div data-mount="cell-slope"></div>

    <p>Read the output carefully. The slope is positive on the right of the
    minimum and negative on the left. It always points <em>uphill</em>. So to
    reduce the loss, move the opposite way:</p>

    <div data-tex-block="w \\leftarrow w - \\eta \\, \\frac{\\partial L}{\\partial w}"></div>

    <p>That is gradient descent, complete. The <span data-tex="\\eta"></span> is
    the <strong>learning rate</strong>: how far to step. Everything else in this
    course is detail on top of this line.</p>

    <div class="note">
      <span class="note-title">Two symbols, no new ideas</span>
      <p><span data-tex="\\frac{\\partial L}{\\partial w}"></span> is just the
      <strong>slope</strong> you measured a moment ago with
      <code>slope_numerically</code> — "if I nudge <span data-tex="w"></span> up
      a little, how much does the loss change?" The curly
      <span data-tex="\\partial"></span> is used instead of a straight
      <span data-tex="d"></span> only because <span data-tex="L"></span> depends
      on many weights and we are asking about one of them at a time. Read it out
      loud as "the slope of <span data-tex="L"></span> with respect to
      <span data-tex="w"></span>".</p>
      <p><span data-tex="\\leftarrow"></span> means "becomes". It is an
      assignment, exactly like <code>w = w - ...</code> in the code.</p>
    </div>

    <div data-mount="curve"></div>

    <h2>The learning rate is the whole difficulty</h2>

    <p>Step too small and training takes forever. Step too large and you leap
    clean over the valley to somewhere worse — and then overshoot harder next
    time, and diverge.</p>

    <div data-mount="cell-descent"></div>

    <p>Run it, then set <code>lr = 1.1</code> and run it again. Every step now
    multiplies the loss by <strong>1.44</strong>: roughly 1,500× larger after twenty
    steps, and over two million times larger after forty, growing without bound. It will not
    recover, and no amount of extra training helps — each overshoot is larger
    than the last.</p>

    <p>This is not a rare edge case. It is the single most common way a training
    run dies.</p>

    <h2>Two dimensions, and the trouble that appears</h2>

    <p>With two weights the loss becomes a landscape and descent becomes a path
    across it. Click anywhere to drop the ball there, then press Descend.</p>

    <div data-mount="surface"></div>

    <p>Work through the surfaces in order — each one shows a different way this
    can go wrong:</p>

    <ul>
      <li><strong>Simple bowl</strong> — a well-behaved problem. Descent walks
      almost straight to the bottom.</li>
      <li><strong>Narrow valley</strong> — the gradient points mostly <em>across</em>
      the valley rather than <em>along</em> it, so the path bounces between the walls
      and creeps forward. Real loss surfaces look like this constantly, and it is
      why momentum and Adam exist.</li>
      <li><strong>Bumpy</strong> — click different starting points. Where you begin
      decides which minimum you fall into.</li>
      <li><strong>Saddle</strong> — flat in the middle, so the gradient nearly
      vanishes and progress stalls even though this is not a minimum at all. In
      high dimensions these vastly outnumber genuine local minima.</li>
    </ul>

    <div class="note">
      <span class="note-title">A billion dimensions</span>
      <p>You can draw a landscape for two weights. A real model has billions, and
      that surface cannot be drawn or imagined — but the arithmetic is unchanged:
      compute the slope in every direction at once, take one step against it,
      repeat a few hundred thousand times.</p>
      <p>Which leaves exactly one question: how do you get the slope for a billion
      weights without nudging each one separately? That is the next chapter, and the
      answer is what made all of this possible.</p>
    </div>

    <h2>Watch it actually learn</h2>

    <p>Here is everything so far, working: the XOR network from chapter 4, finding
    its own weights.</p>

    <div data-mount="cell-train"></div>

    <p>And the same thing, live — press Train and watch the boundary bend itself
    into shape.</p>

    <div data-mount="lab"></div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-loss', codeCell({ code: CELL_LOSS, title: 'measuring wrongness' }).node);
  mount(article, 'cell-slope', codeCell({ code: CELL_SLOPE, title: 'which way is uphill?' }).node);
  mount(article, 'cell-descent', codeCell({ code: CELL_DESCENT, title: 'gradient descent in one loop' }).node);
  mount(article, 'cell-train', codeCell({ code: CELL_TRAIN, title: 'a network learning XOR from scratch' }).node);

  /* --- 1-D curve ------------------------------------------------------------ */

  const curveFig = figure({
    title: 'One weight, one slope',
    hint: 'step through it',
    caption:
      'The dashed line is the <strong>tangent</strong> — the slope at the current point, which ' +
      'is what "gradient" means. Each step moves the weight against that slope, by an amount ' +
      'the learning rate controls. Notice the steps get smaller near the bottom without ' +
      'anything telling them to: the slope itself is shrinking.',
    alt:
      'A U-shaped loss curve plotted against a single weight value. A marker sits on the ' +
      'curve with a dashed tangent line showing the slope there. Pressing Step moves the ' +
      'marker downhill; faded dots record every position visited. A readout shows the ' +
      'weight, the loss, the slope, and the arithmetic of the next step. With the learning ' +
      'rate above 1 the marker overshoots further each time and the readout reports ' +
      'divergence.',
  });
  mount(article, 'curve', curveFig);

  const curveBody = curveFig.querySelector('.fig-body');
  const curve = lossCurve1D(curveBody, { lr: 0.25 });

  const lrSlider = slider({
    label: 'learning rate η',
    min: 0.01, max: 1.2, step: 0.01, value: 0.25,
    format: (v) => v.toFixed(2),
    onInput: (v) => curve.set({ lr: v }),
  });

  let curveTimer = null;
  const stepBtn = actionButton('Step', () => curve.step(), { primary: true });
  const runBtn = actionButton('Run 20', () => {
    if (curveTimer) return;
    let n = 0;
    curveTimer = setInterval(() => {
      curve.step();
      if (++n >= 20) { clearInterval(curveTimer); curveTimer = null; }
    }, 90);
  });
  const resetBtn = actionButton('Reset', () => {
    if (curveTimer) { clearInterval(curveTimer); curveTimer = null; }
    curve.reset();
  });

  curveBody.append(
    controlRow(lrSlider),
    el('div', { class: 'control-row' }, stepBtn, runBtn, resetBtn),
  );

  /* --- 2-D surface ---------------------------------------------------------- */

  const surfFig = figure({
    title: 'Two weights, a landscape',
    hint: 'click to move the starting point',
    caption:
      'Dark is low loss, light is high. The amber trail is the path gradient descent takes. ' +
      'The cross marks the true minimum where there is one obvious one.',
    alt:
      'A contour map of a loss surface over two weights, shaded dark where the loss is low. ' +
      'An amber path traces the route gradient descent takes from a chosen starting point, ' +
      'one dot per step. Controls select between four surfaces — a simple bowl, a narrow ' +
      'valley, a bumpy surface with several minima, and a saddle — and adjust the learning ' +
      'rate. On the narrow valley the path zig-zags between the steep walls while making ' +
      'slow progress along the shallow direction.',
  });
  mount(article, 'surface', surfFig);

  const surfBody = surfFig.querySelector('.fig-body');
  const surfHost = el('div', { style: 'display:flex;justify-content:center' });
  surfBody.append(surfHost);

  const surface = lossSurface2D(surfHost, { surface: 'bowl', lr: 0.15 });
  const surfNote = el('span', { class: 'fig-hint' }, SURFACES.bowl.note);

  const surfPicker = segmented({
    label: 'surface',
    value: 'bowl',
    options: Object.entries(SURFACES).map(([value, s]) => ({ value, label: s.label })),
    onChange: (v) => { surface.set({ surface: v }); surfNote.textContent = SURFACES[v].note; },
  });

  const surfLr = slider({
    label: 'learning rate η',
    min: 0.01, max: 0.6, step: 0.005, value: 0.15,
    format: (v) => v.toFixed(3),
    onInput: (v) => surface.set({ lr: v }),
  });

  surfBody.append(
    el('div', { class: 'control-row' }, surfPicker.node, surfLr.node),
    el('div', { class: 'control-row' },
      actionButton('Descend', () => surface.run(), { primary: true }),
      actionButton('One step', () => surface.step()),
      actionButton('Reset', () => surface.reset()),
      surfNote),
  );

  /* --- live training -------------------------------------------------------- */

  const labFig = figure({
    title: 'The same boundary, learned instead of guessed',
    hint: 'press Train',
    caption:
      'Identical network to chapter 4 — the only difference is that the weights are now ' +
      'being <em>improved</em> rather than re-rolled. Compare how long this takes with how ' +
      'many times you pressed randomise.',
    alt:
      'The decision boundary plot from the previous chapter, with a Train button. Pressing ' +
      'it repeatedly applies gradient descent steps, and the shaded boundary deforms to fit ' +
      'the data while a readout reports rising accuracy.',
  });
  mount(article, 'lab', labFig);

  const labBody = labFig.querySelector('.fig-body');
  const plotHost = el('div', { style: 'display:flex;justify-content:center' });
  labBody.append(plotHost);

  const trainState = { dataset: 'xor', epochs: 0 };
  let data = DATASETS.xor.make();
  let mlp = new MLP([2, 8, 1], 7);
  let plot = boundaryPlot(plotHost, { mlp, data });
  const epochLabel = el('span', { class: 'fig-hint' }, 'not trained yet');

  let trainTimer = null;
  function stopTraining() {
    if (trainTimer) { clearInterval(trainTimer); trainTimer = null; }
    trainBtn.textContent = 'Train';
  }

  const trainBtn = actionButton('Train', () => {
    if (trainTimer) { stopTraining(); return; }
    trainBtn.textContent = 'Pause';
    trainTimer = setInterval(() => {
      for (let i = 0; i < 12; i++) mlp.step(data, 0.6);
      trainState.epochs += 12;
      plot.draw();
      epochLabel.textContent = `${trainState.epochs} steps`;
      if (trainState.epochs > 6000) stopTraining();
    }, 40);
  }, { primary: true });

  function rebuildLab() {
    stopTraining();
    trainState.epochs = 0;
    data = DATASETS[trainState.dataset].make();
    mlp = new MLP([2, 8, 1], Math.floor(Math.random() * 100000));
    plot = boundaryPlot(plotHost, { mlp, data });
    epochLabel.textContent = 'not trained yet';
  }

  const labPicker = segmented({
    label: 'dataset',
    value: 'xor',
    options: Object.entries(DATASETS).map(([value, d]) => ({ value, label: d.label })),
    onChange: (v) => { trainState.dataset = v; rebuildLab(); },
  });

  labBody.append(
    el('div', { class: 'control-row' }, labPicker.node),
    el('div', { class: 'control-row' }, trainBtn, actionButton('Start over', rebuildLab), epochLabel),
  );

  /* --- under the hood -------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: convergence, momentum, and why nobody uses plain SGD', `
    <p><strong>When does a fixed learning rate work?</strong> If the loss is convex
    and its gradient is <span data-tex="L"></span>-Lipschitz — meaning the slope
    itself can't change faster than <span data-tex="L"></span> — then gradient
    descent provably converges for any
    <span data-tex="\\eta < 2/L"></span>, and fastest near
    <span data-tex="\\eta = 1/L"></span>. Beyond
    <span data-tex="2/L"></span> each step overshoots by more than it gained and
    the iterates diverge geometrically. That is exactly the explosion you saw at
    <code>lr = 1.1</code>: for
    <span data-tex="L(w)=(w-1.5)^2"></span> the second derivative is 2, so the
    threshold is precisely 1.</p>

    <p><strong>Why the narrow valley is slow.</strong> The relevant quantity is the
    <em>condition number</em> — the ratio of the largest to smallest curvature. Your
    learning rate is capped by the steepest direction, but progress along the
    shallowest direction is governed by the smallest, so the number of steps scales
    with that ratio. The valley surface has curvatures of 0.12 and 4.4, a ratio of
    about 37. Real deep networks routinely hit ratios in the thousands.</p>

    <p><strong>Momentum.</strong> Accumulate a velocity instead of stepping on the
    raw gradient:</p>
    <div data-tex-block="v \\leftarrow \\beta v + \\nabla L, \\qquad w \\leftarrow w - \\eta v"></div>
    <p>Oscillations across the valley alternate in sign and cancel in the running
    average; consistent progress along the valley accumulates. With
    <span data-tex="\\beta = 0.9"></span> the effective step along a consistent
    direction is roughly ten times larger.</p>

    <p><strong>Adam</strong> adds per-parameter scaling: it divides each
    coordinate's step by a running estimate of that coordinate's gradient
    magnitude, so rarely-updated parameters take proportionally larger steps. That
    is why it copes with the wildly different gradient scales in a transformer, and
    why essentially every model in this course's later chapters was trained with it
    rather than the plain rule above.</p>

    <p><strong>Stochastic gradient descent.</strong> Computing the loss over the
    entire dataset for one step is unaffordable at scale, so real training uses a
    random <em>minibatch</em> — a few hundred examples — as an unbiased estimate of
    the true gradient. The noise this introduces turns out to help: it shakes the
    optimiser out of the sharp, narrow minima that generalise badly.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 1847,
      title: 'Méthode générale pour la résolution des systèmes d\'équations simultanées',
      authors: 'Augustin-Louis Cauchy — the first description of gradient descent',
      url: 'https://gallica.bnf.fr/ark:/12148/bpt6k2982c/f540',
    },
    {
      year: 1951,
      title: 'A Stochastic Approximation Method',
      authors: 'Herbert Robbins & Sutton Monro — why a noisy gradient still converges',
      url: 'https://doi.org/10.1214/aoms/1177729586',
    },
    {
      year: 2014,
      title: 'Adam: A Method for Stochastic Optimization',
      authors: 'Diederik Kingma & Jimmy Ba',
      url: 'https://arxiv.org/abs/1412.6980',
    },
  ]));

  /* --- exercises ------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'sign',
      type: 'choice',
      prompt:
        '<p>Why does the update rule <em>subtract</em> the gradient rather than add it?</p>',
      choices: [
        { text: 'To keep the weights small.',
          why: 'It does not, in general — weights can grow without limit under this rule. Shrinking weights is a separate mechanism (weight decay).' },
        { text: 'Because the gradient points in the direction of steepest increase, and we want to decrease the loss.',
          correct: true,
          why: 'Exactly. The gradient is defined as the uphill direction, so the downhill direction is its negative. Flip the minus sign and you have gradient ascent — a perfectly good algorithm for maximising something, which is how the RL in chapter 17 works.' },
        { text: 'Because the loss is always positive.',
          why: 'Many losses are always positive, but that has nothing to do with the sign of the update. Adding the gradient to a positive loss would simply make it larger.' },
        { text: 'It is a convention; adding would work equally well.',
          why: 'Try it — adding moves you reliably uphill and the loss grows every step. The sign is load-bearing.' },
      ],
    },
    {
      id: 'lr-too-big',
      type: 'choice',
      prompt:
        '<p>You are training a model and the loss rises steadily, reaching <code>inf</code> ' +
        'after a few dozen steps. What is the first thing to try?</p>',
      choices: [
        { text: 'Train for longer — it will settle down.',
          why: 'It will not. Divergence compounds: each overshoot is larger than the last, so more steps make it strictly worse.' },
        { text: 'Lower the learning rate.',
          why: 'Right, and by a lot — try dividing by 10, not by 2. A loss that increases monotonically from the start is the signature of steps that are too large, and it is by far the most common training failure.',
          correct: true },
        { text: 'Add more layers.',
          why: 'That makes the problem harder, not easier. A deeper network typically needs a *smaller* learning rate, not a bigger model.' },
        { text: 'Use a bigger dataset.',
          why: 'More data does not change the step size. The model is diverging on the data it already has.' },
      ],
    },
    {
      id: 'code-descent',
      type: 'code',
      prompt:
        '<p>Implement <code>descend(grad, start, lr, steps)</code>: begin at <code>start</code>, ' +
        'take <code>steps</code> gradient-descent steps using the supplied <code>grad</code> ' +
        'function, and return the <strong>list of every position visited</strong>, including ' +
        'the starting one.</p>' +
        '<p>So <code>steps=3</code> returns a list of length 4.</p>',
      starterSetup: 'import numpy as np\n',
      starter: `def descend(grad, start, lr, steps):
    # Return every position visited, starting position first.
    pass
`,
      solution: `def descend(grad, start, lr, steps):
    w = start
    path = [w]
    for _ in range(steps):
        w = w - lr * grad(w)
        path.append(w)
    return path
`,
      check: `
g = lambda w: 2 * (w - 1.5)
path = descend(g, -2.5, 0.1, 3)
assert path is not None, "descend returned None — did you forget to return the path?"
assert len(path) == 4, f"with steps=3 the path should have 4 entries (start + 3 steps), got {len(path)}"
assert abs(path[0] - (-2.5)) < 1e-9, "the first entry should be the starting position"
assert abs(path[1] - (-1.7)) < 1e-6, f"after one step from -2.5 with lr=0.1 you should be at -1.7, got {path[1]}"
long = descend(g, -2.5, 0.1, 200)
assert abs(long[-1] - 1.5) < 1e-3, "after 200 steps it should have essentially reached the minimum at 1.5"
`,
      why:
        '<p>That loop is, genuinely, how every model in this course was trained. The only ' +
        'things real training adds are a smarter step rule and a way to get the gradient ' +
        'cheaply — which is next.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article, [
    () => { if (curveTimer) clearInterval(curveTimer); },
    () => stopTraining(),
  ]);
}
