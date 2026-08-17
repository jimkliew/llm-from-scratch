/* Chapter 3 — The neuron.

   One weighted sum and one squash. The entire unit. Everything else in deep
   learning is arrangements of this. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { neuronDiagram, ACTIVATIONS } from '../viz/neuron.js';
import { slider, segmented, controlRow, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'neuron';

const CELL_NEURON = `import numpy as np

def neuron(x, w, b, activation):
    """The complete computation. Three lines, and every model is made of it."""
    z = x @ w + b            # weighted sum (chapter 2's dot product!) plus bias
    return activation(z)     # squash it

# 'lambda' is just a shorthand for a tiny one-line function. This line means
# exactly the same as:  def relu(z): return np.maximum(0, z)
relu = lambda z: np.maximum(0, z)

x = np.array([1.0, 0.5, -1.0])    # the inputs
w = np.array([0.8, -0.4, 0.6])    # what this neuron cares about
b = 0.1                           # how eager it is to fire

print("z      =", x @ w + b)
print("output =", neuron(x, w, b, relu))

# Flip the sign of w[2] and run again. One weight changed the answer entirely.`;

const CELL_ACT = `import numpy as np
import viz

zs = np.linspace(-4, 4, 81)

viz.line([
    {"label": "ReLU",    "values": np.maximum(0, zs).tolist()},
    {"label": "sigmoid", "values": (1 / (1 + np.exp(-zs))).tolist()},
    {"label": "tanh",    "values": np.tanh(zs).tolist()},
], title="the three activations you will actually meet", xlabel="z (index over -4..4)")

# ReLU is the odd one out: it isn't smooth, it isn't bounded, and it's the one
# almost everything uses. Chapter 6 explains why that combination wins.`;

const CELL_GATE = `import numpy as np

# A neuron can implement logic. Here's AND: fire only when BOTH inputs are 1.
def step(z):
    return 1.0 if z > 0 else 0.0

w = np.array([1.0, 1.0])
b = -1.5                       # the bias sets the bar the sum has to clear

for x in [(0,0), (0,1), (1,0), (1,1)]:
    z = np.array(x) @ w + b
    print(f"{x} -> z={z:5.1f} -> {step(z):.0f}")

# Now make it OR by changing ONE number. (Hint: what bar should the sum clear?)`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Here is the entire unit that deep learning is built from. It takes some
    numbers in, and produces one number out. That is all it does.</p>

    <ol>
      <li><strong>Weigh</strong> each input by how much this neuron cares about
      it — that is a dot product, which you already know.</li>
      <li><strong>Add a bias</strong>: a fixed nudge up or down, setting how eager
      the neuron is to fire at all.</li>
      <li><strong>Squash</strong> the result through a simple non-linear function.</li>
    </ol>

    <div data-tex-block="\\text{output} = f\\!\\left(\\sum_i x_i w_i + b\\right)"></div>

    <p>Drag the weights below and watch what happens. The edges get thicker as a
    weight grows and change colour when it goes negative, so you can see the
    neuron's "opinion" about each input directly.</p>

    <div data-mount="lab"></div>

    <p>Two things are worth playing with specifically:</p>

    <ul>
      <li>Set a weight to <strong>zero</strong>. That input stops mattering
      entirely — the neuron has learned to ignore it. Real trained networks are
      full of near-zero weights.</li>
      <li>Push the bias very negative with ReLU selected. The output sticks at
      exactly <strong>0</strong> no matter what the inputs do. The neuron is
      switched off — and, as chapter 6 will show, a neuron stuck at zero also
      stops learning.</li>
    </ul>

    <div class="note">
      <span class="note-title">A word you will now see constantly: <em>parameter</em></span>
      <p>The weights and the bias are the numbers that <strong>learning
      changes</strong>. Together they are called the neuron's
      <strong>parameters</strong>.</p>
      <p>The inputs are not parameters — they change with every example. The
      parameters are what the network keeps, and what training adjusts. When you
      read that a model "has 70 billion parameters", that is this count: 70
      billion weights and biases, every one of them a number found by the
      procedure in chapter 6.</p>
    </div>

    <h2>In code</h2>

    <p>The diagram above and the function below are the same thing.</p>

    <div data-mount="cell-neuron"></div>

    <h2>Why squash at all?</h2>

    <p>This is the part that is easy to skip past and genuinely important.</p>

    <p>Without step 3, a neuron computes a weighted sum — and a weighted sum of
    weighted sums is <em>still just a weighted sum</em>. Stack a thousand of those
    layers and you can prove, in one line of algebra, that the whole tower
    collapses to a single layer. It could never learn anything a straight line
    couldn't.</p>

    <div class="note">
      <span class="note-title">The bend is the point</span>
      <p>The activation function's job is to put a <strong>bend</strong> in the
      line. That is the whole requirement — it doesn't need to be smooth, or
      bounded, or biologically plausible. It needs to not be straight. Once each
      layer can bend, stacking them lets the network carve up space in
      arbitrarily complicated ways.</p>
    </div>

    <div data-mount="cell-act"></div>

    <p>ReLU — <code>max(0, z)</code> — is the strangest of these and the one that
    won. It has a corner rather than a curve, it is unbounded above, and half of
    it is exactly flat. It is also fast to compute and, crucially, does not
    squash gradients toward zero for large inputs the way sigmoid does. Chapter 6
    is where that turns out to matter enormously.</p>

    <h2>A neuron can do logic</h2>

    <p>Before neurons learned anything, people wired them by hand. This one
    computes AND: it fires only when both inputs are on.</p>

    <div data-mount="cell-gate"></div>

    <p>Change the bias to <code>-0.5</code> and it becomes OR. That single number
    is the difference between "both" and "either" — which is a good early sense of
    how much a network's behaviour lives in numbers rather than in structure.</p>

    <div class="note warn">
      <span class="note-title">The famous limitation</span>
      <p>Try to build XOR — fire when the inputs <em>differ</em> — with one neuron
      and you will fail, no matter what numbers you choose. A single neuron can
      only cut its input space with one straight line, and no straight line
      separates <code>(0,1),(1,0)</code> from <code>(0,0),(1,1)</code>.</p>
      <p>This limitation, published in 1969, largely stalled the field for a
      decade. The fix is embarrassingly simple: use two layers. That's chapter 4.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- interactive neuron -------------------------------------------------- */

  const labFig = figure({
    title: 'One neuron, wired live',
    hint: 'move the sliders',
    caption:
      'Edge <strong>thickness</strong> is the size of the weight; <strong>colour</strong> is ' +
      'its sign — teal for positive ("more of this input, more output"), rose for negative ' +
      '("more of this input, less output"). The bias is drawn as a dashed edge because it is ' +
      'an input that is always on.',
    alt:
      'A diagram of one neuron: three input values on the left, each connected by a weighted ' +
      'edge to a summing node, plus a bias edge from below. The sum then passes through an ' +
      'activation function and out to a single output value. Sliders below control each ' +
      'weight, the bias, and the inputs; a readout spells out the arithmetic term by term.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');
  const diagram = neuronDiagram(body, {
    inputs: [1.0, 0.5, -1.0],
    weights: [0.8, -0.4, 0.6],
    bias: 0.1,
    activation: 'relu',
  });

  const weights = [0.8, -0.4, 0.6];
  const inputs = [1.0, 0.5, -1.0];

  const wSliders = weights.map((w, i) => slider({
    label: `weight w${i}`,
    min: -2, max: 2, step: 0.05, value: w,
    onInput: (v) => { weights[i] = v; diagram.update({ weights: [...weights] }); },
  }));

  const xSliders = inputs.map((x, i) => slider({
    label: `input x${i}`,
    min: -2, max: 2, step: 0.05, value: x,
    onInput: (v) => { inputs[i] = v; diagram.update({ inputs: [...inputs] }); },
  }));

  const biasSlider = slider({
    label: 'bias b',
    min: -3, max: 3, step: 0.05, value: 0.1,
    onInput: (v) => diagram.update({ bias: v }),
  });

  const actPicker = segmented({
    label: 'activation',
    value: 'relu',
    options: Object.entries(ACTIVATIONS).map(([value, a]) => ({ value, label: a.label })),
    onChange: (v) => diagram.update({ activation: v }),
  });

  const reset = actionButton('Reset', () => {
    weights.splice(0, 3, 0.8, -0.4, 0.6);
    inputs.splice(0, 3, 1.0, 0.5, -1.0);
    wSliders.forEach((s, i) => { s.value = weights[i]; });
    xSliders.forEach((s, i) => { s.value = inputs[i]; });
    biasSlider.value = 0.1;
    actPicker.value = 'relu';
    diagram.update({ weights: [...weights], inputs: [...inputs], bias: 0.1, activation: 'relu' });
  });

  body.append(
    controlRow(...wSliders),
    controlRow(...xSliders),
    controlRow(biasSlider),
    el('div', { class: 'control-row' }, actPicker.node, reset),
  );

  /* --- cells --------------------------------------------------------------- */

  mount(article, 'cell-neuron', codeCell({ code: CELL_NEURON, title: 'the whole neuron' }).node);
  mount(article, 'cell-act', codeCell({ code: CELL_ACT, title: 'the three activations, plotted' }).node);
  mount(article, 'cell-gate', codeCell({ code: CELL_GATE, title: 'a hand-wired AND gate' }).node);

  /* --- under the hood ------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: the collapse proof, and why ReLU won', `
    <p><strong>Why linear layers collapse.</strong> Suppose two layers with no
    activation. Layer one computes <span data-tex="h = W_1 x + b_1"></span>, layer
    two computes <span data-tex="y = W_2 h + b_2"></span>. Substituting:</p>
    <div data-tex-block="y = W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2)"></div>
    <p>Set <span data-tex="W' = W_2 W_1"></span> and
    <span data-tex="b' = W_2 b_1 + b_2"></span> and you have
    <span data-tex="y = W'x + b'"></span> — a single layer. The argument extends to
    any depth by induction, so a hundred linear layers have exactly the expressive
    power of one. Depth buys you nothing at all without a non-linearity.</p>

    <p><strong>What ReLU actually buys.</strong> Its derivative is 1 for
    <span data-tex="z > 0"></span> and 0 otherwise — no shrinking factor. Sigmoid's
    derivative is <span data-tex="\\sigma(z)(1-\\sigma(z))"></span>, which peaks at
    0.25 and decays fast. In a network <span data-tex="L"></span> layers deep,
    gradients multiply through every layer, so sigmoid contributes a factor of at
    most <span data-tex="0.25^L"></span>. At ten layers that is
    <span data-tex="10^{-6}"></span>: the early layers receive essentially no
    signal and never learn. This is the <em>vanishing gradient problem</em>, and it
    is the single biggest reason deep networks didn't work before roughly 2011.</p>

    <p><strong>The cost of ReLU.</strong> A unit whose input is negative for every
    example in the data has gradient exactly zero, forever — no gradient means no
    update, and no update means the input stays negative. The unit is dead. Leaky
    ReLU (<span data-tex="\\max(0.01z, z)"></span>) and GELU (a smooth
    approximation used in most production transformers) both exist to keep a
    trickle of gradient flowing through the negative half. The model you train
    later in this course uses plain ReLU — it is simpler to differentiate by
    hand, and at that size the difference does not show.</p>

    <p><strong>Universality.</strong> A network with one hidden layer and enough
    units can approximate any continuous function on a bounded domain to any
    accuracy — the universal approximation theorem. Cybenko's 1989 proof covers
    <em>sigmoidal</em> units specifically; the generalisation that also covers ReLU
    (and any non-polynomial activation) is Leshno, Lin, Pinkus &amp; Schocken, 1993,
    with Hornik, Stinchcombe &amp; White, 1989 for the general multilayer case. It is
    often quoted as if it settles things; it does not. It says nothing about <em>how
    many</em> units you need, and the answer is frequently exponential in the input
    dimension, and nothing about whether gradient descent can actually find those
    weights. Depth is what makes the required width manageable in practice.</p>
  `));

  /* --- exercises ------------------------------------------------------------ */

  mount(article, 'papers', papers([
    {
      year: 1989,
      title: 'Approximation by Superpositions of a Sigmoidal Function',
      authors: 'George Cybenko — universality, for sigmoidal units',
      url: 'https://link.springer.com/article/10.1007/BF02551274',
    },
    {
      year: 1991,
      title: 'Untersuchungen zu dynamischen neuronalen Netzen',
      authors: 'Sepp Hochreiter — the vanishing gradient problem, first identified',
      url: 'https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf',
    },
    {
      year: 1994,
      title: 'Learning Long-Term Dependencies with Gradient Descent is Difficult',
      authors: 'Bengio, Simard & Frasconi — the same result, in English, with the analysis',
      url: 'https://ieeexplore.ieee.org/document/279181',
    },
    {
      year: 2011,
      title: 'Deep Sparse Rectifier Neural Networks',
      authors: 'Glorot, Bordes & Bengio — why ReLU works, and works better',
      url: 'https://proceedings.mlr.press/v15/glorot11a.html',
    },
    {
      year: 2016,
      title: 'Gaussian Error Linear Units (GELUs)',
      authors: 'Dan Hendrycks & Kevin Gimpel — the smooth ReLU used in most transformers',
      url: 'https://arxiv.org/abs/1606.08415',
    },
  ]));

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-nonlinear',
      type: 'choice',
      prompt: '<p>Why does a neuron need an activation function at all?</p>',
      choices: [
        { text: 'To keep the output between 0 and 1.',
          why: 'Some activations do that (sigmoid), but ReLU is unbounded above and works better. Bounding is not the reason.' },
        { text: 'Because without a bend, stacking layers gains you nothing — the whole network collapses to a single linear layer.',
          correct: true,
          why: 'Exactly. W₂(W₁x + b₁) + b₂ is just W′x + b′. Depth only buys expressive power once each layer can bend.' },
        { text: 'To make the maths differentiable so gradient descent works.',
          why: 'Backwards: the weighted sum is already perfectly differentiable. ReLU actually introduces a point where the derivative is undefined, and it wins anyway.' },
        { text: 'To speed up training.',
          why: 'ReLU is cheap, which helps, but a sigmoid network trains slower and still works. Speed is a side benefit, not the reason.' },
      ],
    },
    {
      id: 'dead-relu',
      type: 'choice',
      prompt:
        '<p>A ReLU neuron\'s weighted sum <code>z</code> is negative for <em>every</em> ' +
        'example in the training set. What happens to it during training?</p>',
      choices: [
        { text: 'It outputs 0 but keeps learning normally.',
          why: 'It outputs 0, but it does not keep learning — that is the trap. Look at ReLU\'s derivative where z < 0.' },
        { text: 'It outputs 0 and stops learning entirely — it is "dead".',
          correct: true,
          why: 'Right. ReLU\'s derivative is 0 for negative z, so no gradient reaches its weights, so they never change, so z stays negative. Leaky ReLU and GELU exist precisely to keep a trickle of gradient flowing.' },
        { text: 'Its weights grow until z becomes positive.',
          why: 'Nothing pushes them there. With zero gradient, the weights receive no update at all.' },
        { text: 'It is automatically removed from the network.',
          why: 'Nothing removes it. It sits there consuming compute and contributing nothing — which is why people measure how many of their units are dead.' },
      ],
    },
    {
      id: 'or-gate',
      type: 'code',
      prompt:
        '<p>The AND gate above used <code>w = [1, 1]</code> and <code>b = -1.5</code>. ' +
        'Set <code>b</code> so the same neuron computes <strong>OR</strong> — fire when ' +
        '<em>either</em> input is 1.</p>' +
        '<p>Think about the bar the weighted sum has to clear: OR needs a sum of 1 to pass, ' +
        'AND needs a sum of 2.</p>',
      starterSetup: `import numpy as np
def step(z):
    return 1.0 if z > 0 else 0.0
`,
      starter: `w = np.array([1.0, 1.0])
b = -1.5     # <- change this one number

def gate(x):
    return step(np.array(x) @ w + b)
`,
      solution: `w = np.array([1.0, 1.0])
b = -0.5     # a single 1 now clears the bar

def gate(x):
    return step(np.array(x) @ w + b)
`,
      check: `
assert gate((0, 0)) == 0.0, "OR of (0,0) should be 0, but your neuron fired"
assert gate((0, 1)) == 1.0, "OR of (0,1) should be 1 — a single input should be enough"
assert gate((1, 0)) == 1.0, "OR of (1,0) should be 1 — a single input should be enough"
assert gate((1, 1)) == 1.0, "OR of (1,1) should be 1"
`,
      why:
        '<p>Correct — any bias strictly between −1 and 0 works. The weights decide ' +
        '<em>what the neuron measures</em>; the bias decides <em>how much is enough</em>.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
