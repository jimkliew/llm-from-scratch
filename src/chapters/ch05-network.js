/* Chapter 4 — Networks and the forward pass.

   Stacking neurons into layers, why that becomes a matrix multiply, and what
   architecture actually buys you: the set of shapes the model can express. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { MLP, DATASETS, boundaryPlot } from '../viz/network.js';
import { slider, segmented, controlRow, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'network';

const CELL_LAYER = `import numpy as np

# One neuron was: x @ w + b, with w a vector.
# A LAYER of neurons is the same thing with w a matrix — one row per neuron.

x = np.array([1.0, 0.5])          # 2 inputs

W = np.array([[ 1.0,  1.0],       # neuron 0 cares about both inputs, positively
              [ 1.0,  1.0],       # neuron 1, same
              [-2.0,  0.5]])      # neuron 2 dislikes input 0
b = np.array([0.0, -1.0, 0.3])

z = W @ x + b                      # all three neurons at once
h = np.maximum(0, z)               # ReLU, applied element-wise

print("shapes :", W.shape, "@", x.shape, "->", z.shape)
print("z      :", z)
print("hidden :", h)

# Add a fourth row to W (and a fourth number to b) and run again.
# Every row you add is one more neuron in this layer.`;

const CELL_FORWARD = `import numpy as np

def forward(x, params):
    """A whole network: alternate 'multiply by a matrix' and 'bend'."""
    W1, b1, W2, b2 = params
    h = np.maximum(0, W1 @ x + b1)     # hidden layer  (matrix multiply, then bend)
    return W2 @ h + b2                 # output layer  (no bend on the last one)

params = (
    np.array([[1.0, 1.0], [1.0, 1.0]]),   # W1: 2 hidden neurons, 2 inputs each
    np.array([0.0, -1.0]),                # b1
    np.array([[1.0, -2.0]]),              # W2: 1 output neuron
    np.array([0.0]),                      # b2
)

for x in [(0,0), (0,1), (1,0), (1,1)]:
    print(x, "->", forward(np.array(x, dtype=float), params))`;

const CELL_XOR = `import numpy as np

# Chapter 3 ended with a challenge: one neuron cannot do XOR.
# Two layers can — and here are the exact weights, by hand.

def relu(z): return np.maximum(0, z)

W1 = np.array([[1.0, 1.0],      # h0 = x0 + x1        "how many inputs are on?"
               [1.0, 1.0]])
b1 = np.array([0.0, -1.0])      # h1 = x0 + x1 - 1    "how many BEYOND the first?"

W2 = np.array([[1.0, -2.0]])    # out = h0 - 2*h1     "at least one, but not both"
b2 = np.array([0.0])

print(" x0 x1 |   h0   h1 | out")
print("-" * 30)
for x0, x1 in [(0,0), (0,1), (1,0), (1,1)]:
    x = np.array([x0, x1], dtype=float)
    h = relu(W1 @ x + b1)
    out = W2 @ h + b2
    print(f"  {x0}  {x1} | {h[0]:4.1f} {h[1]:4.1f} | {out[0]:4.1f}")

# h0 counts the inputs. h1 only wakes up when BOTH are on, and the output
# subtracts it twice — cancelling exactly the case XOR needs to exclude.`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>One neuron draws one straight line. That is its hard limit, and chapter 3
    ended on the problem it causes: XOR is not separable by any straight line, so
    no single neuron can compute it.</p>

    <p>The fix takes one idea: <strong>use the outputs of some neurons as the
    inputs to others</strong>. That is a network, and it is enough to break the
    limit completely.</p>

    <h2>A layer is a matrix</h2>

    <p>Put several neurons side by side, all looking at the same inputs. Each has
    its own row of weights. Stack those rows and you have a matrix — and computing
    the whole layer becomes a single matrix multiply.</p>

    <div class="note">
      <span class="note-title">Notation: <code>@</code> just grew a second meaning</span>
      <p>In chapter 2, <code>q @ k</code> meant "multiply matching positions and
      add them up" — two lists in, one number out. Above, <code>W @ x</code> has
      a <em>matrix</em> on the left, and that is a different operation with the
      same symbol.</p>
      <p>It is the honest generalisation, though. <strong>Matrix times vector is
      just one dot product per row</strong>:</p>
      <pre class="viz-text">W @ x   is the same as   [ W[0] @ x,
                          W[1] @ x,
                          W[2] @ x ]</pre>
      <p>Each row of <code>W</code> is one neuron's weights, and each row gets
      dotted with the input separately. Chapter 2's rule still applies — it is
      applied three times instead of once.</p>
      <p>Later, in chapter 11, you will see <code>A @ B</code> with matrices on
      <em>both</em> sides. Same idea again: every row of <code>A</code> dotted
      with every column of <code>B</code>.</p>
    </div>

    <div class="note">
      <span class="note-title">Notation: <code>.T</code> means "flip it"</span>
      <p><code>K.T</code> is the <strong>transpose</strong> of <code>K</code>:
      the same numbers with rows and columns swapped, so a 5×3 grid becomes 3×5.</p>
      <pre class="viz-text">K   = [[1, 2, 3],        K.T = [[1, 4],
       [4, 5, 6]]               [2, 5],
                                [3, 6]]</pre>
      <p>It exists almost entirely to make shapes line up. <code>A @ B</code>
      requires <code>A</code>'s width to equal <code>B</code>'s height, and when
      you want to dot every row of one matrix with every row of another,
      transposing the second is how you say so. That is exactly what
      <code>Q @ K.T</code> does in chapter 11's attention formula — and now you
      can read that line.</p>
    </div>

    <p>This is why GPUs matter. Not because neural networks are conceptually hard,
    but because <em>this exact operation</em> — multiply a big matrix by a vector —
    is what graphics hardware was already built to do, thousands of times in
    parallel.</p>

    <h2>The forward pass</h2>

    <p>Chain the layers and you have the <strong>forward pass</strong>: the
    complete act of turning an input into a prediction. It is nothing but
    alternating two steps.</p>

    <div data-tex-block="h = f(W_1 x + b_1), \\qquad \\hat{y} = W_2 h + b_2"></div>

    <p>Multiply. Bend. Multiply. Bend. A hundred-billion-parameter model is this,
    with bigger matrices and more of them.</p>

    <div data-mount="cell-forward"></div>

    <h2>XOR, solved by hand</h2>

    <p>Here is the promise from chapter 3, paid off. Two hidden neurons, weights
    chosen by hand rather than learned, computing the function a single neuron
    provably cannot.</p>

    <div data-mount="cell-xor"></div>

    <p>Read the middle columns. The first hidden neuron counts how many inputs are
    on. The second only wakes up when <em>both</em> are on. Subtracting the second
    twice cancels exactly the case XOR needs to exclude. Two crude detectors,
    combined, produce something neither could express alone — and that is, in
    miniature, the entire reason depth works.</p>

    <h2>What architecture buys you</h2>

    <p>Below, the shaded background is the network's opinion about every point on
    the plane. The dots are the training data. <strong>The weights are random</strong> —
    nothing has been learned yet — so what you are looking at is the <em>family of
    shapes this architecture can express</em>.</p>

    <div data-mount="lab"></div>

    <p>The thing to do here is set hidden neurons to <strong>0</strong> and press
    randomise a few times. With no hidden layer you get a straight line, every
    time, forever. No amount of luck produces a curve, because the architecture
    cannot represent one.</p>

    <p>Now raise it to 2, then 8. The boundary gains corners — one per hidden ReLU
    unit, each contributing a fold in the plane. At 8 units on the rings dataset,
    a lucky seed will occasionally wrap the inner ring almost perfectly.</p>

    <div class="note warn">
      <span class="note-title">Almost every one of these is bad</span>
      <p>Press randomise twenty times and count how many look right. That ratio is
      the actual problem in machine learning. The space of shapes is enormous;
      finding a <em>good</em> one by chance is hopeless.</p>
      <p>The next two chapters are about not using chance.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-layer', codeCell({ code: CELL_LAYER, title: 'one layer = one matrix multiply' }).node);
  mount(article, 'cell-forward', codeCell({ code: CELL_FORWARD, title: 'the forward pass' }).node);
  mount(article, 'cell-xor', codeCell({ code: CELL_XOR, title: 'XOR, with hand-picked weights' }).node);

  /* --- architecture playground --------------------------------------------- */

  const labFig = figure({
    title: 'What can this shape of network express?',
    hint: 'random weights — nothing is trained yet',
    caption:
      'Shading is the model\'s prediction across the whole plane; the line is where it is ' +
      'exactly undecided. With <strong>0 hidden neurons</strong> that line is always straight. ' +
      'Each hidden ReLU unit adds one fold, so more units means a boundary that can bend more.',
    alt:
      'A square plot of a two-dimensional dataset, with points coloured by class and the ' +
      'background shaded by which class the network predicts there. Controls select the ' +
      'dataset, the number of hidden neurons, and a random seed. With zero hidden neurons ' +
      'the boundary between shaded regions is always a straight line; with more, it becomes ' +
      'a many-sided piecewise-linear shape. A readout gives the parameter count and the ' +
      'percentage of training points currently classified correctly.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');
  const plotHost = el('div', { style: 'display:flex;justify-content:center' });
  body.append(plotHost);

  const state = { dataset: 'xor', hidden: 4, seed: 7 };
  let data = DATASETS[state.dataset].make();
  let mlp = new MLP([2, state.hidden, 1], state.seed);
  let plot = boundaryPlot(plotHost, { mlp, data });

  function rebuild() {
    data = DATASETS[state.dataset].make();
    mlp = state.hidden === 0
      ? new MLP([2, 1], state.seed)
      : new MLP([2, state.hidden, 1], state.seed);
    plot = boundaryPlot(plotHost, { mlp, data });
    noteEl.textContent = DATASETS[state.dataset].note;
  }

  const dataPicker = segmented({
    label: 'dataset',
    value: 'xor',
    options: Object.entries(DATASETS).map(([value, d]) => ({ value, label: d.label })),
    onChange: (v) => { state.dataset = v; rebuild(); },
  });

  const hiddenSlider = slider({
    label: 'hidden neurons',
    min: 0, max: 12, step: 1, value: 4,
    format: (v) => (v === 0 ? 'none' : String(v)),
    onInput: (v) => { state.hidden = v; rebuild(); },
  });

  const randomise = actionButton('Randomise weights', () => {
    state.seed = Math.floor(Math.random() * 100000);
    rebuild();
  }, { primary: true });

  const noteEl = el('span', { class: 'fig-hint' }, DATASETS.xor.note);

  body.append(
    el('div', { class: 'control-row' }, dataPicker.node, hiddenSlider.node),
    el('div', { class: 'control-row' }, randomise, noteEl),
  );

  /* --- under the hood -------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: why depth beats width', `
    <p><strong>Counting the folds.</strong> A ReLU network is a piecewise-linear
    function. Each hidden unit contributes a hyperplane where it switches on, and
    those hyperplanes carve the input space into regions on which the network is
    exactly linear. For a single hidden layer of <span data-tex="n"></span> units
    on <span data-tex="d"></span> inputs, the number of regions is bounded by
    <span data-tex="\\sum_{i=0}^{d}\\binom{n}{i}"></span> — polynomial in
    <span data-tex="n"></span>.</p>

    <p><strong>Depth changes the exponent, not the constant.</strong> Stack
    <span data-tex="L"></span> layers of <span data-tex="n"></span> units and the
    regions <em>compose</em>: each layer folds the space that the previous layer
    already folded. The count grows roughly like
    <span data-tex="n^{d(L-1)}"></span> — exponential in depth, polynomial in
    width (Montúfar et al., 2014). To match a deep network's expressiveness with a
    single hidden layer you may need exponentially many units.</p>

    <p>This is the honest version of "depth is powerful". It is not that shallow
    networks <em>can't</em> represent these functions — the universal approximation
    theorem says they can. It is that they need absurdly many units to do it,
    while depth gets there with a manageable count.</p>

    <p><strong>Why no activation on the last layer.</strong> The output layer's job
    is to produce a number in whatever range the task needs — an unbounded score
    for regression, a set of logits for classification. Squashing it would throw
    away range for nothing. The final non-linearity, when there is one, belongs to
    the <em>loss function</em> instead: softmax and sigmoid are applied as part of
    computing the loss, which — as chapter 6 shows — makes the gradient dramatically
    simpler and numerically better behaved.</p>

    <p><strong>Initialisation is not an afterthought.</strong> The randomise button
    uses He initialisation: weights drawn with variance
    <span data-tex="2/n_{\\text{in}}"></span>. The 2 is there because ReLU zeroes
    half its inputs, halving the variance passing through; without the correction,
    activations shrink geometrically with depth and a deep network outputs
    essentially nothing. Set all weights to zero instead and every neuron in a
    layer computes the same thing and receives the same gradient forever — they can
    never differentiate. Randomness is what breaks that symmetry.</p>
  `));

  /* --- exercises -------------------------------------------------------------- */

  mount(article, 'papers', papers([
    {
      year: 2010,
      title: 'Understanding the difficulty of training deep feedforward neural networks',
      authors: 'Xavier Glorot & Yoshua Bengio — why initialisation scale matters at all',
      url: 'https://proceedings.mlr.press/v9/glorot10a.html',
    },
    {
      year: 2014,
      title: 'On the Number of Linear Regions of Deep Neural Networks',
      authors: 'Montúfar, Pascanu, Cho & Bengio — depth buys regions exponentially',
      url: 'https://arxiv.org/abs/1402.1869',
    },
    {
      year: 2015,
      title: 'Delving Deep into Rectifiers',
      authors: 'He, Zhang, Ren & Sun — the He initialisation this chapter uses',
      url: 'https://arxiv.org/abs/1502.01852',
    },
  ]));

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'no-hidden',
      type: 'choice',
      prompt:
        '<p>With the hidden-neuron slider at <strong>0</strong>, you can press randomise ' +
        'forever and never get a curved boundary. Why?</p>',
      choices: [
        { text: 'The random seed isn\'t varied enough.',
          why: 'The seed changes every press — you\'re seeing genuinely different weights each time. The limit is structural, not statistical.' },
        { text: 'With no hidden layer the network computes W·x + b and then squashes it, which can only ever be a straight boundary.',
          correct: true,
          why: 'Right. The output is a monotonic function of a single weighted sum, so the set of points where it equals 0.5 is exactly the set where the weighted sum equals a constant — the definition of a straight line. No weights can bend it.' },
        { text: 'ReLU can only produce straight lines.',
          why: 'ReLU is what produces the bends, when there is a hidden layer for it to act on. With no hidden layer there is no ReLU in the path at all.' },
        { text: 'The dataset isn\'t separable.',
          why: 'True for XOR, but try the "Two blobs" dataset, which is perfectly separable — the boundary is still always straight.' },
      ],
    },
    {
      id: 'predict-shape',
      type: 'predict',
      prompt:
        '<p>A layer has weight matrix <code>W</code> of shape <code>(6, 3)</code> and is ' +
        'given an input vector of length 3. How long is the output vector?</p>',
      answer: '6',
      why:
        '<p><strong>6</strong> — one output per row of <code>W</code>, and each row is one ' +
        'neuron. A matrix of shape <code>(out, in)</code> maps a length-<code>in</code> ' +
        'vector to a length-<code>out</code> one. Getting these shapes straight in your head ' +
        'now will save you real pain in chapter 10.</p>',
      placeholder: 'a number',
    },
    {
      id: 'code-forward',
      type: 'code',
      prompt:
        '<p>Write <code>forward(x, layers)</code> for a network of <em>any</em> depth. ' +
        '<code>layers</code> is a list of <code>(W, b)</code> pairs. Apply ReLU after every ' +
        'layer <strong>except the last one</strong>.</p>',
      starterSetup: `import numpy as np
layers = [
    (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([0.0, -1.0])),
    (np.array([[1.0, -2.0]]),            np.array([0.0])),
]
`,
      starter: `def forward(x, layers):
    # Multiply, bend, multiply, bend... but no bend on the final layer.
    pass
`,
      solution: `def forward(x, layers):
    a = x
    for i, (W, b) in enumerate(layers):
        a = W @ a + b
        if i < len(layers) - 1:        # every layer but the last
            a = np.maximum(0, a)
    return a
`,
      check: `
import numpy as np

def out_of(x, ls):
    return np.atleast_1d(np.asarray(forward(np.array(x, dtype=float), ls), dtype=float))

r = forward(np.array([1.0, 1.0]), layers)
assert r is not None, "forward returned None — did you forget to return the result?"
for x, want in [((1.,1.), 0.0), ((0.,1.), 1.0), ((1.,0.), 1.0), ((0.,0.), 0.0)]:
    got = out_of(x, layers)[0]
    assert abs(got - want) < 1e-9, f"XOR{tuple(int(v) for v in x)} should be {want}, you gave {got}"

# It must really loop over layers, not hardcode two of them. Inserting an
# identity layer must not change the answer — and must still return ONE number.
deep = layers[:1] + [(np.eye(2), np.zeros(2))] + layers[1:]
d = out_of((1., 1.), deep)
assert d.shape == (1,), (
    f"with an extra layer inserted the output should still be a single number, got shape "
    f"{d.shape} — are you indexing layers[0] and layers[1] directly instead of looping?"
)
assert abs(d[0] - 0.0) < 1e-9, "the inserted identity layer should not change the result"

# ReLU must NOT be applied to the last layer. Every XOR output is >= 0, so that
# mistake is invisible here — this network has a negative correct answer.
neg = [(np.eye(2), np.zeros(2)), (np.array([[-1.0, -1.0]]), np.array([0.0]))]
g = out_of((1., 1.), neg)[0]
assert abs(g - (-2.0)) < 1e-9, (
    f"expected -2.0 but got {g} — if you got 0.0 you are applying ReLU to the final "
    "layer too. The output layer must be left unsquashed."
)
`,
      // Mistakes the grader must reject. Both of these passed an earlier version
      // of the check, which is why they are pinned here.
      wrong: [
        {
          label: 'hardcodes two layers instead of looping',
          code: `def forward(x, layers):
    W1, b1 = layers[0]
    W2, b2 = layers[1]
    return W2 @ np.maximum(0, W1 @ x + b1) + b2
`,
        },
        {
          label: 'applies ReLU to the final layer too',
          code: `def forward(x, layers):
    a = x
    for W, b in layers:
        a = np.maximum(0, W @ a + b)
    return a
`,
        },
      ],
      why:
        '<p>That is a complete feed-forward network, at any depth. The transformer you ' +
        'build in chapter 15 is this loop with a more interesting thing happening between ' +
        'the multiplies.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article, [() => plot && null]);
}
