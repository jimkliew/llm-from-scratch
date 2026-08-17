/* Chapter 6 — Backpropagation.

   The chapter that makes everything else affordable. The chain rule, applied
   to a graph, computed once backwards instead of a billion times forwards. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { computationGraph, makeExampleGraph } from '../viz/compgraph.js';
import { slider, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'backprop';

const CELL_NUMERIC = `import numpy as np, time

# The obvious way to get a gradient: nudge each weight and see what happens.
def loss(w):
    return np.sum((w - 3.0) ** 2)

def numerical_gradient(f, w, h=1e-5):
    g = np.zeros_like(w)
    for i in range(len(w)):            # <-- TWO full forward passes PER WEIGHT
        up, down = w.copy(), w.copy()
        up[i]   += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2 * h)
    return g

rng = np.random.default_rng(0)
for n in [250, 500, 1000, 2000]:
    w = rng.normal(0, 1, n)
    t = time.time()
    numerical_gradient(loss, w)
    print(f"  {n:5} weights -> {(time.time()-t)*1000:7.1f} ms")

print()
print("Notice the cost grows faster than the weight count: each of the n passes")
print("re-evaluates the whole model, which itself costs O(n). So the total is")
print("O(n^2). But forget the asymptotics — the structural fact is enough:")
print()

# Don't extrapolate a toy benchmark to a real model; just count the passes.
n = 1_000_000_000                 # a small model by 2026 standards
per_pass = 0.010                  # 10 ms for one forward pass: generous
seconds = 2 * n * per_pass
print(f"  {n:,} parameters")
print(f"  -> {2*n:,} forward passes for ONE gradient")
print(f"  -> at {per_pass*1000:.0f} ms each: {seconds/60/60/24/365:.2f} years")
print()
print("More than seven months of compute for a SINGLE step of training.")
print("Training needs hundreds of thousands of steps. This is not slow.")
print("It is impossible, and it was impossible for thirty years.")`;

const CELL_CHAIN = `# The chain rule, with no calculus notation.
#
# Suppose:  a nudge in x moves y by 3x as much   (dy/dx = 3)
#           a nudge in y moves L by 2x as much   (dL/dy = 2)
# Then a nudge in x moves L by 6x as much:  3 * 2 = 6.
#
# Effects along a path MULTIPLY. That is the entire idea.

dy_dx = 3.0
dL_dy = 2.0
dL_dx = dL_dy * dy_dx
print("dL/dx =", dL_dx)

# Now check it numerically, so it isn't just a claim:
def y_of(x): return 3 * x + 1
def L_of(y): return 2 * y - 5

h = 1e-6
x = 4.0
measured = (L_of(y_of(x + h)) - L_of(y_of(x - h))) / (2 * h)
print("measured :", round(measured, 6))`;

const CELL_MANUAL = `# The graph above, by hand. One data point, one weight.
x, w, b, y = 2.0, -1.0, 1.0, 3.0

# ---- forward: compute, remembering each intermediate value ----
z    = x * w        # -2.0
pred = z + b        # -1.0
e    = pred - y     # -4.0
L    = e ** 2       # 16.0
print(f"forward:  z={z}  pred={pred}  e={e}  L={L}")

# ---- backward: start at 1 and walk back, multiplying local slopes ----
dL   = 1.0
de   = dL * (2 * e)     # d(e^2)/de = 2e
dpred= de * 1.0         # subtraction passes gradient straight through
dy   = de * -1.0        # ...but flips the sign for the thing subtracted
dz   = dpred * 1.0      # addition passes gradient straight through
db   = dpred * 1.0
dw   = dz * x           # d(x*w)/dw = x
dx   = dz * w           # d(x*w)/dx = w

print(f"backward: dL/dw={dw}  dL/db={db}  dL/dx={dx}")

# Verify dL/dw the slow way:
h = 1e-6
up   = ((x * (w + h) + b) - y) ** 2
down = ((x * (w - h) + b) - y) ** 2
print("checked  : dL/dw =", round((up - down) / (2 * h), 6))`;

const CELL_AUTODIFF = `# A complete automatic differentiation engine. Yes, this is all of it.
# Every deep learning framework is this idea, plus speed and GPU support.
#
# NEW PYTHON, three things, and then this reads normally:
#
#   class Value:      defines a new KIND of thing. Each one is a number that
#                     also remembers where it came from.
#   self              inside these functions, "self" means "this particular
#                     Value". self.data is its number; self.grad is its slope.
#   __add__           a special name. Python calls it when you write a + b.
#                     So "a + b" secretly runs a.__add__(b) -- which is how we
#                     sneak in the bookkeeping that records the addition.
#
# That is the whole trick: make ordinary arithmetic quietly build a graph as a
# side effect, so we can walk that graph backwards afterwards.

class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None     # how to push gradient to my parents
        self._parents = set(parents)
        self._op = op

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad  += out.grad        # addition: pass it straight through
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad  += other.data * out.grad   # d(ab)/da = b
            other.grad += self.data  * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")
        def _backward():
            self.grad += (out.data > 0) * out.grad   # closed gate, no gradient
        out._backward = _backward
        return out

    def backward(self):
        # Visit nodes so that every node comes after everything feeding into it,
        # then walk that order in reverse.
        order, seen = [], set()
        def build(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents:
                    build(p)
                order.append(v)
        build(self)

        self.grad = 1.0
        for v in reversed(order):
            v._backward()

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


# Use it on the same example:
x, w, b, y = Value(2.0), Value(-1.0), Value(1.0), Value(3.0)
e = x * w + b + y * Value(-1.0)
L = e * e
L.backward()

print("dL/dw =", w.grad, "  dL/db =", b.grad, "  dL/dx =", x.grad)
print(w)

# --- careful: gradients accumulate ACROSS backward() calls too -------------
# .grad is only ever added to, and the INTERMEDIATE nodes keep their old values
# as well — so a second backward() does not merely double the answer, it
# compounds into something with no useful meaning at all. Real frameworks make
# you call zero_grad() between steps; forgetting it is the most common
# beginner bug in PyTorch, and this is why.
print()
print("w.grad before a second backward():", w.grad)
L.backward()
print("w.grad after  a second backward():", w.grad, " <- not 2x: garbage")

# So build FRESH values to see the ReLU gate close:
x2, w2 = Value(2.0), Value(-1.0)
h = (x2 * w2).relu()          # x2*w2 = -2, so relu outputs 0
out = h * Value(3.0)
out.backward()
print()
print("x2.grad =", x2.grad, " <- exactly 0: the ReLU gate is shut,")
print("                        so no gradient flows through it at all.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Chapter 5 needed one thing it never explained: the gradient. It assumed we
    could ask "how does the loss change if I nudge this weight?" for every weight,
    and get an answer.</p>

    <p>Doing that the obvious way is hopeless. Here is exactly how hopeless.</p>

    <div data-mount="cell-numeric"></div>

    <p>Run it. Nudging each weight separately means one full forward pass per
    weight, and models have billions. The number that prints is why neural
    networks did not work for thirty years.</p>

    <h2>The idea that fixes it</h2>

    <p>Backpropagation computes <strong>every</strong> gradient in a single backward
    pass — roughly the same cost as one forward pass, regardless of how many
    parameters there are. Not "faster". A different complexity class.</p>

    <p>It rests on one fact about chained effects, and the fact is not
    complicated:</p>

    <div data-mount="cell-chain"></div>

    <div class="note">
      <span class="note-title">The chain rule, in one sentence</span>
      <p>If <em>x</em> nudges <em>y</em> by some factor, and <em>y</em> nudges
      <em>L</em> by some other factor, then <em>x</em> nudges <em>L</em> by the two
      factors <strong>multiplied</strong>.</p>
      <div data-tex-block="\\frac{\\partial L}{\\partial x} = \\frac{\\partial L}{\\partial y} \\cdot \\frac{\\partial y}{\\partial x}"></div>
    </div>

    <p>So each node in the network only needs to know one very local thing: how
    much <em>its</em> output responds to <em>its</em> inputs. Chain those local
    answers together along the path back from the loss, and you have the gradient
    for every parameter — without any node knowing anything about the network it
    sits in.</p>

    <h2>Step through it</h2>

    <p>Below is the tiniest possible network: one input, one weight, one bias,
    squared error against a target. Step forward to fill in the values, then keep
    going and watch the gradients come back.</p>

    <div data-mount="graph"></div>

    <p>The forward pass (teal, left to right) computes and <em>remembers</em> each
    intermediate value. The backward pass (amber, right to left) starts from
    <span data-tex="\\partial L / \\partial L = 1"></span> — the loss changes
    one-for-one with itself — and multiplies by each node's local slope on the way
    back.</p>

    <p>Notice the two rules doing most of the work:</p>

    <ul>
      <li><strong>Addition</strong> passes the gradient through untouched. Both
      inputs to a <code>+</code> get exactly what arrived.</li>
      <li><strong>Multiplication</strong> swaps: each input's gradient is the
      incoming gradient times <em>the other</em> input. That is why
      <span data-tex="\\partial L/\\partial w"></span> is proportional to
      <span data-tex="x"></span> — a weight on a large input has more influence,
      so it gets a larger gradient.</li>
    </ul>

    <p>Move the sliders and watch the whole graph re-derive itself.</p>

    <h2>The same thing, in code</h2>

    <div data-mount="cell-manual"></div>

    <p>The final line checks the answer against the slow numerical method. They
    agree — which is exactly how people debug real backprop implementations, on
    tiny inputs where the slow way is still affordable.</p>

    <h2>Writing the framework</h2>

    <p>Doing that by hand for every network would be miserable. So don't: have
    each operation record how to push gradient to its own inputs, then replay
    those recordings in reverse.</p>

    <p>This is a complete automatic differentiation engine. It is about sixty
    lines, and PyTorch is this idea with fast kernels bolted on.</p>

    <div data-mount="cell-autodiff"></div>

    <div class="note warn">
      <span class="note-title">Why gradients get accumulated with <code>+=</code></span>
      <p>Look closely at <code>_backward</code>: every gradient is added, never
      assigned. If a value is used twice — which happens constantly in real
      networks, and in <em>every</em> residual connection in a transformer — its
      influence arrives along several paths, and those contributions must sum.</p>
      <p>Using <code>=</code> instead of <code>+=</code> silently keeps only the
      last path and produces wrong gradients that still look plausible. It is one
      of the classic bugs.</p>
    </div>

    <h2>What this means for depth</h2>

    <p>Gradients multiply along the path back. Multiply a hundred numbers slightly
    below 1 and you get essentially zero; multiply a hundred slightly above 1 and
    you get an overflow. This is the <strong>vanishing and exploding gradient</strong>
    problem, and it is why deep networks were considered untrainable for so long.</p>

    <p>Three fixes appear later in this course, and now you can see why each one
    works: ReLU (chapter 3) has a local slope of exactly 1 wherever it is on;
    careful initialisation (chapter 4) keeps the per-layer factors near 1; and
    residual connections (chapter 13) add a path where the local slope is
    <em>exactly</em> 1, giving gradient a route back that nothing can shrink.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-numeric', codeCell({ code: CELL_NUMERIC, title: 'the slow way — time it yourself' }).node);
  mount(article, 'cell-chain', codeCell({ code: CELL_CHAIN, title: 'effects along a path multiply' }).node);
  mount(article, 'cell-manual', codeCell({ code: CELL_MANUAL, title: 'backprop by hand, then verified' }).node);
  mount(article, 'cell-autodiff', codeCell({ code: CELL_AUTODIFF, title: 'a working autodiff engine in ~60 lines' }).node);

  /* --- the graph walker ------------------------------------------------------ */

  const graphFig = figure({
    title: 'Forward, then backward',
    hint: 'step through both passes',
    caption:
      'Teal arrows and numbers are the <strong>forward pass</strong>: values flowing left to ' +
      'right. Amber boxes are the <strong>backward pass</strong>: each node\'s ' +
      '<span data-tex="\\partial L/\\partial(\\text{node})"></span>, filled in right to left. The ' +
      'small amber label on each backward arrow is the multiplication being performed — ' +
      'gradient arriving, times this node\'s local slope.',
    alt:
      'A computation graph with eight nodes: inputs x, w, b and y; a multiply node z; an ' +
      'add node producing the prediction; a subtract node producing the error; and a square ' +
      'node producing the loss. Stepping forward fills in each node\'s computed value from ' +
      'left to right. Continuing steps backward from the loss, filling in each node\'s ' +
      'gradient from right to left, and labelling each backward arrow with the ' +
      'multiplication performed. Sliders adjust x, w, b and y, re-deriving everything.',
  });
  mount(article, 'graph', graphFig);

  const gBody = graphFig.querySelector('.fig-body');
  const gHost = el('div');
  gBody.append(gHost);

  // Declared before the graph is built: computationGraph fires onPhase during
  // its first draw, so this has to already exist.
  const phaseLabel = el('span', { class: 'fig-hint' }, '');
  function updateLabel(phase, total) {
    const inForward = phase < nodes.length;
    phaseLabel.textContent = `step ${phase + 1} of ${total} — ${inForward ? 'forward' : 'backward'}`;
  }

  const params = { x: 2, w: -1, b: 1, y: 3 };
  let nodes = makeExampleGraph(params);
  let graph = computationGraph(gHost, { nodes, onPhase: updateLabel });

  function rebuildGraph() {
    const phase = graph.phase;
    nodes = makeExampleGraph(params);
    graph = computationGraph(gHost, { nodes, onPhase: updateLabel });
    graph.setPhase(phase);
  }

  const sliders = [
    ['x', 'input x', -4, 4],
    ['w', 'weight w', -4, 4],
    ['b', 'bias b', -4, 4],
    ['y', 'target y', -4, 4],
  ].map(([key, label, min, max]) => slider({
    label, min, max, step: 0.5, value: params[key],
    format: (v) => v.toFixed(1),
    onInput: (v) => { params[key] = v; rebuildGraph(); },
  }));

  gBody.append(
    el('div', { class: 'control-row' }, ...sliders.map((s) => s.node)),
    el('div', { class: 'control-row' },
      actionButton('◀ Back', () => graph.prev()),
      actionButton('Step ▶', () => graph.next(), { primary: true }),
      actionButton('Start over', () => graph.setPhase(0)),
      actionButton('Show all', () => graph.setPhase(graph.total - 1)),
      phaseLabel),
  );
  graph.setPhase(0);

  /* --- under the hood --------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: reverse mode, and why it is the right choice', `
    <p><strong>Two directions to differentiate.</strong> For a function
    <span data-tex="f:\\mathbb{R}^n \\to \\mathbb{R}^m"></span>, automatic
    differentiation can sweep either way. <em>Forward mode</em> costs one sweep per
    <em>input</em> and yields one column of the Jacobian; <em>reverse mode</em> costs
    one sweep per <em>output</em> and yields one row.</p>

    <p>Training a neural network is the extreme case:
    <span data-tex="n"></span> is billions of parameters and
    <span data-tex="m = 1"></span>, because the loss is a single scalar. Forward
    mode would need billions of sweeps; reverse mode needs exactly one. Backprop is
    simply reverse-mode AD applied to that shape of problem — and if you ever needed
    the derivative of many outputs with respect to one input, forward mode would be
    the better choice.</p>

    <p><strong>The memory cost.</strong> Reverse mode has to keep every intermediate
    activation from the forward pass, because the local slopes depend on them
    (<span data-tex="\\partial(ab)/\\partial a = b"></span> needs
    <span data-tex="b"></span>). Activation memory, not parameter memory, is
    usually what makes a large model refuse to fit on a GPU. <em>Gradient
    checkpointing</em> trades this back: store only some activations and recompute
    the rest during the backward pass, typically cutting memory by roughly
    <span data-tex="\\sqrt{L}"></span> for about a 30% time penalty.</p>

    <p><strong>Where softmax and cross-entropy meet.</strong> Both are individually
    awkward to differentiate — softmax has a full Jacobian, cross-entropy has a
    logarithm. Composed, almost everything cancels and the gradient of the loss with
    respect to the logits collapses to:</p>
    <div data-tex-block="\\frac{\\partial L}{\\partial z_i} = p_i - y_i"></div>
    <p>Predicted probability minus the true label. That is why frameworks fuse them
    into one operation: it is both faster and far more numerically stable than
    computing them separately. You will meet this exact expression again in
    chapter 14.</p>

    <p><strong>A history worth knowing.</strong> Reverse-mode AD was published by
    Seppo Linnainmaa in 1970, as a master's thesis about rounding error — with no
    connection to neural networks at all. Paul Werbos applied it to multilayer networks in his
    1974 Harvard PhD thesis, and Parker and LeCun both rediscovered it
    independently around 1985 — but it was Rumelhart, Hinton and Williams in 1986
    who made the field pay attention. So the usual story of a single seventeen-year
    gap is too tidy: the idea was found, applied, and lost again several times
    before it stuck.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 1970,
      title: 'The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors',
      authors: 'Seppo Linnainmaa — reverse-mode AD, years before anyone applied it to networks',
      url: 'https://people.idsia.ch/~juergen/linnainmaa1970thesis.pdf',
    },
    {
      year: 1986,
      title: 'Learning representations by back-propagating errors',
      authors: 'David Rumelhart, Geoffrey Hinton & Ronald Williams',
      url: 'https://www.nature.com/articles/323533a0',
    },
    {
      year: 2015,
      title: 'Automatic differentiation in machine learning: a survey',
      authors: 'Atılım Güneş Baydin et al. — the clearest treatment of forward vs reverse mode',
      url: 'https://arxiv.org/abs/1502.05767',
    },
  ]));

  /* --- exercises --------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-fast',
      type: 'choice',
      prompt:
        '<p>Backprop gets the gradient for a billion parameters in roughly the cost of one ' +
        'forward pass. What makes that possible?</p>',
      choices: [
        { text: 'It approximates the gradient instead of computing it exactly.',
          why: 'The opposite — backprop is exact to floating-point precision. It is the *numerical* method that approximates.' },
        { text: 'Intermediate results are shared: the gradient arriving at a node is computed once and reused for every parameter feeding into it.',
          correct: true,
          why: 'Right. The numerical method redoes the entire forward computation per parameter, throwing away everything shared. Backprop computes each ∂L/∂node exactly once and reuses it — the same trick as dynamic programming.' },
        { text: 'It runs on the GPU.',
          why: 'It does, but so does the numerical method. The speedup here is algorithmic — it holds on any hardware.' },
        { text: 'It only computes gradients for the most important parameters.',
          why: 'It computes every one of them, exactly. No parameter is skipped.' },
      ],
    },
    {
      id: 'plus-equals',
      type: 'choice',
      prompt:
        '<p>In the autodiff engine, every <code>_backward</code> uses <code>+=</code> rather ' +
        'than <code>=</code>. When does that difference actually change the answer?</p>',
      choices: [
        { text: 'Never — it is defensive style.',
          why: 'It changes the answer whenever a value feeds more than one downstream operation, which in a real network is constantly.' },
        { text: 'When a value is used by more than one downstream operation, so its influence arrives back along several paths.',
          correct: true,
          why: 'Exactly. Multivariable chain rule: contributions along distinct paths sum. Every residual connection in a transformer creates exactly this situation, which is why the bug is so easy to hit and so hard to spot — the gradients are wrong but plausible.' },
        { text: 'Only when the network has more than one output.',
          why: 'Multiple outputs is one way to get multiple paths, but a single-output network with any reuse of a value has the same issue.' },
        { text: 'Only with ReLU.',
          why: 'The activation is irrelevant. It is about the graph\'s shape — whether a node has more than one consumer.' },
      ],
    },
    {
      id: 'predict-grad',
      type: 'predict',
      prompt:
        '<p>For <code>z = x * w</code> with <code>x = 5</code> and <code>w = 2</code>, ' +
        'a gradient of <code>3</code> arrives at <code>z</code>. What is ' +
        '<code>dL/dw</code>?</p>',
      answer: '15',
      why:
        '<p><strong>15</strong>. The local slope of a product with respect to one input is ' +
        '<em>the other</em> input, so <code>dL/dw = 3 × x = 3 × 5 = 15</code>. Note it does ' +
        'not depend on <code>w</code> at all — and that a weight sitting on a large input ' +
        'receives a proportionally large gradient. That asymmetry is a large part of why ' +
        'input normalisation matters so much in practice.</p>',
      placeholder: 'a number',
    },
    {
      id: 'code-backward',
      type: 'code',
      prompt:
        '<p>Here is a cut-down <code>Value</code> class with <code>__mul__</code> already ' +
        'written. Add the <code>_backward</code> body for <code>__add__</code> so that ' +
        '<code>backward()</code> produces correct gradients.</p>' +
        '<p>Remember: addition passes the incoming gradient through unchanged — to ' +
        '<em>both</em> inputs — and gradients accumulate.</p>',
      starterSetup: `class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data; self.grad = 0.0
        self._backward = lambda: None
        self._parents = set(parents); self._op = op
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _b():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _b
        return out
    def backward(self):
        order, seen = [], set()
        def build(v):
            if v not in seen:
                seen.add(v)
                for p in v._parents: build(p)
                order.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(order): v._backward()
`,
      starter: `def _add(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), "+")

    def _b():
        pass          # <-- write this

    out._backward = _b
    return out

Value.__add__ = _add
`,
      solution: `def _add(self, other):
    other = other if isinstance(other, Value) else Value(other)
    out = Value(self.data + other.data, (self, other), "+")

    def _b():
        self.grad += out.grad      # addition passes gradient straight through...
        other.grad += out.grad     # ...to both inputs, and gradients accumulate

    out._backward = _b
    return out

Value.__add__ = _add
`,
      check: `
a = Value(3.0); b = Value(4.0)
c = a + b
c.backward()
assert abs(a.grad - 1.0) < 1e-9, f"d(a+b)/da should be 1.0, got {a.grad}"
assert abs(b.grad - 1.0) < 1e-9, f"d(a+b)/db should be 1.0, got {b.grad}"

# The real test: a value used twice, where gradients must accumulate.
x = Value(2.0)
y = x + x
y.backward()
assert abs(x.grad - 2.0) < 1e-9, (
    f"for y = x + x, dy/dx should be 2.0 (the gradient arrives twice and must add up), got {x.grad}"
)

# And combined with multiplication.
p = Value(5.0); q = Value(2.0)
r = (p * q) + p
r.backward()
assert abs(p.grad - 3.0) < 1e-9, f"d((p*q)+p)/dp should be q+1 = 3.0, got {p.grad}"
`,
      why:
        '<p>Correct — and the <code>x + x</code> case is the one that matters. If you had ' +
        'written <code>=</code> instead of <code>+=</code> the first two assertions would ' +
        'still have passed, and only that third one would have caught it. Real frameworks ' +
        'test exactly this.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
