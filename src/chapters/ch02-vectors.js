/* Chapter 2 — Numbers, vectors, and similarity.

   The dot product is the single most reused operation in the whole course, so
   it gets built by hand here: first as a picture you can drag, then as three
   lines of Python, then as the similarity matrix that attention will turn out
   to be. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { vectorPlane } from '../viz/vectors2d.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'vectors';

const CELL_DOT = `import numpy as np

# A vector is just a list of numbers. Nothing more.
q = np.array([3.0, 1.0])
k = np.array([1.0, 2.5])

# The dot product: multiply matching positions, then add it all up.
dot = 0.0
for i in range(len(q)):
    dot += q[i] * k[i]

print("by hand :", dot)
print("numpy   :", q @ k)      # the @ operator does exactly the loop above

# Try changing k to [-1.0, 3.0] and run again. Watch the sign flip.`;

const CELL_COS = `import numpy as np

# Five made-up "meaning vectors". Real ones have thousands of dimensions and are
# learned from data — these are hand-written so you can see what's going on.
#                furry  pet-ish  vehicle
words = ["cat", "kitten", "dog", "car", "truck"]
vecs = np.array([
    [ 0.90,  0.80,  0.10],   # cat
    [ 0.88,  0.82,  0.10],   # kitten : points almost exactly where cat does
    [ 0.80,  0.50,  0.10],   # dog    : furry, but less of a lap animal
    [ 0.00,  0.10,  0.90],   # car
    [ 0.10,  0.00,  0.95],   # truck
])

def cosine(a, b):
    """How aligned are two vectors, ignoring how long they are? -1 to +1."""
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Compare every word with every other word.
#
# NEW PYTHON: [f(x) for x in things] is a "list comprehension". It builds a new
# list by running f on every item. You'll see this shape constantly from here on.
#   [x*2 for x in [1,2,3]]  ->  [2, 4, 6]
# Two of them nested makes a grid: for each vector a, compare it with every b.
sim = np.array([[cosine(a, b) for b in vecs] for a in vecs])

import viz
viz.heatmap(sim, rows=words, cols=words, title="cosine similarity")

# Add a word of your own to both lists and run it again.`;

const CELL_LEN = `import numpy as np

v = np.array([3.0, 4.0])

# Length is Pythagoras, extended to any number of dimensions.
by_hand = (v[0]**2 + v[1]**2) ** 0.5
print("length      :", by_hand, "==", np.linalg.norm(v))

# Normalising divides by the length, giving a vector of length 1:
# same direction, no magnitude. This is what cosine similarity does internally.
unit = v / np.linalg.norm(v)
print("unit vector :", unit)
print("its length  :", np.linalg.norm(unit))`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Computers cannot multiply the word <em>cat</em>. So the very first thing
    any language model does is replace words with lists of numbers — and from
    that point on, everything is arithmetic.</p>

    <p>A list of numbers like <code>[3, 1]</code> is called a <strong>vector</strong>.
    That is the whole definition. The interesting part is what you can do with two
    of them.</p>

    <h2>Two arrows, one number</h2>

    <p>Draw a vector as an arrow from the origin. Now take two arrows and ask:
    <em>how much do these two agree?</em> There is one operation that answers
    this, and it is the operation the entire course runs on.</p>

    <div data-mount="plane"></div>

    <p>Drag the two heads around and watch the number labelled
    <code>q·k</code>. Three things are worth noticing, and they are worth
    noticing by <em>doing</em>, not by being told:</p>

    <ul>
      <li>Point the arrows the <strong>same way</strong> → the number is large and
      positive.</li>
      <li>Point them at <strong>right angles</strong> → the number is exactly zero,
      no matter how long they are.</li>
      <li>Point them in <strong>opposite</strong> directions → the number goes
      negative.</li>
    </ul>

    <p>So this single number measures agreement. That is why it is everywhere:
    when a model asks "which earlier word is relevant to this one?", it is
    computing this number, millions of times a second.</p>

    <div class="note">
      <span class="note-title">The name</span>
      <p>This operation is the <strong>dot product</strong>, written
      <span data-tex="q \\cdot k"></span> or <code>q @ k</code> in Python.
      Formally it is just:</p>
      <div data-tex-block="q \\cdot k = \\sum_{i} q_i k_i"></div>
      <p>Multiply each pair of matching numbers; add up the results. The picture
      above is the same thing, drawn.</p>
    </div>

    <h2>Now in code</h2>

    <p>Here it is written out as a loop, next to the one-character version. They
    compute the same thing — the second is just what everybody actually writes.</p>

    <div data-mount="cell-dot"></div>

    <h2>Length, and why we usually divide it away</h2>

    <p>There is a wrinkle. A long arrow gives a big dot product even if it is
    pointing somewhere only vaguely similar. Doubling a vector doubles its dot
    product with everything, without making it any more <em>relevant</em>.</p>

    <div data-mount="cell-len"></div>

    <p>So when we care about <em>direction only</em> — which is usually what
    "similar meaning" means — we divide the dot product by both lengths. That
    gives <strong>cosine similarity</strong>, which is pinned between −1 and +1:</p>

    <div data-tex-block="\\cos\\theta = \\frac{q \\cdot k}{\\lVert q \\rVert \\, \\lVert k \\rVert}"></div>

    <p>Its value is exactly the cosine of the angle between the two arrows — the
    angle shown in the readout above. Perfectly aligned is 1, perpendicular is 0,
    opposite is −1.</p>

    <h2>The grid you will see again and again</h2>

    <p>Compare <em>every</em> vector with <em>every</em> other vector and you get a
    grid of similarities. Run this — it is the first real figure the course draws
    from your own numbers.</p>

    <div data-mount="cell-cos"></div>

    <p>Look at the block structure: the three animals form a bright square, the
    two vehicles form another, and the two blocks barely acknowledge each other.
    Nobody programmed that. It fell out of the numbers.</p>

    <div class="note">
      <span class="note-title">Where this is going</span>
      <p>In chapter 10 you will meet this line:</p>
      <p><code>scores = Q @ K.T / np.sqrt(d_k)</code></p>
      <p>That is this exact grid — every token's query vector dotted with every
      token's key vector — with one scaling factor bolted on. You have already
      done the hard part.</p>
    </div>

    <div data-mount="hood"></div>

    <h2>Go deeper</h2>
    <p>If you want the geometry properly: 3Blue1Brown's
    <a href="https://www.3blue1brown.com/topics/linear-algebra" target="_blank" rel="noopener noreferrer">Essence
    of Linear Algebra</a> is the best visual treatment of vectors and dot products
    that exists, and it is free.</p>

    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- the draggable plane ---------------------------------------------- */

  const planeFig = figure({
    title: 'Drag either arrow',
    hint: 'or Tab to one and use the arrow keys',
    caption:
      'The thick amber segment is the <strong>projection</strong> of <code>k</code> onto ' +
      '<code>q</code> — how far <code>k</code> reaches along <code>q</code>\'s direction. ' +
      'The dot product is that length multiplied by the length of <code>q</code>. ' +
      'When the arrows are perpendicular the projection has nowhere to go, which is ' +
      'why the answer is exactly zero.',
    alt:
      'A grid with two arrows drawn from the centre: q in teal and k in violet. Dragging ' +
      'either arrowhead updates a readout showing each vector\'s coordinates, their dot ' +
      'product computed term by term, the angle between them in degrees, and the cosine ' +
      'of that angle. A dashed line drops from the tip of k perpendicularly onto the line ' +
      'through q, marking the projection.',
  });
  mount(article, 'plane', planeFig);
  vectorPlane(planeFig.querySelector('.fig-body'), {
    a: { x: 3, y: 1 },
    b: { x: 1, y: 2.5 },
    labels: ['q', 'k'],
  });

  /* --- code cells --------------------------------------------------------- */

  mount(article, 'cell-dot', codeCell({
    code: CELL_DOT,
    title: 'the dot product, twice',
  }).node);

  mount(article, 'cell-len', codeCell({
    code: CELL_LEN,
    title: 'length and normalising',
  }).node);

  mount(article, 'cell-cos', codeCell({
    code: CELL_COS,
    title: 'every word against every other word',
  }).node);

  /* --- under the hood ----------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: why the dot product measures angle', `
    <p>There are two definitions of the dot product, and they agree. The one you
    computed above is algebraic:</p>
    <div data-tex-block="q \\cdot k = \\sum_i q_i k_i"></div>
    <p>The geometric one is:</p>
    <div data-tex-block="q \\cdot k = \\lVert q \\rVert \\, \\lVert k \\rVert \\cos\\theta"></div>
    <p>The bridge between them is the law of cosines applied to the triangle formed
    by <span data-tex="q"></span>, <span data-tex="k"></span> and
    <span data-tex="q-k"></span>. Expanding
    <span data-tex="\\lVert q-k \\rVert^2"></span> algebraically gives
    <span data-tex="\\lVert q \\rVert^2 + \\lVert k \\rVert^2 - 2\\sum_i q_i k_i"></span>,
    while the law of cosines gives
    <span data-tex="\\lVert q \\rVert^2 + \\lVert k \\rVert^2 - 2\\lVert q \\rVert \\lVert k \\rVert\\cos\\theta"></span>.
    Setting them equal and cancelling leaves
    <span data-tex="\\sum_i q_i k_i = \\lVert q \\rVert \\lVert k \\rVert \\cos\\theta"></span>.</p>

    <p><strong>Why this matters later.</strong> The geometric form explains the
    scaling factor in attention. If <span data-tex="q"></span> and
    <span data-tex="k"></span> each have <span data-tex="d"></span> components drawn
    independently with variance 1, then <span data-tex="q \\cdot k"></span> is a sum
    of <span data-tex="d"></span> independent products, so its variance is
    <span data-tex="d"></span> and its typical magnitude grows like
    <span data-tex="\\sqrt{d}"></span>. Feed numbers that large into a softmax and it
    saturates — one entry gets essentially all the weight and the gradients vanish.
    Dividing by <span data-tex="\\sqrt{d_k}"></span> puts the variance back to 1.
    That is the entire justification for the <span data-tex="\\sqrt{d_k}"></span> in
    chapter 10, and it is the kind of detail that looks arbitrary until you know
    where it came from.</p>

    <p><strong>Cosine vs raw dot product.</strong> Cosine similarity throws away
    magnitude. That is usually right for comparing meanings but not always right
    inside a model: attention deliberately uses the <em>unnormalised</em> dot
    product, because magnitude carries useful signal about how strongly a token
    wants to be attended to.</p>
  `));

  /* --- exercises ---------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'perp',
      type: 'choice',
      prompt: '<p>Two vectors have a dot product of exactly <code>0</code>. What do you know about them?</p>',
      choices: [
        { text: 'At least one of them is the zero vector.',
          why: 'That would do it, but it isn\'t the only way. Two non-zero arrows at right angles also give zero.' },
        { text: 'They point at right angles to each other (or one is zero).',
          correct: true,
          why: 'Right. Since q·k = ‖q‖‖k‖cos θ, a zero result means either a length is zero or cos θ = 0 — that is, θ = 90°. In a model, a score of zero means "this token is irrelevant to that one".' },
        { text: 'They are the same vector.',
          why: 'The opposite: identical vectors give the largest possible dot product, not zero.' },
        { text: 'They have the same length.',
          why: 'Length has nothing to do with it. Two arrows of very different lengths are still perpendicular if the angle between them is 90°.' },
      ],
    },
    {
      id: 'predict-dot',
      type: 'predict',
      prompt: '<p>Without running it: what does <code>np.array([2, 0, -1]) @ np.array([3, 5, 4])</code> print?</p>',
      answer: '2',
      why: '<p>2×3 + 0×5 + (−1)×4 = 6 + 0 − 4 = <strong>2</strong>. Notice the middle term contributes nothing — a zero in either vector silently deletes that dimension from the comparison.</p>',
      placeholder: 'a single number',
    },
    {
      id: 'code-cosine',
      type: 'code',
      prompt:
        '<p>Write a function <code>most_similar(target, vecs, words)</code> that returns the ' +
        '<em>word</em> whose vector has the highest cosine similarity to <code>target</code> — ' +
        'excluding <code>target</code> itself if it appears in the list.</p>' +
        '<p>The vectors and words are already defined for you.</p>' +
        '<div class="note"><span class="note-title">If you have never written Python</span>' +
        '<p>This is the first exercise that asks you to write a function, so here is the ' +
        'whole of the syntax you need:</p>' +
        '<pre class="viz-text">def name(a, b):        # define a function taking two inputs\n' +
        '    answer = a + b     # indented body — the indentation IS the block\n' +
        '    return answer      # hand the result back</pre>' +
        '<p>You will also want a loop and a comparison. There is a worked solution one ' +
        'button away, and reading it then retyping it is a completely legitimate way to ' +
        'learn this.</p></div>',
      starterSetup: `import numpy as np
words = ["cat", "kitten", "dog", "car", "truck"]
vecs = np.array([[0.90,0.80,0.10],[0.88,0.82,0.10],[0.80,0.50,0.10],[0.00,0.10,0.90],[0.10,0.00,0.95]])
def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
`,
      starter: `def most_similar(target, vecs, words):
    # Return the word whose vector is most similar to target.
    # Skip any vector that is identical to target.
    pass
`,
      solution: `def most_similar(target, vecs, words):
    best_word = None
    best_score = -2.0
    for vec, word in zip(vecs, words):
        if np.allclose(vec, target):
            continue                      # that's the target itself
        score = cosine(target, vec)
        if score > best_score:
            best_score = score
            best_word = word
    return best_word
`,
      check: `
result = most_similar(vecs[0], vecs, words)
assert result is not None, "most_similar returned None — did you forget to return anything?"
assert result == "kitten", f"the closest word to 'cat' should be 'kitten', but you returned {result!r}"
assert most_similar(vecs[3], vecs, words) == "truck", "the closest word to 'car' should be 'truck'"

# THE NORMALISATION MUST ACTUALLY HAPPEN. A raw dot product passes both checks
# above, so add a decoy: a vector pointing somewhere else entirely, but long.
# Cosine ignores length and rejects it; an unnormalised dot product picks it.
words2 = words + ["loud"]
vecs2 = np.vstack([vecs, np.array([[3.0, 3.0, 3.0]])])
picked = most_similar(vecs2[0], vecs2, words2)
assert picked != "loud", (
    "you returned 'loud', whose vector is long but points in a different direction. "
    "That is what a raw dot product does. Cosine similarity must divide by BOTH "
    "vectors' norms so only direction matters."
)
assert picked == "kitten", f"the closest word to 'cat' by cosine is still 'kitten', got {picked!r}"
`,
      wrong: [
        {
          label: 'raw dot product, never normalised',
          code: `def most_similar(target, vecs, words):
    best, best_w = None, None
    for v, w in zip(vecs, words):
        if np.allclose(v, target):
            continue
        s = v @ target
        if best is None or s > best:
            best, best_w = s, w
    return best_w
`,
        },
      ],
      why: '<p>Correct. This is exactly what a retrieval system does — and, with a scaling factor and a softmax instead of a hard <code>max</code>, it is what attention does too.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
