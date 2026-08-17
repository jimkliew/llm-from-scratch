/* Chapter 8 — Embeddings.

   Where words stop being ids and become positions. Everything here is derived
   from a corpus the reader can see, so "meaning falls out of counting" is
   demonstrated rather than asserted. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { scatterChart } from '../viz/chart.js';
import { buildEmbeddings, CORPUS, nearest, analogy, cosine } from '../viz/embeddings.js';
import { series } from '../viz/palette.js';
import { actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el, fmt } from '../core/dom.js';

const SLUG = 'embeddings';

const CELL_ONEHOT = `import numpy as np

# The naive way to turn token ids into vectors: one-hot.
vocab = ["cat", "kitten", "dog", "helicopter"]

def one_hot(word):
    v = np.zeros(len(vocab))
    v[vocab.index(word)] = 1
    return v

for a, b in [("cat","kitten"), ("cat","dog"), ("cat","helicopter")]:
    print(f"{a:>10} · {b:<11} = {one_hot(a) @ one_hot(b)}")

# Every pair scores zero. One-hot vectors are all perpendicular to each other,
# so "cat" is exactly as similar to "kitten" as it is to "helicopter".
# Every relationship between words has been destroyed.`;

const CELL_COOC = `import numpy as np

corpus = ("the cat sat on the mat . the cats sat on the mats . "
          "the dog sat on the rug . the dogs sat on the rugs . "
          "a cat drinks milk . a dog drinks water .")

tokens = corpus.split()
vocab  = sorted(set(tokens) - {"the", "a", ".", "on"})
index  = {w: i for i, w in enumerate(vocab)}

# Count how often each pair of words appears within 3 positions of each other.
C = np.zeros((len(vocab), len(vocab)))
for i, w in enumerate(tokens):
    if w not in index:
        continue
    for j in range(i + 1, min(i + 4, len(tokens))):
        if tokens[j] in index:
            C[index[w], index[tokens[j]]] += 1
            C[index[tokens[j]], index[w]] += 1

import viz
viz.heatmap(C, rows=vocab, cols=vocab, title="who appears near whom")

print("cat's row  :", dict(zip(vocab, C[index['cat']].astype(int))))`;

const CELL_PPMI = `import numpy as np

# Raw counts are dominated by whichever words are simply common.
# PPMI asks a better question: do these two co-occur MORE than chance predicts?

C = np.array([[0., 8., 1.],      # made-up counts for: cat, sat, milk
              [8., 0., 1.],
              [1., 1., 0.]])

total = C.sum()
row   = C.sum(axis=1, keepdims=True)
col   = C.sum(axis=0, keepdims=True)

expected = row * col / total            # what chance alone would produce
with np.errstate(divide="ignore", invalid="ignore"):
    pmi = np.log(np.where(C > 0, C / expected, 1.0))
ppmi = np.maximum(pmi, 0)               # clip negatives: unreliable on small data

print("counts:\\n", C)
print("\\nPPMI:\\n", ppmi.round(2))
print("\\nA pair can be frequent and still score low, if both words are")
print("frequent everywhere. That's the whole point.")`;

const CELL_ANALOGY = `import numpy as np

# Hand-built vectors, purely to show the arithmetic.
#                royal  female  young
vecs = {
    "king":    np.array([1.0, 0.0, 0.0]),
    "queen":   np.array([1.0, 1.0, 0.0]),
    "man":     np.array([0.0, 0.0, 0.0]),
    "woman":   np.array([0.0, 1.0, 0.0]),
    "prince":  np.array([1.0, 0.0, 1.0]),
    "princess":np.array([1.0, 1.0, 1.0]),
}

def cos(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

# "king is to man as queen is to ___"
target = vecs["king"] - vecs["man"] + vecs["woman"]
print("king - man + woman =", target)

best = max(((w, cos(target, v)) for w, v in vecs.items() if w not in
            {"king", "man", "woman"}), key=lambda p: p[1])
print("closest word:", best[0], f"({best[1]:.3f})")

# The subtraction isolates "royalty" as a DIRECTION. Adding it to "woman"
# lands on "queen". Directions in the space carry meaning.`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Chapter 7 turned text into integers. But an integer is just a name —
    token 4021 tells the model nothing about what the word means, and nothing
    about which other tokens are like it.</p>

    <h2>Why ids alone are useless</h2>

    <div data-mount="cell-onehot"></div>

    <p>Every similarity is zero. To this representation, <em>cat</em> and
    <em>kitten</em> are exactly as related as <em>cat</em> and
    <em>helicopter</em>. Chapter 2's dot product has nothing to work with.</p>

    <p>What we want instead is a <strong>vector per word</strong>, positioned so
    that similar words sit near each other. Then the dot product means something
    again, and the whole of Part I applies.</p>

    <h2>Where does the position come from?</h2>

    <p>Nobody assigns these by hand. The trick is an observation from linguistics,
    usually quoted in J.R. Firth's phrasing:</p>

    <blockquote style="border-left:3px solid var(--line-strong);padding-left:1rem;margin:1.2rem 0;color:var(--ink-dim);font-style:italic">
      "You shall know a word by the company it keeps."
    </blockquote>

    <p>Words that mean similar things appear in similar contexts. <em>Cat</em> and
    <em>dog</em> both sit near <em>sat</em>, <em>drinks</em>, <em>the</em>. That
    is a measurable fact about text, and it is enough.</p>

    <div data-mount="cell-cooc"></div>

    <p>That grid is the raw material. Each row is one word's profile of company —
    a vector, already. It just needs cleaning up.</p>

    <div data-mount="cell-ppmi"></div>

    <p>Then squash those long, sparse rows down to a handful of dimensions with
    PCA, keeping the directions along which words differ most.</p>

    <div class="note">
      <span class="note-title">What PCA is doing, in one paragraph</span>
      <p>Each row is currently one number per vocabulary word — hundreds of
      dimensions, nearly all of them nearly zero. Most of those directions are
      useless: if every word in the corpus has about the same score for some
      dimension, that dimension tells you nothing about how words
      <em>differ</em>.</p>
      <p>PCA finds the few directions along which the words actually spread out
      the most, and throws the rest away. It is the same trade a shadow makes:
      you lose depth, but if you pick the angle well the shape is still
      recognisable. Here we keep the handful of directions that preserve as much
      of the spread as possible, so that words which were far apart in the
      original space stay far apart in the picture.</p>
    </div>

    <h2>What comes out</h2>

    <p>Below is that exact pipeline — count, reweight, reduce — run on a small
    corpus you can read. <strong>Every position is derived from the text. Nothing
    is placed by hand.</strong></p>

    <div data-mount="map"></div>

    <p>Click any word to see its nearest neighbours. Animals land near animals,
    vehicles near vehicles, plurals near their singulars — from counting, on a
    corpus of about sixty sentences.</p>

    <h2>Directions carry meaning</h2>

    <p>Here is the part that genuinely surprised people in 2013. Not only are
    similar words <em>close</em> — the <em>directions</em> between words are
    consistent.</p>

    <div data-mount="cell-analogy"></div>

    <p>The vector from <em>man</em> to <em>king</em> and the vector from
    <em>woman</em> to <em>queen</em> point the same way. So you can do arithmetic
    on meaning: subtract one word, add another, and land somewhere sensible.</p>

    <div data-mount="analogy"></div>

    <p>Try it on the embeddings built above. These are not curated results — the
    solver is running on vectors derived from that visible corpus, so you can see
    it work and see it fail.</p>

    <div class="note warn">
      <span class="note-title">Honest caveat</span>
      <p>Analogy arithmetic is real but oversold. It works cleanly for
      relationships that are strongly and consistently represented in the corpus,
      and degrades quickly otherwise. The original demonstrations also excluded
      the three input words from the answers — without that, the nearest vector
      is very often just one of the inputs.</p>
      <p>The solver here does the same exclusion. It is a real effect with a
      thumb quietly resting on the scale.</p>
    </div>

    <h2>How this actually appears in a model</h2>

    <p>Modern models do not compute embeddings by counting. The embedding table
    is simply <strong>part of the model's parameters</strong>, learned by gradient
    descent along with everything else:</p>

    <div data-tex-block="E \\in \\mathbb{R}^{V \\times d}, \\qquad x_t = E[\\text{token}_t]"></div>

    <p>A vocabulary of 100,000 tokens and 4,096 dimensions is a 410-million-entry
    matrix — and looking up a token is just indexing a row. The gradient reaching
    that row nudges the word's position, so words used similarly drift together
    over training. Same idea as the counting above; better execution.</p>

    <div class="note">
      <span class="note-title">Static vs contextual</span>
      <p>Everything in this chapter gives each word <strong>one</strong> vector.
      So "bank" gets a single position, averaging the riverbank and the financial
      institution into an unhelpful blur.</p>
      <p>The embedding table in a transformer has the same limitation — but it is
      only the <em>input</em>. Each layer of attention then rewrites those vectors
      using the surrounding words, so by the upper layers "bank" in a sentence
      about rivers and "bank" in a sentence about loans have moved far apart.
      Making the representation depend on context is exactly what chapter 10 is
      for.</p>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-onehot', codeCell({ code: CELL_ONEHOT, title: 'why one-hot fails' }).node);
  mount(article, 'cell-cooc', codeCell({ code: CELL_COOC, title: 'counting the company words keep' }).node);
  mount(article, 'cell-ppmi', codeCell({ code: CELL_PPMI, title: 'PPMI: more than chance?' }).node);
  mount(article, 'cell-analogy', codeCell({ code: CELL_ANALOGY, title: 'meaning arithmetic' }).node);

  /* --- the embedding map ------------------------------------------------------ */

  const emb = buildEmbeddings(CORPUS, { window: 3, dims: 8 });

  // Colour by rough semantic group, purely so the clustering is easy to see.
  const GROUPS = {
    animal: ['cat', 'cats', 'dog', 'dogs', 'bird', 'birds', 'fish', 'animals'],
    person: ['man', 'men', 'woman', 'women', 'boy', 'boys', 'girl', 'girls', 'king', 'queen', 'people'],
    vehicle: ['car', 'cars', 'truck', 'trucks', 'road', 'roads', 'fuel', 'drove'],
  };
  const groupOf = (w) =>
    Object.entries(GROUPS).find(([, list]) => list.includes(w))?.[0] || 'other';
  const GROUP_COLOR = { animal: series(0), person: series(2), vehicle: series(1), other: series(5) };

  const mapFig = figure({
    title: 'Words placed by the company they keep',
    hint: 'click a word',
    caption:
      'The two axes are the directions along which these words differ most (the first two ' +
      'principal components). They have no names — meaning lives in <em>relative</em> ' +
      'positions, not in the axes themselves.',
    alt:
      'A scatter plot of about forty-five words positioned by their co-occurrence statistics ' +
      'and reduced to two dimensions. Words are coloured by category. Animals cluster ' +
      'together, people cluster together, and vehicle-related words cluster together, with ' +
      'plural forms sitting close to their singulars. Selecting a word lists its nearest ' +
      'neighbours by cosine similarity.',
  });
  mount(article, 'map', mapFig);

  const mapBody = mapFig.querySelector('.fig-body');
  const chartHost = el('div');
  const nearHost = el('div', { class: 'readout' });
  mapBody.append(chartHost, nearHost);

  scatterChart(chartHost, {
    points: emb.points,
    labels: emb.vocab,
    colors: emb.vocab.map((w) => GROUP_COLOR[groupOf(w)]),
    title: 'embedding space (2 of 8 dimensions)',
    height: 420,
  });

  function showNeighbours(word) {
    const i = emb.vocab.indexOf(word);
    if (i < 0) return;
    const list = nearest(emb.vectors[i], emb, { exclude: [word], n: 6 });
    nearHost.innerHTML =
      `nearest to <span class="hl">${word}</span>:  ` +
      list.map((r) => `${r.word} <span class="hl2">${fmt(r.score, 2)}</span>`).join('   ');
  }

  const wordButtons = el('div', {
    style: 'display:flex;flex-wrap:wrap;gap:.25rem;margin-top:.7rem',
  });
  for (const w of emb.vocab) {
    const b = el('button', { class: 'btn small ghost', type: 'button' }, w);
    b.addEventListener('click', () => showNeighbours(w));
    wordButtons.append(b);
  }
  mapBody.append(wordButtons);
  showNeighbours('cat');

  /* --- analogy solver ---------------------------------------------------------- */

  const anFig = figure({
    title: 'Analogy solver',
    hint: 'running on the vectors above',
    caption:
      'Computes <code>b − a + c</code> and reports the closest words, excluding the three ' +
      'inputs. Some analogies land cleanly; others do not. Both outcomes are informative.',
    alt:
      'Three dropdown menus form an analogy of the form "a is to b as c is to what". ' +
      'The computed answer and the next closest candidates are listed with their cosine ' +
      'similarity scores.',
  });
  mount(article, 'analogy', anFig);

  const anBody = anFig.querySelector('.fig-body');
  const mkSelect = (initial) => {
    const s = el('select', { class: 'text-input', style: 'width:auto' });
    for (const w of emb.vocab) {
      s.append(el('option', { value: w, ...(w === initial ? { selected: '' } : {}) }, w));
    }
    return s;
  };

  const selA = mkSelect('man');
  const selB = mkSelect('woman');
  const selC = mkSelect('king');
  const anOut = el('div', { class: 'readout' });

  function solve() {
    const r = analogy(selA.value, selB.value, selC.value, emb);
    if (!r || !r.results.length) {
      anOut.textContent = 'no result';
      return;
    }
    const [top, ...rest] = r.results;
    anOut.innerHTML =
      `${selA.value} : ${selB.value}  ::  ${selC.value} : <span class="hl">${top.word}</span> ` +
      `<span class="hl2">${fmt(top.score, 3)}</span>\n` +
      `runners-up: ${rest.map((x) => `${x.word} ${fmt(x.score, 2)}`).join('   ')}`;
  }
  [selA, selB, selC].forEach((s) => s.addEventListener('change', solve));

  anBody.append(
    el('div', { class: 'control-row', style: 'align-items:center;gap:.5rem' },
      selA, el('span', {}, 'is to'), selB,
      el('span', {}, 'as'), selC, el('span', {}, 'is to…')),
    anOut,
    el('div', { class: 'control-row' },
      actionButton('cat → cats, dog → ?', () => {
        selA.value = 'cat'; selB.value = 'cats'; selC.value = 'dog'; solve();
      }),
      actionButton('man → woman, king → ?', () => {
        selA.value = 'man'; selB.value = 'woman'; selC.value = 'king'; solve();
      }),
      actionButton('car → cars, truck → ?', () => {
        selA.value = 'car'; selB.value = 'cars'; selC.value = 'truck'; solve();
      })),
  );
  solve();

  /* --- under the hood ----------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: why analogies work, and where the geometry misleads', `
    <p><strong>The parallelogram.</strong> Analogy arithmetic works when a
    relationship is encoded as an approximately constant offset:
    <span data-tex="v_{\\text{king}} - v_{\\text{man}} \\approx v_{\\text{queen}} - v_{\\text{woman}}"></span>.
    Rearranged, that is exactly the
    <span data-tex="b - a + c"></span> the solver computes. It holds when the
    relationship appears in many similar contexts, and it fails when it doesn't —
    which is most relationships.</p>

    <p><strong>Count-based and prediction-based methods are closely related.</strong>
    Levy and Goldberg showed in 2014 that word2vec's skip-gram with negative
    sampling is implicitly factorising a shifted PMI matrix. The counting pipeline
    in this chapter and the neural one people usually reach for are, up to details,
    approximating the same object. GloVe made the connection explicit by fitting
    log co-occurrence counts directly.</p>

    <p><strong>Cosine similarity has a frequency bias.</strong> Rare words end up
    with larger-norm, less reliable vectors, and very frequent words drift toward
    the centroid of everything. This inflates similarity between common words and
    makes cosine less trustworthy across very different frequency bands than it
    looks.</p>

    <p><strong>High dimensions are not intuitive.</strong> In 300 dimensions,
    randomly chosen vectors are nearly orthogonal with overwhelming probability,
    and almost all the volume of a ball sits near its surface. The upside is
    capacity — the Johnson–Lindenstrauss lemma says you can pack exponentially
    many near-orthogonal directions into <span data-tex="d"></span> dimensions —
    which is why a few thousand dimensions can hold distinctions among hundreds of
    thousands of tokens. The downside is that any 2-D picture, including the one
    above, is a heavy projection: two words that look adjacent may be far apart in
    the dimensions the plot discarded.</p>

    <p><strong>Embeddings inherit the corpus's biases.</strong> Because the
    geometry is learned from how people actually write, socially loaded
    associations are learned as faithfully as grammatical ones — Bolukbasi et al.
    (2016) found occupation analogies reproducing gender stereotypes directly.
    These are not glitches; they are accurate summaries of the training text, which
    is precisely the problem, and it does not go away in a large model.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2013,
      title: 'Efficient Estimation of Word Representations in Vector Space (word2vec)',
      authors: 'Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean — the architectures',
      url: 'https://arxiv.org/abs/1301.3781',
    },
    {
      year: 2013,
      title: 'Distributed Representations of Words and Phrases and their Compositionality',
      authors: 'Mikolov, Sutskever, Chen, Corrado & Dean — negative sampling, and the paper '
        + 'whose objective Levy & Goldberg later showed factorises a PMI matrix',
      url: 'https://arxiv.org/abs/1310.4546',
    },
    {
      year: 2014,
      title: 'GloVe: Global Vectors for Word Representation',
      authors: 'Jeffrey Pennington, Richard Socher & Christopher Manning',
      url: 'https://nlp.stanford.edu/pubs/glove.pdf',
    },
    {
      year: 2014,
      title: 'Neural Word Embedding as Implicit Matrix Factorization',
      authors: 'Omer Levy & Yoav Goldberg — why counting and predicting converge',
      url: 'https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization',
    },
    {
      year: 2016,
      title: 'Man is to Computer Programmer as Woman is to Homemaker?',
      authors: 'Tolga Bolukbasi et al. — bias in embedding geometry',
      url: 'https://arxiv.org/abs/1607.06520',
    },
  ]));

  /* --- exercises ------------------------------------------------------------------ */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'onehot',
      type: 'choice',
      prompt: '<p>What is fundamentally wrong with one-hot vectors as word representations?</p>',
      choices: [
        { text: 'They use too much memory.',
          why: 'They are large, but that is fixable with a sparse representation. The fatal problem survives any amount of memory.' },
        { text: 'Every pair of distinct words has a dot product of zero, so the representation carries no information about which words are related.',
          correct: true,
          why: 'Right. All one-hot vectors are mutually perpendicular by construction, so every distinct pair scores identically — zero. Similarity, and therefore everything downstream that depends on it, is destroyed before the model starts.' },
        { text: 'They cannot represent words outside the vocabulary.',
          why: 'True, but that is tokenization\'s problem (chapter 7) and sub-words already solve it. Even with perfect coverage, one-hot still carries no similarity.' },
        { text: 'They are not differentiable.',
          why: 'They are constants fed into the model — differentiability is not at issue.' },
      ],
    },
    {
      id: 'context',
      type: 'choice',
      prompt:
        '<p>The word "bank" appears in a river sentence and a finance sentence. What does the ' +
        'embedding table in a transformer give it?</p>',
      choices: [
        { text: 'Two vectors, chosen by which meaning applies.',
          why: 'The lookup table has exactly one row per token id. It has no way to know which sense you meant — it has not seen the sentence.' },
        { text: 'One vector in both cases — the attention layers above then pull them apart using context.',
          correct: true,
          why: 'Exactly, and this is the key architectural point. The embedding table is static and identical for both. Each attention layer rewrites that vector using the surrounding words, so by the upper layers the two senses have moved far apart. That is what "contextual representation" means, and it is what chapter 10 builds.' },
        { text: 'A vector averaged over the whole sentence.',
          why: 'The embedding lookup happens before anything has looked at the sentence — it is a plain row index.' },
        { text: 'No vector; ambiguous words are skipped.',
          why: 'Nothing is skipped. Every token gets its row.' },
      ],
    },
    {
      id: 'code-nearest',
      type: 'code',
      prompt:
        '<p>Write <code>top_k(target, vecs, words, k=3)</code> returning the <code>k</code> ' +
        'words with the highest <strong>cosine similarity</strong> to <code>target</code>, ' +
        'best first, as a list of strings.</p>' +
        '<p>Use cosine, not raw dot product — otherwise long vectors win regardless of ' +
        'direction.</p>',
      starterSetup: `import numpy as np
words = ["cat", "kitten", "dog", "car", "truck"]
vecs = np.array([
    [0.90, 0.80, 0.10],
    [0.88, 0.82, 0.10],
    [0.80, 0.50, 0.10],
    [0.00, 0.10, 0.90],
    [0.10, 0.00, 0.95],
])
# A deliberately long vector, to catch anyone using a raw dot product:
words.append("loud"); vecs = np.vstack([vecs, np.array([5.0, 0.5, 3.0])])
`,
      starter: `def top_k(target, vecs, words, k=3):
    # Rank by cosine similarity and return the k best words.
    pass
`,
      solution: `def top_k(target, vecs, words, k=3):
    scored = []
    for vec, word in zip(vecs, words):
        cos = (target @ vec) / (np.linalg.norm(target) * np.linalg.norm(vec) + 1e-9)
        scored.append((cos, word))
    scored.sort(reverse=True)
    return [word for _, word in scored[:k]]
`,
      check: `
result = top_k(vecs[0], vecs, words, k=3)
assert result is not None, "top_k returned None — did you forget to return the list?"
result = list(result)
assert all(isinstance(w, str) for w in result), f"expected a list of words, got {result!r}"
assert result[0] == "cat", f"the closest vector to cat's own vector is cat itself, got {result[0]!r}"
assert result[1] == "kitten", (
    f"expected 'kitten' second, got {result[1]!r} — if you got 'loud', you are ranking by "
    "raw dot product; that vector is long but points elsewhere. Divide by both norms."
)
assert top_k(vecs[3], vecs, words, k=2)[1] == "truck", "the word closest to 'car' (after itself) should be 'truck'"

# k MUST BE RESPECTED. Returning everything sorted satisfies every check above.
assert len(result) == 3, (
    f"top_k(..., k=3) must return exactly 3 words, but returned {len(result)}. "
    "Sorting the whole vocabulary is not the same as taking the top k."
)
for kk in (1, 2, 4):
    got = list(top_k(vecs[0], vecs, words, k=kk))
    assert len(got) == kk, f"k={kk} should return {kk} words, got {len(got)}"
`,
      wrong: [
        {
          label: 'ignores k and returns the whole vocabulary sorted',
          code: `def top_k(target, vecs, words, k):
    def cos(a, b):
        return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
    order = sorted(range(len(words)), key=lambda i: -cos(vecs[i], target))
    return [words[i] for i in order]
`,
        },
      ],
      why:
        '<p>Correct — and the <code>loud</code> trap is the point. Its raw dot product with ' +
        '<code>cat</code> is the largest of any word, purely because it is long. Cosine ' +
        'divides that magnitude out and asks only about direction, which is what "similar ' +
        'meaning" actually means here.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
