# 08 — Embeddings

## Claims I verified

### VERIFIED — one-hot gives zero similarity

```
       cat · kitten      = 0.0
       cat · dog         = 0.0
       cat · helicopter  = 0.0
```

Exactly as promised. Good, blunt, three-line demonstration.

### VERIFIED — the co-occurrence cell runs, but the prose describes a matrix it deletes

The text motivating the cell:

> "Words that mean similar things appear in similar contexts. **Cat and dog both
> sit near `sat`, `drinks`, `the`.** That is a measurable fact about text, and it
> is enough."

The cell's second line:

```python
vocab = sorted(set(tokens) - {"the", "a", ".", "on"})
```

**`the` is removed from the vocabulary.** So one of the three words named as
evidence is not in the matrix at all. Verified — here's the actual vocab:

```
['cat','cats','dog','dogs','drinks','mat','mats','milk','rug','rugs','sat','water']
```

And here is `cat`'s actual row:

```
{'cat':0, 'cats':0, 'dog':0, 'dogs':0, 'drinks':1, 'mat':0, 'mats':0,
 'milk':1, 'rug':0, 'rugs':1, 'sat':1, 'water':0}
```

Four non-zero entries out of twelve, all equal to 1. The text calls this "one
word's profile of company", which is generous for a vector with four 1s in it.
`cosine(cat, dog)` does come out at 0.67 vs `cosine(cat, milk)` at 0.29, so the
idea does survive — but nothing in the printed output shows that, because the
cell prints one row of a heatmap and stops. Printing the two cosines would take
one line and would actually demonstrate the chapter's thesis instead of asserting
it.

**Also verified: `cat` co-occurs with `rugs`.** That's a window bleed across a
sentence boundary — `"the rugs . a cat drinks"` — because the ±3 window ignores
the `.` tokens. Real co-occurrence pipelines window within sentences or
documents. Nothing mentions this, and the artifact is visible in the one row the
cell prints. If I built this for real I'd reproduce the bug.

### VERIFIED — PPMI cell runs, but on made-up numbers, not the matrix above

```
counts:              PPMI:
 [[0. 8. 1.]          [[0.   0.68 0.11]
  [8. 0. 1.]           [0.68 0.   0.11]
  [1. 1. 0.]]          [0.11 0.11 0.  ]]
```

Correct arithmetic. But `C` is redefined from scratch as a hand-written 3×3 —
the co-occurrence matrix computed in the previous cell is thrown away. The
chapter's stated pipeline is "count, reweight, reduce"; the code does
"count" and then "reweight *something else*". The learner never sees PPMI
applied to the thing they just counted, and never sees the "reduce" (PCA) step
in code at all — it appears only as the sentence "Then squash those long, sparse
rows down to a handful of dimensions with PCA."

So the chapter's headline claim —

> "Below is that exact pipeline — count, reweight, reduce — run on a small
> corpus you can read. Every position is derived from the text."

— is true of the *widget* and false of the *code cells*. Chaining the three
cells together would be maybe ten extra lines (`np.linalg.svd` on the centred
PPMI matrix) and would make the chapter's central promise runnable.

### VERIFIED — the analogy cell, and it is more rigged than the "honest caveat" admits

```
king - man + woman = [1. 1. 0.]
closest word: queen (1.000)
```

Cosine **exactly 1.000**, because `king - man + woman` is *literally the vector
`queen`*: the six vectors are hand-built on an orthogonal `[royal, female,
young]` basis so the parallelogram is exact by construction, not approximate.

Full scores:
```
{'king':0.707, 'queen':1.0, 'man':0.0, 'woman':0.707, 'prince':0.5, 'princess':0.816}
```

The chapter does include a good "Honest caveat" box, and it says the right
things ("It is a real effect with a thumb quietly resting on the scale"). But
the caveat is about the *original word2vec demonstrations*, not about this cell,
and this cell is not a demonstration of anything — it's an identity. The comment
"The subtraction isolates 'royalty' as a DIRECTION" describes an operation that
cannot fail on these inputs.

**One more thing nobody mentions:** `vecs["man"]` is the **zero vector**
`[0,0,0]`. Its cosine with everything is `0.0` only because of the `+ 1e-9`
epsilon in the denominator — without it you'd get `nan`. So the chapter's
similarity function silently depends on a numerical fudge that appears in the
code with no comment, applied to a word whose "meaning vector" is the origin.
For a chapter whose thesis is "meaning as geometry", having `man` be the point
with no direction at all is an unfortunate accident.

Better: use the vectors the widget derives from the visible corpus, and show
the analogy *partially* working. The chapter even invites this —
"Try it on the embeddings built above... so you can see it work and see it fail"
— and then gives me a cell where it cannot fail.

## Explanation-to-code gaps

**The PCA step is the whole "reduce" and there is no code for it.** "Squash
those long, sparse rows down to a handful of dimensions with PCA, keeping the
directions along which words differ most." I know what PCA is — eigenvectors of
the covariance, I did this in linear algebra — but I don't know: do you centre
first? Do you use SVD on the PPMI matrix directly or eigendecomposition of
`XᵀX`? Do you scale by singular values or not (this matters a lot for embedding
quality)? Those are exactly the decisions that separate "I understand PCA" from
"I can build embeddings", and this is the chapter where they belong.

**The jump from counting to learned embeddings is one paragraph.**

> "The embedding table is simply part of the model's parameters, learned by
> gradient descent along with everything else... The gradient reaching that row
> nudges the word's position, so words used similarly drift together over
> training. Same idea as the counting above; better execution."

I have no code for this, and I have a specific question the paragraph raises and
doesn't answer: **what is the gradient of a table lookup?** `E[token_t]` is
indexing, not multiplication. Chapter 6's engine has `+`, `*` and `relu` — none
of which is "select row `i`". The answer (scatter-add into the row, zeros
elsewhere) is a nice, short, genuinely illuminating derivation, and it is the
one thing standing between me and implementing an embedding layer. It's not
here.

**"A vocabulary of 100,000 tokens and 4,096 dimensions is a 410-million-entry
matrix"** — good, concrete. But then: how is that initialised? Is it tied to
the output projection (weight tying — a real and common choice)? Not mentioned.

## Hand-waving

- **"Then squash those long, sparse rows down"** — "squash" is doing a lot of
  work; it's the same word the course used for activation functions in chapter
  3, meaning something completely different. Small, but confusing.
- **"Same idea as the counting above; better execution."** This is the pivot of
  the chapter and it gets seven words. The panel does much better (Levy &
  Goldberg on skip-gram implicitly factorising shifted PMI), but the body
  asserts an equivalence that took a research paper to establish.
- **"Modern models do not compute embeddings by counting."** True, but this
  sentence lands right after eight screens of counting, and the chapter never
  says *why* the counting version was worth learning if nobody uses it. (The
  answer — that it makes the geometry visible and it's provably related — is in
  the panel.)

## Missing pieces

- **The gradient of an embedding lookup** (above). Most important.
- **Dimensionality choice.** How many dimensions, and how would I know?
- **Weight tying** between the embedding matrix and the output softmax.
- **How embeddings are actually evaluated.** The chapter shows analogies and
  says they're oversold. So what *is* the measurement? (Cosine on WordSim-353,
  downstream task performance — one sentence.)
- **Contextual vs static gets one box and it's the most important idea in the
  chapter.** "Static vs contextual" explains that attention rewrites these
  vectors — which is the bridge to chapter 10 — and it's in a call-out rather
  than the main line.

## What was genuinely good

**The one-hot opening is the best-motivated section in the whole course.** Show
the naive representation, show that every similarity is zero, conclude "Chapter
2's dot product has nothing to work with." That's a problem statement that makes
the solution feel necessary rather than clever. Compare chapter 3's XOR
limitation, which is only asserted — this one is *run*.

The panel is, again, the strongest part:

> "Rare words end up with larger-norm, less reliable vectors, and very frequent
> words drift toward the centroid of everything. This inflates similarity
> between common words and makes cosine less trustworthy across very different
> frequency bands than it looks."

That is a real, practical, non-obvious warning I have not seen elsewhere in an
intro.

And:

> "In 300 dimensions, randomly chosen vectors are nearly orthogonal with
> overwhelming probability... The downside is that any 2-D picture, including
> the one above, is a heavy projection: two words that look adjacent may be far
> apart in the dimensions the plot discarded."

Telling me the chapter's own headline figure is misleading, and why, in the
chapter itself. That's the behaviour that makes me trust the rest.

The bias section is handled well too — "These are not glitches; they are
accurate summaries of the training text, which is precisely the problem" is the
right framing and avoids both of the usual failure modes.

The Firth quote ("You shall know a word by the company it keeps") followed
immediately by "That is a measurable fact about text, and it is enough" is a
good move — it turns a slogan into a plan.

## The exercises

**Ex 1 (what's wrong with one-hot).** Answer b. Well-posed; (a) "they use too
much memory" is a genuinely tempting distractor because it's *also true*, just
not fundamental. Good.

**Ex 2 (what does the embedding table give "bank").** Answer b. This is the
best multiple-choice question in the course — it tests the one thing that
actually bridges to chapter 10, and the correct answer contains the mechanism
("the attention layers above then pull them apart using context") rather than
just a label.

**Ex 3 (code, `top_k`).** I ran the real checker. It passes correct code and
catches the intended trap. **But the failure message the exercise is built
around is unreachable.**

The setup deliberately appends a long decoy vector:

```python
words.append("loud"); vecs = np.vstack([vecs, np.array([5.0, 0.5, 3.0])])
```

and the second assertion has the teaching message:

```
expected 'kitten' second, got ... — if you got 'loud', you are ranking by raw
dot product; that vector is long but points elsewhere. Divide by both norms.
```

I submitted the raw-dot-product version — the exact mistake that message exists
for — and got:

```
  fail  raw dot (the trap): the closest vector to cat's own vector is cat itself, got 'loud'
```

It fails on assertion **#1**, not #2. `loud @ cat = 4.9` beats `cat @ cat = 1.46`,
so `loud` ranks *first*, and the learner sees a message about cat being closest
to itself with no mention of dot products, norms, or vector length. The
carefully-written hint never fires for the mistake it was written for.

Fix: either merge the hint into assertion #1, or shrink `loud` so it displaces
only the second slot (e.g. `[1.2, 1.0, 0.15]` — long-ish, similar direction).

**Prompt information: sufficient.** The line "Use cosine, not raw dot product —
otherwise long vectors win regardless of direction" arguably gives away the trap
before it's sprung, which makes the unreachable message doubly odd.

**Difficulty: right**, roughly five minutes.

## Pacing

Slightly too slow through the counting material (three cells and a widget to
establish co-occurrence), and much too fast at the transition that matters —
"How this actually appears in a model" is four paragraphs to cover the entire
difference between what I just learned and what models actually do. Rebalance
toward the second.
