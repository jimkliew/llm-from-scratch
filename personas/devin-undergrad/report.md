# Devin — overall report

**Read:** README + chapters 01–10.
**Ran:** every runnable code cell in chapters 2–10, in the same Pyodide runtime
the site uses (`pyodide` + NumPy 2.4.3 + the real `viz` bridge), plus every
invited variation ("try changing X and run again"), plus all six code exercises
against their real checkers with both correct and deliberately-wrong
implementations. Findings below marked **[VERIFIED]** were produced by
execution; the rest are reading.

---

## The short version

The *explanations* in this course are excellent — better than any of the four
or five other "build an LLM" resources I've worked through. The Under-the-hood
panels in particular are the best technical writing here, and several of them
(the linear-collapse proof, forward-vs-reverse-mode AD, depth-vs-width,
why-not-accuracy) answered questions I'd been carrying around for a year.

The *code* does not live up to the prose. Four separate cells print something
that contradicts the sentence next to them. Two exercises pass implementations
that are exactly the mistake they were written to catch. The autodiff engine
can't be used for more than one training step and nothing says so. And the
attention function — the destination of the whole course — breaks on the first
thing anyone would do with it.

And the structural problem behind all of it: **the course promises I will train
a transformer and build an agent, and it stops at chapter 10 of 21.** Everything
from multi-head onward is `NOT YET WRITTEN`. As it stands, this is an excellent
*explanation* of a machine I cannot build.

**Would I keep going?** Yes, immediately, if chapters 11–14 existed. Right now
I've finished it and I'm exactly where I was before in terms of being able to
write one.

---

## What worked, specifically

- **The "two loops" framing in chapter 1.** Separating the model from the
  harness fixed a confusion I didn't know I had. Best single idea in the course.
- **Every Under-the-hood panel.** The chapter-2 panel derives the `√d_k` scaling
  *eight chapters before it's used*, so that when the line appeared in chapter
  10 I already knew why. That's real course design.
- **Motivating algorithms by making the alternative painful.** Chapter 6 times
  the naive gradient before introducing backprop; chapter 8 shows every one-hot
  similarity is zero before introducing embeddings; chapter 9 builds a working
  bigram model before breaking it. This is the right structure and most courses
  don't bother.
- **Checking claims numerically in the same cell that makes them.** Chapter 6
  does this twice. It's the habit I most want to steal.
- **Chapter 7's strawberry explanation.** "It is a memory task rather than a
  looking task." Best sentence in the course.
- **Chapter 10's dictionary framing for Q/K/V**, and the second (efficiency)
  reason for the causal mask, which I'd never seen stated.
- **Honesty in the panels** — flagging that the analogy demo has "a thumb quietly
  resting on the scale", that the universal approximation theorem "does not
  settle things", that the chapter's own 2-D embedding plot is a misleading
  projection. That's what earns trust.
- **The chapter-10 numbers check out exactly** [VERIFIED]: "cat puts about 45% of
  its attention on itself and 41% on mouse" → I measured 44.8% and 41.2%.
  Someone was careful there.

---

## Top problems, worst first

### 1. The course promises a transformer and an agent, and stops at chapter 10 of 21

**Chapter:** 01 (and the README)

> "By the end you will have trained a real transformer on your own machine and
> watched an agent read, search and edit a codebase, one protocol frame at a
> time."

**Why it's a problem.** Eleven chapters are marked `NOT YET WRITTEN`: multi-head,
position, block, train, sampling, scaling, alignment, inference, protocol,
agent-loop, papers. That is *everything* the promise refers to. Meanwhile five
live chapters forward-reference chapters that don't exist as if they resolve
open questions — chapter 3 → "chapter 14", chapter 6 → "chapter 13" and
"chapter 14", chapter 9 → "chapter 15", chapter 10 → "chapter 12". Each of those
is the *only* place the course addresses something important (residual
connections, temperature, positional encoding, the softmax/cross-entropy
gradient). For a reader whose goal is to build one, the course ends precisely
where building begins. The promise isn't ambitious, it's currently false.

**Fix.** Put a short honest banner in chapter 1: "Chapters 1–10 are complete;
11–21 are in progress. Today the course takes you from zero to a full
understanding of attention." Change every forward reference to an unwritten
chapter into either a self-contained answer or an explicit "not yet covered —
here's the one-line version and a paper link". Neither costs much and both
remove the sense of being led somewhere that isn't there.

---

### 2. [VERIFIED] Chapter 5 tells you divergence looks like `inf` in twenty steps. It doesn't.

**Chapter:** 05

> "Run it, then set `lr = 1.1` and run it again. **The loss goes to infinity in
> about twenty steps.** This is not a rare edge case; it is the single most
> common way a training run dies."

**Why it's a problem.** I ran the cell verbatim with `lr = 1.1`:

```
lr=  1.1: final w=-5877.59 final loss=3.45637e+07
```

At step 20 the loss is **2.35e4**. After the cell's full 40 steps it is
**3.46e7** — large, and entirely finite. Actual overflow happens around step
**1,900** (and raises `OverflowError` rather than producing `inf`). So the
chapter teaches me to recognise a dying training run by a symptom the code does
not produce, and Exercise 2 in the same chapter then repeats the false premise
("the loss rises steadily, reaching `inf` after a few dozen steps"). If I were
debugging a real run and looking for `inf`, I'd conclude everything was fine.
The true symptom — smooth ~44%-per-step growth — is the one people actually
miss, so getting this right is *better* teaching, not just more accurate.

**Fix.** Either raise the divergent learning rate (`lr = 2.5` blows up fast), or
describe what happens: "the loss grows by about 44% every step and is 34 million
after forty — that is what divergence looks like long before it reaches `inf`."
Update Exercise 2's stem to match.

---

### 3. [VERIFIED] The autodiff engine has no `zero_grad`, and the chapter's own suggested experiment fails because of it

**Chapter:** 06

> `# Now try something with a ReLU in it and see the gate close:`
> `#   h = (x * w).relu();  out = h * Value(3.0);  out.backward()`

**Why it's a problem.** I pasted those three lines at the bottom of the cell, as
instructed. `x * w = -2.0`, so the gate *is* shut and both gradients should be
`0.0`. What actually prints:

```
after relu experiment:  x.grad = 8.0   w.grad = -16.0
```

— because `x.grad` and `w.grad` still hold the values from the `L.backward()`
twelve lines above. With fresh `Value`s it gives `0.0` and `0.0` correctly. I
also confirmed the general case: calling `backward()` twice on the same graph
doubles every gradient (`4.0` → `8.0`).

That's the surface bug. The real problem is what it reveals: the chapter
explains beautifully *why* gradients accumulate with `+=` within one pass
("It is one of the classic bugs"), and never mentions that accumulation *across*
passes is also happening and is wrong. `optimizer.zero_grad()` is the first line
of every PyTorch training loop and the most common thing beginners forget — the
exact same bug, in the other direction. The chapter claims "PyTorch is this idea
with fast kernels bolted on" while omitting the one API call you cannot train
without, and chapter 5 has already run a 4,000-step loop that this engine could
not perform.

**Fix.** Add a `zero_grad` (three lines), fix the ReLU suggestion to use fresh
values, and add one sentence: "The `+=` that makes one backward pass correct
makes two backward passes wrong — which is why every framework makes you call
`zero_grad()` between steps."

---

### 4. [VERIFIED] Chapter 4's "any depth" exercise passes a hardcoded two-layer answer *and* the wrong-ReLU answer

**Chapter:** 04, Exercise 3

> "Write `forward(x, layers)` for a network of **any** depth... Apply ReLU after
> every layer **except the last one**."

**Why it's a problem.** I ran the real checker against two deliberately wrong
implementations. Both scored full marks:

```
  hardcoded-2-layer:  PASS
  relu-on-last:       PASS
```

The depth requirement is checked only by
`assert forward(np.array([1.0, 0.0]), deep) is not None` — non-`None` is not a
test of anything, so an implementation that indexes `layers[0]` and `layers[1]`
and ignores the rest passes. And the ReLU requirement is untestable on this
network: every correct output is `0.0` or `1.0`, both non-negative, so a final
ReLU is a no-op on all four cases. **The exercise cannot distinguish the right
answer from the two specific wrong answers it was written to catch.** A learner
gets a green tick for the misconception.

**Fix.** Two assertions. Add a layer stack whose correct output is negative (a
final `(np.array([[-1.0]]), np.array([0.0]))` gives `-1.0`; a final ReLU gives
`0.0`), and assert an exact value on the 3-layer `deep` stack instead of
`is not None`.

---

### 5. [VERIFIED] Chapter 5's flagship training demo works for the seed it's pinned to, and fails 40% of the time otherwise — silently

**Chapter:** 05

> "Here is everything so far, working: the XOR network from chapter 4, finding
> its own weights."
> `rng = np.random.default_rng(0)`

**Why it's a problem.** I ran it across seeds 0–9, changing nothing else:

```
  seed 3: final loss 0.12513  preds [0.5  0.5  0.99 0.02]  learned=False
  seed 5: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
  seed 7: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
  seed 8: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
```

**Four in ten don't learn XOR.** Three of them collapse to exactly `0.16671`
with constant predictions — the dead-ReLU failure that chapter 3 explicitly
taught me about, occurring live in the course's own headline demo. The seed is
pinned so this never appears, and nothing says the seed is load-bearing.

This teaches "run the loop, get XOR", which is false, and it discards the single
most valuable lesson available: training is stochastic and sometimes just fails.
The first time a reader's own run lands on 0.1667 they will assume their
gradients are wrong.

**Fix.** Loop over five seeds and print all five final losses. Add one sentence:
"About a third of random starts collapse — every hidden unit dies and the output
is constant. That is the dead ReLU from chapter 3, and restarting is a real
thing people do." Costs three lines, gains the most honest paragraph in the
course.

---

### 6. [VERIFIED] Chapter 6's headline number is wrong by a factor of two million — and the error *weakens* the chapter's argument

**Chapter:** 06

> `print(f"a 1-billion-weight model would take {elapsed * 2_000_000 / 3600:.0f} hours")`
> `print("...for ONE step of training. There are hundreds of thousands of steps.")`

prints:

```
a 1-billion-weight model would take 8 hours
```

**Why it's a problem.** `numerical_gradient` does `2n` calls to `loss`, and
`loss(w) = np.sum((w-3.0)**2)` is itself O(n). The algorithm is **O(n²)**. The
scale factor `2_000_000` (= `1e9/500`) accounts only for the extra *weights*,
not for each forward pass also being 2,000,000× more expensive. The honest
figure is `elapsed * (2e6)² / 3600` ≈ **1.56e7 hours ≈ 1,800 years per step**.

"8 hours" sounds like something you could throw a cluster at. The chapter's very
next claim is that backprop is "Not 'faster'. **A different complexity class.**"
— which is exactly right, and exactly what the understated number contradicts.
The mistake sabotages the paragraph it's setting up.

**Fix.** `elapsed * (2_000_000 ** 2) / 3600 / 24 / 365` and print years. Or drop
the extrapolation and say the true thing: "this is O(n²) — `2n` forward passes,
each costing O(n)."

---

### 7. [VERIFIED] Chapter 10's attention function can't batch, and is presented as complete

**Chapter:** 10

> "That is chapter 1's preview, complete and running. Six lines."

**Why it's a problem.** I fed it a batch — the first thing anyone does with a
working attention function:

```
*** does attention() handle a BATCH (B,n,d)?
   FAILS: ValueError matmul: Input operand 1 has a mismatch in its core dimension 0
```

`Q @ K.T` reverses *all* axes of a 3-D array, giving `(d, n, B)` instead of the
transpose you want. `np.triu(np.ones_like(scores), k=1)` is wrong on a batched
score tensor too. Every real transformer runs `(batch, heads, seq, d_k)`.

The correct form — `K.swapaxes(-1, -2)` — is the same number of characters.
This is the endpoint of ten chapters, the code the whole course builds toward,
and it is written in a shape that is wrong the moment there is more than one
sequence, with nothing saying so. I understand attention now and still cannot
write the attention in a model. (Exercise 4's checker is 2-D only too, so the
graded solution has the same limitation.)

**Fix.** Write `K.swapaxes(-1, -2)` and mask on the last two axes from the
start, and add one line: "written this way it also works on `(batch, heads, seq,
d_k)`, which is the shape every real model uses." One sentence turns a dead end
into a foundation.

---

### 8. [VERIFIED] Two exercises pass the exact wrong answer they were written to catch

**Chapter:** 09, Exercise 4 (and 08, Exercise 3)

> "Implement `softmax(logits)` so it is **numerically stable** — it must not
> overflow on large inputs."

**Why it's a problem.** A learner who subtracts the **minimum** instead of the
maximum passes every assertion:

```
  PASS  stable         (subtract max)
  fail  naive exp
  PASS  subtract min   <-- should not pass
```

The stability test is `[1002.0, 1001.0, 1000.1]` — a *tight cluster*, so
subtracting the min gives `[1.9, 0.9, 0.0]`, which is safe. On spread-out
logits the same code does exactly what the exercise forbids:

```
  logits [1000.0, 0.0]  -> [nan  0.]
```

Chapter 8's `top_k` has a companion problem: the setup plants a long decoy
vector `loud` and writes a careful teaching message on assertion #2 ("if you got
'loud', you are ranking by raw dot product... Divide by both norms"). I
submitted the raw-dot-product version and it fails on assertion **#1** instead —
`loud` ranks *first*, not second — so the learner sees "the closest vector to
cat's own vector is cat itself, got 'loud'", with no mention of dot products or
norms. **The hint never fires for the mistake it was written for.**

**Fix.** Ch 9: add `assert np.all(np.isfinite(softmax(np.array([1000.0, 0.0]))))`.
Ch 8: fold the dot-product hint into assertion #1, or shrink `loud` (e.g.
`[1.2, 1.0, 0.15]`) so it displaces only the second slot.

---

### 9. [VERIFIED] Four "try this and watch X" instructions don't produce X

**Chapters:** 02, 03, 10

These are individually small and collectively corrosive — they're the moments
where the course invites a reader to test it, and the reader discovers the text
is unreliable.

**Ch 2** > `# Try changing k to [-1.0, 3.0] and run again. Watch the sign flip.`
With `q = [3.0, 1.0]`, the result is **`0.0`**. The suggested vector is exactly
*perpendicular* — there is no sign to flip. (It's the other bullet's example,
silently.)

**Ch 3** > `# Flip the sign of w[2] and run again. One weight changed the answer
entirely.` `z` goes 0.1 → 1.3. Both positive, so the ReLU is a no-op in both
runs — the cell called "the whole neuron" never shows the squash doing anything.

**Ch 10** > "Dividing by √d_k restores unit variance." The cell prints scaled
standard deviations of **0.32, 0.91, 1.45**. It draws six key vectors, so
`raw.std()` is a six-sample estimate and can't demonstrate a variance claim.

**Ch 10** > "Token 0 puts most of its weight on itself and token 1." The row is
`[0.326, 0.308, 0.183, 0.183]` — barely above uniform (0.25), and 1.8 points
above the token it's meant to be distinguishing from. Meanwhile the *figure's*
vectors give a crisp 45/41/7/7 (which I verified exactly). The only runnable
attention example is the least convincing one.

**Fix.** Ch 2: use `k = [-1.0, 3.5]`, or keep the vector and change the lesson to
"watch it hit exactly zero — these are perpendicular." Ch 3: pick weights where
flipping takes `z` negative and the output snaps to 0. Ch 10: change `(6, d_k)`
to `(512, d_k)`; scale the demo `X` up ~2.5× so the weights separate.

---

### 10. There is no bridge from scalar backprop to matrix backprop, and three chapters depend on one

**Chapters:** 05, 06, 08

> Ch 5: `# backward (chapter 6 derives every one of these lines)`
> `d_W2, d_b2 = h.T @ d_pred, d_pred.sum(0)`

**Why it's a problem.** Chapter 6 does *not* derive those lines. It derives
scalar backprop and builds a scalar `Value` engine (verified: it holds a Python
float and has only `+`, `*`, `relu` — `__sub__`, `__pow__`, `__truediv__`,
`__radd__` and `__rmul__` all raise `TypeError`). So the promise is unkept, and
the specific question — *given `Z = X @ W + b`, what is `dW`?* — is answered
nowhere in ten chapters, despite being used in chapter 5 and needed for
everything after.

Chapter 8 inherits the same gap in a sharper form: "The gradient reaching that
row nudges the word's position." What *is* the gradient of a table lookup?
`E[token]` is indexing, not a matmul, and chapter 6's engine has no such
operation. That single derivation is what stands between me and writing an
embedding layer.

This is the difference between understanding the chain rule and being able to
write a backward pass, and it's the gap I care about most, because it's the one
that stops me building anything.

**Fix.** One box in chapter 6: "for `Z = XW`, `dW = Xᵀ dZ` and `dX = dZ Wᵀ` —
here is where each transpose comes from, checked numerically." Then chapter 5's
deferral becomes true, chapter 8's embedding gradient is a two-line corollary,
and the reader can actually write a layer.

---

## Smaller things worth fixing

- **Ch 3** [VERIFIED] The OR-gate exercise's success message says "any bias
  strictly between −1 and 0 works". `b = 0.0` also works, because `step` uses
  `z > 0`. The range is `(−1, 0]`.
- **Ch 4** The "forward pass" cell and the "XOR, solved by hand" cell use
  *identical* weights, so the chapter spoils its own reveal one screen early and
  then presents it as a surprise.
- **Ch 4** Exercise 1's correct answer says a 0-hidden-layer network "computes
  W·x + b and then squashes it" — the chapter's own rule is no activation on the
  last layer, so the right answer describes the wrong model.
- **Ch 7** [VERIFIED] The BPE cell prints `'lowest' is now: ['lowe', 'st</w>']`
  and the text says "Nobody wrote down `low` or the `-est` ending. The counting
  found them." It found `lowe` and `st</w>`. Saying so is more interesting —
  BPE's merges are greedy and don't respect morphemes.
- **Ch 7** The chapter's reference cell counts pairs *unweighted*; Exercise 4's
  success message calls unweighted counting "the classic bug in a first BPE
  implementation." One comment would resolve it.
- **Ch 7** No `encode()` / `decode()` anywhere, so the two most-quoted claims
  (unseen words shatter into characters; a leading space changes the tokens) are
  unverifiable from the page. And no cell ever produces a token *id*, in the
  chapter whose thesis is "text becomes integers".
- **Ch 8** [VERIFIED] The prose says "Cat and dog both sit near `sat`, `drinks`,
  `the`" and the next line of code is
  `vocab = sorted(set(tokens) - {"the", "a", ".", "on"})` — `the` isn't in the
  matrix. Also `cat` co-occurs with `rugs` because the ±3 window crosses the `.`
  sentence boundary.
- **Ch 8** [VERIFIED] The analogy demo can't fail: `king − man + woman` is
  *literally* the `queen` vector (cosine exactly 1.000), the vectors are an
  orthogonal hand-built basis, and `man` is the zero vector whose cosine only
  avoids `nan` via an uncommented `+ 1e-9`. The "honest caveat" box is about
  word2vec, not about this cell.
- **Ch 8** The PPMI cell redefines `C` as a hand-written 3×3, discarding the
  co-occurrence matrix computed above it, and the "reduce" (PCA) step has no code
  at all — so the "exact pipeline — count, reweight, reduce" is true of the
  widget and false of the code.
- **Ch 9** [VERIFIED] `distribution("helicopter")` returns `{}` — a "probability
  distribution" summing to 0, silently, because of a `defaultdict`. That is the
  chapter's own thesis happening invisibly; one `print` would make the argument.
- **Ch 9** [VERIFIED] `softmax(logits, temperature=0)` returns `[nan nan nan nan]`
  with no warning. Temperature is introduced, never varied, and deferred to
  chapter 15, which doesn't exist.
- **Ch 9** The subtitle is "From counting n-grams to **a neural language model**"
  and there is no neural language model. Every ingredient exists by this point.
- **Ch 10** "Multi-head" is never defined — the word "head" appears once, inside
  a panel. `W_O` is listed in the panel as one of the four parameter matrices and
  appears in no formula, diagram, or line of code.
- **Ch 1** "What you need to know already: Nothing." Chapter 2 opens with
  `np.linalg.norm` and nested comprehensions; chapter 6 hands you closures, a
  `set` of parents, and a recursive topological sort. Saying "nothing" makes
  anyone who struggles think the problem is them.
- **Across chapters 4, 5 and 10**, several key arguments are delivered only
  through widgets ("press randomise twenty times and count how many look right"
  is the *thesis* of chapter 4). Each is 5–10 lines of NumPy away from being a
  printed number that survives being read rather than clicked.

---

## Pacing, chapter by chapter

| Ch | Verdict |
|---|---|
| 01 | Right — short, does one job |
| 02 | Right, slightly slow if you know linear algebra |
| 03 | Slow on code, and skips the XOR-impossibility demo it promises |
| 04 | Slow in the first half; batching and init pushed into a panel |
| 05 | Excellent until the last cell, which is a cliff |
| 06 | Best-structured chapter; one wall at the 60-line class |
| 07 | Right — most complete-feeling chapter |
| 08 | Slow on counting, far too fast on "how it appears in a model" |
| 09 | Right until it stops one cell short of its own subtitle |
| 10 | Right, then ends abruptly with nowhere to go |

The consistent pattern: **the conceptual material is paced well and the
implementation material is either rushed into a collapsed panel or skipped.**
Which is exactly backwards for a course called "LLMs from Scratch".
