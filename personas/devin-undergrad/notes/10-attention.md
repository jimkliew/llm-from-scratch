# 10 — Attention

The chapter I came for. The explanation is the best I've read; the code is a toy
that breaks on the first thing you'd do with it for real, and two of the
chapter's own numerical demos don't show what the prose says they show.

## Claims I verified

### VERIFIED EXACTLY — every prose claim about the interactive figure

I couldn't run the widget, so I reconstructed it from `src/viz/attention.js`
(the 8-dim hand-written vectors) and ran attention on "the cat chased the mouse"
with identity projections and ÷√8 scaling:

```
tokens: ['the', 'cat', 'chased', 'the', 'mouse']
[[0.393 0.071 0.071 0.393 0.071]
 [0.047 0.448 0.047 0.047 0.412]
 [0.024 0.024 0.904 0.024 0.024]
 [0.393 0.071 0.071 0.393 0.071]
 [0.05  0.442 0.05  0.05  0.408]]
```

Against the text:

| claim | actual |
|---|---|
| "cat puts about 45% of its attention on itself" | **44.8%** |
| "and 41% on mouse" | **41.2%** |
| "chased ... keeps 90% on itself" | **90.4%** |
| "The two `the`s find each other" | 39.3% each, on themselves and on each other |

Every number checks out to the digit. That is unusually careful and I want it on
record — most courses round numbers into vibes.

### VERIFIED MISMATCH — "Dividing by √d_k restores unit variance"

The √d cell prints:

```
d_k=    4   raw scores spread:   0.64   scaled:  0.32
d_k=   64   raw scores spread:   7.30   scaled:  0.91
d_k= 1024   raw scores spread:  46.28   scaled:  1.45
```

The text under it:

> "The dot product of two random d-dimensional vectors has variance d, so its
> typical magnitude grows like √d... **Dividing by √d_k restores unit
> variance.**"

Scaled std comes out as **0.32, 0.91, 1.45**. That is not "unit variance" — it's
a factor of 4.5 spread across the three rows, and the first row is three times
too small. The theory is right; the demo doesn't support it, because the cell
draws **one** query vector and **six** keys, so `raw.std()` is a sample standard
deviation from six points. Six samples of a unit-variance quantity routinely
give 0.3 or 1.5.

This matters because the whole point of the cell is "watch what happens to the
variance". A reader who checks the numbers against the claim finds they
disagree, and there is no note explaining the sampling noise. Fix: use 512 keys
instead of 6 (one character change to `(6, d_k)`) and the three scaled values
land near 1.00 as claimed. I'd also print the raw/√d ratio so the √d growth is
visible directly.

### VERIFIED OVERSTATEMENT — "one token takes essentially everything and the
others get ~0"

Same cell:

```
softmax of large scores : [9.793e-01 1.790e-02 2.400e-03 3.000e-04]
softmax after scaling   : [0.4087 0.2479 0.1931 0.1504]
```

with the text:

> "Unscaled, one token takes essentially everything and the others get ~0. A
> weight of ~0 means a gradient of ~0, so the model stops learning."

0.979 / 0.018 / 0.0024 / 0.00033. The largest is 98%, which is fair. But the
second-place token gets **1.8%**, which is not "~0" in any sense that kills a
gradient — and this is with hardcoded logits `[12, 8, 6, 4]`, not with the
`d_k=1024` scores the cell just generated (spread 46). Using the *actual*
`d_k=1024` scores would produce a genuinely degenerate softmax and would make
the argument honestly instead of rhetorically. Right now the demo is a separate
hand-picked array that doesn't connect to the experiment above it.

### VERIFIED WEAK — the main attention demo doesn't show what the prose says

```
attention weights (rows = who is asking):
[[0.33 0.31 0.18 0.18]
 [0.31 0.3  0.2  0.2 ]
 [0.18 0.19 0.32 0.3 ]
 [0.19 0.2  0.31 0.3 ]]
```

> "Token 0 puts **most** of its weight on itself and token 1 — the similar one."

Token 0's row is `[0.326, 0.308, 0.183, 0.183]`. "Most of its weight on itself"
is 32.6% — barely above uniform (25%), and only 1.8 points above the token it's
supposedly distinguishing itself from. The pairing is real (0.63 on the similar
pair vs 0.37 on the dissimilar pair) but the matrix is close to flat, and the
demo reads as "attention doesn't do much."

The cause is that `d_k = 3` and the vectors are near-unit, so the raw score
range is ~1.0 and dividing by √3 flattens it further. The figure's hand-built
8-dim vectors (magnitudes ~2.4) produce the crisp 45/41/7/7 rows quoted above.
Scaling this cell's `X` up by ~2.5× would give the same clean separation and
match the prose. As it stands the chapter's *only runnable* attention example is
its least convincing one.

### VERIFIED — causal masking works

```
[[1.    0.    0.    0.   ]
 [0.512 0.488 0.    0.   ]
 [0.26  0.276 0.464 0.   ]
 [0.187 0.197 0.315 0.301]]
```

Rows still sum to 1. Correct. The `np.where(mask, -np.inf, scores)` with the
max-subtracting softmax handles `-inf` cleanly.

### VERIFIED — the projections cell

```
X: (5, 8)  Q: (5, 4)  K: (5, 4)  V: (5, 4)
```

Runs, shapes are right. It's a shape demo and nothing more — no attention is
computed with the projected values, so "Q and K decide WHERE attention goes, V
decides WHAT gets carried there" is printed rather than shown. Two extra lines
(`attention(Q, K, V)` and print the weights, then swap `W_v` for a different
random matrix and show the weights are *unchanged* while the output moves) would
demonstrate the separation instead of asserting it. That's the chapter's
"clever part, and it is easy to skim past" — its own words — and it's the one
part with no evidence.

### VERIFIED BREAKAGE — `attention()` cannot batch

The chapter presents this as finished:

> "That is chapter 1's preview, complete and running. Six lines."

I tried the first thing anyone does with a working attention function — feed it
a batch:

```
*** does attention() handle a BATCH (B,n,d)? real models always batch.
   FAILS: ValueError matmul: Input operand 1 has a mismatch in its core dimension 0,
          with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 5 is different from 4)
```

`Q @ K.T` is the problem: for a 3-D array `K` of shape `(B, n, d)`, `.T`
reverses **all** axes giving `(d, n, B)`, which is not the transpose you want.
The correct form is `K.swapaxes(-1, -2)` or `K.mT`, and it is exactly as short.

I also checked `np.triu(np.ones_like(scores), k=1)` — that also silently does
the wrong thing on a batched score tensor.

This is my core complaint about the chapter, and it's a Devin-shaped one: I
understand attention now, and I still cannot write the attention in a real
model, because the sample is written in a form that is wrong the moment there is
more than one sequence — and nothing says so. Every transformer processes
`(batch, heads, seq, d_k)`. Writing `K.swapaxes(-1,-2)` and `np.triu(...)` on
the last two axes costs the same number of characters and would generalise. If
the course's stated goal is that I "train a real transformer", the attention
function it hands me is a dead end and the chapter presents it as the
destination.

(To be fair: `d_v ≠ d_k` **does** work — I passed `V` of shape `(5,7)` and got
`(5,7)` out. Good.)

## Explanation-to-code gaps

- **Multi-head is not mentioned.** Not "deferred to chapter 11" — the words
  "multi-head" and "head" appear only once, inside the panel ("the interpretable
  heads people find in trained models"), with no definition. Single-head
  attention is not a thing anyone builds. The README shows `multi-head` as the
  next chapter and it's `NOT YET WRITTEN`, so as the course currently stands,
  attention ends here.
- **The output projection `W_O` is missing.** The panel says "Every learned
  parameter lives in `W_Q`, `W_K`, `W_V` and the output projection" — that's the
  only mention of `W_O` anywhere, and it isn't in the formula, the code, or the
  diagram. So the parameter list I'm given is incomplete relative to the panel
  in the same chapter.
- **How do gradients flow through this?** Chapter 6 gave me a scalar autodiff
  engine. Attention is `softmax(QKᵀ/√d)V` on matrices. I have no route from one
  to the other. The chapter never claims to give one, but the course's promise
  ("train a real transformer") requires it and nothing has moved toward it in
  five chapters.
- **The causal mask is built as `-inf` here and as an additive `causal_mask` in
  chapter 1.** Two forms, no reconciliation. Also worth a line: an all-masked
  row produces `nan`, which is a real bug people hit with padding masks.

## Hand-waving

- **"a verb can advertise 'I need a subject' while passing along tense
  information."** Lovely sentence, no evidence, and the chapter's own vectors
  make it checkable — `chased` has `verb` and `past` components. Run it.
- **"the interpretable heads people find in trained models — one tracking
  syntax, another matching quotation marks — emerge from next-token prediction
  alone."** True, and important, and completely unsourced in a chapter that
  otherwise links three papers. (Olsson et al. on induction heads is the obvious
  cite.)
- **"Nothing is fixed in advance. Relevance is computed fresh, from the content,
  every time."** Good line, but with `W_Q`/`W_K` learned and frozen at inference,
  quite a lot *is* fixed in advance. The chapter means "the *pattern* is
  content-dependent", which is a weaker and truer claim.
- **The scaling justification is delivered twice — once correctly (chapter 2's
  panel: variance `d`, softmax saturation, vanishing gradients) and once loosely
  here.** The chapter-2 version is better. Cross-reference it.

## Missing pieces

To build a transformer I'd still need, and this chapter is the natural place for
at least the first two:

- **Multi-head** (splitting `d_model` into `h` heads, concat, `W_O`).
- **Batching / the real tensor shapes.**
- **Positional information.** The panel flags it well ("Attention is
  permutation-invariant... 'dog bites man' and 'man bites dog' are, to this
  operation, the same set of vectors") and points at chapter 12, which doesn't
  exist. This is a *severe* gap — the chapter correctly tells me the thing I
  just learned cannot distinguish word orders, and then the course ends.
- **KV caching.** Not needed to understand attention; absolutely needed to run
  one. Not mentioned.
- **Where attention sits in a block** — residual, layernorm, the MLP. Chapter 13
  (`NOT YET WRITTEN`).

## What was genuinely good

**This is the clearest explanation of attention I have read, and I have read
several.** Specifically:

The dictionary framing:

> "Think about an ordinary dictionary. You have a query ('cat'), it is compared
> against the keys, and on an exact match you get back a value. Miss by one
> letter and you get nothing. Attention is the same three parts, made soft."

Q/K/V is the part everyone fumbles, and this makes the three roles obviously
distinct before any maths appears. Then the one-line glosses — "I'm a verb —
where's my subject?" / "I'm a noun, I'm animate." — make them stick.

The separation argument:

> "Because they are separate, a token can be easy to find for one reason and
> contribute something entirely different."

That is the actual reason for three matrices and nobody else says it this
clearly.

The causal-mask justification is *two* reasons, both correct, and the second one
is the one nobody mentions:

> "The mask also buys enormous efficiency: with it, a single forward pass over a
> sequence produces a valid prediction at every position at once, so one pass
> yields hundreds of training signals rather than one."

I did not know that and it explains something I'd wondered about (why training
is so much more efficient than it looks).

The panel is outstanding:

- "That second property is what actually mattered commercially: it turned a
  sequential problem into a matrix multiply, which is exactly what GPUs do. The
  architecture didn't just work better; **it could consume hardware that already
  existed.**" — that's the real history, told in one clause.
- Attention sinks: "Because weights are forced to sum to 1, attention cannot
  decide that nothing is relevant — it must distribute its full budget
  somewhere." That's a mechanism-level insight I'd only seen in papers.
- "Attention itself has none [no parameters]... Attention is a mechanism for
  routing information; the model learns what to route, not how to route." Good
  closing thought.

And the payoff on chapter 1's promise is real: I opened chapter 1, saw six lines
I couldn't read, and by the end of chapter 10 every symbol was something I'd
watched happen. That structural promise was kept.

## The exercises

**Ex 1 (why three projections).** Answer b. Tests the chapter's key idea. Good.

**Ex 2 (why no causal mask is bad).** Answer b. Good, and (a) "Zero loss means
it has learned perfectly" is an excellent distractor.

**Ex 3 (predict, shape of the attention weight matrix).** 512 × 512. The
question deliberately supplies `d_model = 768` and `d_k = 64` as red herrings,
which is the right instinct — the answer depends on neither. Good question.

**Ex 4 (code, implement `attention`).** I ran the real checker against three
implementations:

```
  PASS  correct
  fail  mask after softmax:  with a causal mask, token 0 can only attend to itself
  fail  divide by d_k:       scaled scores do not match the expected result
```

**This is the best-designed code exercise in the course.** Four properties, each
targeting a distinct real bug:

1. shape,
2. `not np.allclose(out, unscaled)` — catches forgetting the scaling entirely,
3. `np.allclose(out, softmax(Q@K.T/np.sqrt(8))@V)` — catches getting the scaling
   *wrong* (I tried `/d_k` instead of `/√d_k`; caught),
4. the leak test — modify `V[3]`, assert rows 0–2 are unchanged.

Property 4 is the one that matters, and the success message says so and says why:
"a mask applied in the wrong place (after the softmax instead of before, say)
passes the shape checks and silently fails that one." I verified that exact
claim by implementing the post-softmax mask, and it fails — though it fails on
assertion 3 (`c[0]` vs `V[0]`) rather than on the leak test itself, since
zeroing after softmax also breaks row normalisation. Either way it's caught.

**Prompt information: sufficient.** "scores -> (mask) -> softmax -> weighted sum
of V" in the starter comment is the right amount of scaffold — it gives the
shape of the solution without the solution.

**Difficulty: right — the hardest and best exercise here**, about fifteen
minutes, and the `np.triu` mask is a genuine "how do I express this" step rather
than a transcription.

One gap consistent with the chapter: nothing in the exercise checks batching, so
the solution I'm graded on is the same 2-D-only function I complained about
above.

## Pacing

Right through the explanation, and then it stops abruptly. The chapter ends on
"These matrices are ordinary parameters... Nobody designs them" and there is
nowhere to go — no multi-head, no position, no block, no training. For a reader
whose goal is to build one, chapter 10 is the moment the course goes from
"building toward something" to "stopping".
