# 04 — Networks and the forward pass

## Claims I verified

### VERIFIED — the layer cell

```
shapes : (3, 2) @ (2,) -> (3,)
z      : [ 1.5   0.5  -1.45]
hidden : [1.5 0.5 0. ]
```

Good cell. Printing `W.shape, "@", x.shape, "->", z.shape` is the single most
useful line of teaching code in the chapter — shape errors are 80% of what goes
wrong when you actually write this stuff, and this is the only place in ten
chapters that treats shapes as a first-class thing worth printing. Also the
third neuron's output is clamped to 0 by the ReLU, so unlike chapter 3 the
activation visibly *does* something. That's the right instinct; chapter 3
should copy it.

The invited change (add a fourth row to `W` and a fourth number to `b`) works:
`z4: [1.5 0.5 -1.45 0.2]`.

### VERIFIED — but the two XOR cells are the same cell twice

The "forward pass" cell:

```
(0, 0) -> [0.]
(0, 1) -> [1.]
(1, 0) -> [1.]
(1, 1) -> [0.]
```

Those numbers are XOR. The very next section is headed "**XOR, solved by hand**"
and presented as paying off a promise —

> "Here is the promise from chapter 3, paid off."

— using **the same `W1`, `b1`, `W2`, `b2`, to the digit**. I checked: the
`params` tuple in the forward-pass cell and the four matrices in the XOR cell
are identical. So the chapter accidentally spoils its own reveal one screen
early, and then acts surprised. Either use throwaway weights in the forward-pass
cell, or lean into it — "notice those outputs? that's XOR. Here's why" — which
would actually be better teaching.

The XOR trace itself is correct and the `h0`/`h1` columns are genuinely
illuminating:

```
 x0 x1 |   h0   h1 | out
  0  0 |  0.0  0.0 |  0.0
  0  1 |  1.0  0.0 |  1.0
  1  0 |  1.0  0.0 |  1.0
  1  1 |  2.0  1.0 |  0.0
```

### VERIFIED — Ex 2's answer

`np.zeros((6,3)) @ np.zeros(3)` → shape `(6,)`. Answer is 6.

## Explanation-to-code gaps

**Still no batching, and this is the chapter where it should appear.** Every
cell computes `W @ x` for a single vector `x`. Every real forward pass computes
`X @ W.T` (or `W @ X.T`) for a batch of hundreds. The chapter says

> "This is why GPUs matter. Not because neural networks are conceptually hard,
> but because this exact operation — multiply a big matrix by a vector — is what
> graphics hardware was already built to do, thousands of times in parallel."

but a matrix times a *vector* is memory-bandwidth-bound and is exactly what GPUs
are **not** especially good at. What GPUs are good at is matrix times *matrix* —
which is what you get when you batch. So the chapter gives me the wrong
operation and then attributes the whole hardware story to it. This is the
paragraph I'd most want rewritten in the chapter, because it is the one that
made me think I understood something I didn't.

Chapter 5 then trains on `X` of shape `(4, 2)` with `X @ W1` — batched, matrices
on the *right*, transposed relative to everything in chapter 4 — with no comment
at all. I had to sit and work out why `W @ x` became `X @ W1`. That transition
deserves a paragraph.

**"A hundred-billion-parameter model is this, with bigger matrices and more of
them."** No it isn't, quite — it is this plus attention, plus normalisation,
plus residuals, plus positional information. The chapter is allowed to simplify,
but this sentence is stated as an identity and a reader will carry it forward.

## Hand-waving

**The decision-boundary figure is the load-bearing pedagogy and I can't run it.**
Three of the chapter's main arguments are delivered entirely through a widget:

> "The thing to do here is set hidden neurons to 0 and press randomise a few
> times. With no hidden layer you get a straight line, every time, forever."

> "The boundary gains corners — one per hidden ReLU unit, each contributing a
> fold in the plane."

> "Press randomise twenty times and count how many look right. That ratio is the
> actual problem in machine learning."

That last one is the chapter's *thesis* — it is what motivates chapters 5 and 6
— and it is delivered as an instruction to press a button and eyeball a ratio.
There is no code cell in this chapter that computes an accuracy number. It would
be about eight lines to randomise 200 networks over the rings dataset and print
"best accuracy 71%, mean 54%, fraction above 90%: 0/200". That is the same
lesson, as a *number*, and it would survive being read rather than clicked.

**"one per hidden ReLU unit, each contributing a fold"** — this is stated twice
and it is not right. A hidden unit contributes a *hyperplane* along which the
function is non-differentiable; whether that shows up as a visible fold in the
decision boundary depends on the output weights. The panel gets this right
(`Σᵢ₌₀ᵈ C(n,i)` regions), the body text doesn't.

## Missing pieces

- **Initialisation is in the appendix only.** "The randomise button uses He
  initialisation: weights drawn with variance 2/n_in." This is the first mention
  anywhere that weights are drawn from a distribution at all, and it's inside a
  collapsed panel in chapter 4. Chapter 5's training cell then uses
  `rng.normal(0, 1, (2,4))` — which is *not* He init — with no comment. To build
  this for real I need to know: what distribution, what scale, why it matters.
  The panel says it beautifully and then hides it.
- **How do I choose the number of layers or units?** Not addressed, not even
  flagged as an open question.
- **Bias shapes.** `b` is `(3,)` and broadcasts against `W @ x` of shape `(3,)`.
  With a batch it broadcasts differently. Broadcasting is never explained and it
  is where I will lose an afternoon.

## What was genuinely good

The Under-the-hood section on depth vs width is the strongest technical writing
in the course so far:

> "This is the honest version of 'depth is powerful'. It is not that shallow
> networks can't represent these functions — the universal approximation theorem
> says they can. It is that they need absurdly many units to do it, while depth
> gets there with a manageable count."

That is exactly the distinction that every pop-science treatment fumbles, with a
citation (Montúfar et al. 2014) so I can go check. Same for the explanation of
why there's no activation on the last layer, and why zero-init breaks symmetry.
If the body text were as careful as these panels the course would be excellent.

The `h0`/`h1` middle-columns trace in the XOR cell is also great — "two crude
detectors, combined, produce something neither could express alone" is the whole
idea of depth in one sentence, and the printout backs it up.

## The exercises

**Ex 1 (why 0 hidden neurons ⇒ straight line).** Answer b. But option b says the
network "computes W·x + b and then squashes it" — with 0 hidden neurons and no
output activation there *is* no squash, per the chapter's own "no bend on the
last one". The correct answer contains a factual error about the model it
describes. Should read "computes W·x + b, which can only ever be a straight
boundary".

**Ex 2 (shapes).** `(6,3) @ (3,)` → 6. Verified. Good, quick, exactly the right
kind of check.

**Ex 3 (code, `forward(x, layers)` for any depth).** I ran the real checker
against three different implementations. **Two of them should have failed and
didn't.**

**Hole 1 — a hardcoded two-layer implementation passes.** The prompt says
"a network of *any* depth". I submitted:

```python
def forward(x, layers):
    (W1,b1),(W2,b2) = layers[0], layers[1]
    return W2 @ np.maximum(0, W1 @ x + b1) + b2
```

Result: **PASS**. The depth assertion is
`assert forward(np.array([1.0, 0.0]), deep) is not None` — it only checks
non-`None`, and my hardcoded version happily ignores `deep[1]` and returns a
number. The one thing the exercise is *about* is unverified.

**Hole 2 — applying ReLU to the last layer also passes.** The prompt's emphasis
is "Apply ReLU after every layer **except the last one**", and the starter
comment repeats it. I submitted the misreading:

```python
def forward(x, layers):
    a = x
    for W,b in layers:
        a = np.maximum(0, W @ a + b)
    return a
```

Result: **PASS**. Every expected output of this XOR network is 0.0 or 1.0 —
non-negative — so ReLU on the output is a no-op on all four test cases. The
exercise cannot distinguish the right answer from the specific wrong answer it
is warning against.

Both holes are fixed by one extra assertion with a network whose correct output
is negative, and one whose correct output changes with depth. E.g. append
`(np.array([[-1.0]]), np.array([0.0]))` and assert the result is `-1.0`; a
final ReLU gives `0.0` and a hardcoded 2-layer version gives the wrong shape.

**Prompt information: sufficient.** **Failure messages: good where they fire**
(`XOR(1,1) should be 0.0, your network gave ...` is exactly right).
**Difficulty: right** for the intended solution — but as graded, the exercise is
much easier than it looks, because two wrong answers score full marks.

## Pacing

Slightly too slow in the first half (three cells to say "a layer is a matrix"),
and then it skips the two things I most needed — batching and initialisation —
into a collapsed panel. Net: the wrong things are slow.
