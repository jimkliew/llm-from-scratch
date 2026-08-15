# 04 — Networks and the forward pass

Contains one **certain, verifiable error**: the chapter describes the initialisation its own
figure uses, and describes it wrongly by a factor of 3 in variance.

## Errors

### E1 — He initialisation: the stated variance is 3× the actual one. **CERTAIN.**

> "The randomise button uses He initialisation: weights drawn with variance
> 2/n_{\text{in}}."

The code the button runs is `src/viz/network.js:55-59`:

```js
const scale = Math.sqrt(2 / fanIn);
...
row.push((rnd() * 2 - 1) * scale);
```

`rnd()` is `mulberry32`, uniform on [0,1), so `rnd()*2 − 1` is **uniform on (−1, 1)**, whose
variance is 1/3 — not 1. The resulting weight variance is therefore

    Var(w) = (1/3) · (2 / n_in) = 2 / (3 n_in),

**one third** of the claimed value, and one third of He's prescription. Verified empirically:

    empirical var = 0.08335   |   2/fanIn = 0.25   |   ratio = 2.9993   (n_in = 8, 2×10⁶ draws)

He et al. (2015) specify w ~ N(0, 2/n_in). Two possible corrections:
- fix the prose: "weights drawn uniformly with variance 2/(3 n_in) — the same order as He
  initialisation but not the same constant"; or
- fix the code: multiply by `Math.sqrt(6 / fanIn)`, which is the correct uniform-variant scale
  (U(−a, a) has variance a²/3, so a = √(6/n_in) gives variance 2/n_in).

The second is one character-class of change and makes the sentence true.

This matters for the chapter's own argument. The paragraph's point is that "without the
correction, activations shrink geometrically with depth". Being 3× low *is* an uncorrected
shrinkage of 1/3 per layer in variance — the figure is demonstrating the failure mode the text
says it is avoiding.

## Imprecision

- > "This is why GPUs matter … this exact operation — multiply a big matrix by a vector — is
  > what graphics hardware was already built to do"

  Matrix–**vector** products are memory-bandwidth bound and are the *worst* case for GPU
  utilisation — arithmetic intensity is O(1) flops per byte. The reason GPUs win at training is
  matrix–**matrix** products over a batch, where intensity scales with the batch/tile dimension
  and the tensor cores are saturated. This is not a nitpick: it is the reason training is
  batched at all, and the reason autoregressive *decoding* (which really is matrix–vector) is
  memory-bound and slow. Stating it as "matrix by a vector" gets the punchline of the inference
  chapter backwards before the reader arrives at it.

- > "Each hidden ReLU unit adds one fold, so more units means a boundary that can bend more."
  > and "The boundary gains corners — one per hidden ReLU unit"

  Each unit adds one fold *hyperplane*, but the decision boundary is a level set that may cross
  a given fold line more than once, so the number of corners on the boundary is not bounded by
  one per unit. The chapter's own Under-the-hood gives the right count — the arrangement bound
  Σ_{i=0}^{d} C(n,i), which in d=2 is 1 + n + n(n−1)/2, quadratic in n — and the prose above it
  says something linear. Make them agree.

- > "With 0 hidden neurons that line is always straight."

  True, but exercise 1's answer says the network "computes W·x + b and then squashes it".
  The main text's own `forward` has **no** squash on the output layer, and the Under-the-hood
  explicitly says "Why no activation on the last layer". The exercise contradicts the chapter.
  (The boundary is straight either way, because a monotone squash preserves the level set — but
  that is the reason, and it is not the reason given.)

- > "the universal approximation theorem says they can [represent these functions]"

  UAT gives *approximation* in the uniform norm, not representation. A shallow ReLU network with
  n units genuinely **cannot** represent, exactly, a piecewise-linear function with more regions
  than its arrangement permits. The distinction is the whole content of the region-counting
  argument the paragraph is making, so collapsing it here undercuts the point.

- > "The count grows roughly like n^{d(L−1)}"

  Montúfar et al.'s lower bound is (∏_{i=1}^{L−1} ⌊n_i/d⌋^d)·Σ_{j=0}^{d} C(n_L, j), i.e.
  ~(n/d)^{d(L−1)}·n^d. Dropping the 1/d and the trailing n^d is fine for a course, but note it
  is a **lower** bound on the maximal number of regions for a particular construction — not a
  statement about typical trained networks, which have far fewer active regions (Hanin & Rolnick,
  2019, found the count is roughly linear in depth in practice). The chapter presents the bound
  as "the honest version of 'depth is powerful'" — the genuinely honest version includes that
  trained networks do not realise it.

## Overclaiming

- > "and that is, in miniature, the entire reason depth works."

  About the XOR construction. It is *a* reason, and the chapter's own Under-the-hood offers a
  different and better one (region counting). "The entire reason" is not supportable.

- > "Almost every one of these is bad … That ratio is the actual problem in machine learning."

  The framing is good but "the actual problem" is oversold: the reason random search fails is
  not only that good regions are rare, it is that the volume argument gets exponentially worse
  with parameter count, which is the thing worth saying.

## Derivation gaps

- The Zaslavsky bound Σ_{i=0}^{d} C(n,i) appears with no justification and no name. Naming it
  (Zaslavsky, 1975 — the number of regions of an arrangement of n hyperplanes in R^d) would
  cost six words and lets the reader look it up. As stated it looks like it was pulled from air.
- "the regions compose: each layer folds the space that the previous layer already folded" is
  the crux of the depth argument and is asserted in one sentence. The folding picture
  (each layer maps many regions onto the same output region, so the next layer's folds are
  replicated) is drawable and is the whole content of Montúfar et al.
- The claim that zero-initialisation gives permanent symmetry is asserted. The one-line argument
  (if two rows of W₁ are equal and both biases are equal, their forward values are equal, so
  their incoming gradients are equal, so they stay equal by induction on steps) is exactly the
  reader's level and would be worth showing.

## Citation check

| Claim | Verdict |
|---|---|
| "(Montúfar et al., 2014)" for regions ~n^{d(L−1)} | **Correct paper, correct order of magnitude.** *On the Number of Linear Regions of Deep Neural Networks*, NIPS 2014. It is a lower bound on the maximum, which the text does not say. |
| "He initialisation: weights drawn with variance 2/n_in" | The **description of He (2015) is right**; the **description of this course's code is wrong** — see E1. |
| Σ_{i=0}^{d} C(n,i) region bound | Correct (Zaslavsky). Uncited. |

## What was genuinely well done

- The XOR weights are correct and, more than that, *interpretable*: h₀ counts the active inputs,
  h₁ fires only when both are on, and the output subtracts h₁ twice. I checked all four rows;
  they are right. Building the reader's first non-trivial construction out of two units whose
  roles can be read off is much better than a learned solution.
- "Why no activation on the last layer", and specifically the point that the final non-linearity
  "belongs to the loss function instead", is correct, important, and almost always skipped.
  It sets up chapter 6's p − y result properly.
- Making the reader press *randomise* twenty times and count the successes is the right way to
  motivate optimisation, and it makes a quantitative point rather than a rhetorical one.
- The exercise "W of shape (6,3), input length 3" checks the one thing beginners actually get
  wrong.

## Terminology

- **Convention clash, unflagged.** This chapter uses the column convention `z = W @ x + b`, with
  W of shape (out, in). Chapter 5's XOR training cell uses the row convention `h = X @ W1 + b1`
  with W1 of shape (in, out); so does chapter 10 (`Q = X @ W_q`). Nothing in the text notes the
  switch. This is the single most common source of shape bugs for someone writing their own
  code, and the course changes convention silently between consecutive chapters.
- "the forward pass" is introduced as "the complete act of turning an input into a prediction",
  which is right, but the term is then used in chapter 6 to mean "the value-computing half of
  one training step". Same word, two scopes.
