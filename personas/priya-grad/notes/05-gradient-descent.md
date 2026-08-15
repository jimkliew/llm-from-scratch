# 05 — Loss and gradient descent

Two certain errors, one of them in a claim the reader is explicitly told to go and verify by
running the cell — which they cannot, because it is false.

## Errors

### E1 — "The loss goes to infinity in about twenty steps." **CERTAIN — false, and the reader is told to check it.**

> "Run it, then set lr = 1.1 and run it again. The loss goes to infinity in about twenty steps.
> This is not a rare edge case; it is the single most common way a training run dies."

The cell is `L(w) = (w−1.5)² + 0.4`, `grad = 2(w−1.5)`, `w₀ = −2.5`, 40 steps. With η = 1.1 the
error e = w − 1.5 obeys e ← (1 − 2η)e = −1.2·e, so |e| grows by 1.2× per step. Verified:

| step | loss at η = 1.1 |
|---|---|
| 20 | 2.352 × 10⁴ |
| 39 | 2.400 × 10⁷ |

and `np.any(np.isinf(history))` is **False**. Reaching float64 overflow needs **1887 steps**;
the loop only runs 40. The reader who does what they are told sees a large number and a plot,
not `inf`, and concludes either that they mistyped or that the text is unreliable.

Corrections, any of which work:
- "the loss grows by 44% every step — ten-thousandfold in twenty steps, and without bound";
- raise the step count to ~2000 if `inf` is the desired drama;
- use η = 2.0 on a steeper loss so overflow arrives inside 40 steps.

Note that the neighbouring claims are all **correct** and I verified them: η = 0.9 converges
with oscillation (final w = 1.49947), η = 1.0 gives an exact non-decaying 2-cycle
(w alternates −2.5 ↔ 5.5 forever, loss stuck at 16.4), η = 0.01 is stable and slow. The
threshold claim "precisely 1" in the Under-the-hood is exactly right. It is only the word
"infinity" and the number "twenty" that are wrong.

### E2 — the XOR backward pass is exactly half the gradient of the loss the chapter states. **CERTAIN.**

> `losses.append(float(np.mean((pred - Y) ** 2)))`
> `d_pred = (pred - Y) * pred * (1 - pred) / len(X)`
> `# backward (chapter 6 derives every one of these lines)`

For L = (1/n)Σ(p − y)², ∂L/∂p = **2**(p − y)/n. The 2 is missing. Verified against central
differences on the untrained network:

| | true ∂L/∂W2 | code's `d_W2` | ratio |
|---|---|---|---|
| W2[0] | −0.00917468 | −0.00458734 | 2.0000 |
| W2[1] | −0.02116414 | −0.01058207 | 2.0000 |
| W2[2] | −0.10693199 | −0.05346599 | 2.0000 |
| W2[3] | −0.05657761 | −0.02828880 | 2.0000 |

Training still works (the factor is absorbed into η, giving an effective learning rate of 0.25
rather than 0.5) and the cell converges — final loss 8.1 × 10⁻⁴, predictions
[0.045, 0.978, 0.978, 0.018]. So this is not a bug in behaviour. It is a bug in the **claim**:
the comment says chapter 6 derives every one of these lines, and chapter 6 derives
`de = dL * (2 * e)` — with the 2. A reader who does the derivation and compares will find a
discrepancy and will not be able to tell whether they are wrong or the course is.

Fix: either write `2 * (pred - Y) * pred * (1 - pred) / len(X)`, or state explicitly
"the factor of 2 is dropped and folded into the learning rate" — which is a genuinely useful
thing to know, and would be an honest use of the moment.

## Imprecision

- > "gradient descent provably converges for any η < 2/L, and fastest near η = 1/L"

  The convergence half is standard (convex + L-smooth ⇒ f(w_k) − f* = O(1/k) for η ≤ 1/L, and
  the iterates still converge for η < 2/L). "Fastest near η = 1/L" is true for an **isotropic**
  quadratic; for an L-smooth, μ-strongly-convex objective the optimal fixed step is
  η* = 2/(L + μ), giving rate ((κ−1)/(κ+1))². With the chapter's own valley (curvatures 0.12 and
  4.4) that is 2/4.52 = 0.442, not 1/4.4 = 0.227 — a factor of two apart, on the chapter's own
  example. Missing hypothesis: strong convexity, and the statement is only exact for quadratics.

- > "Beyond 2/L each step overshoots by more than it gained and the iterates diverge geometrically."

  True for quadratics. For a general convex L-smooth function it is not guaranteed — the
  standard counterexample being a function whose curvature is L only in a small region the
  iterates leave. Say "for a quadratic" and the statement becomes exact and provable in one line.

- > "the number of steps scales with that ratio"

  Correct for strongly convex quadratics (k = O(κ log 1/ε)). Should say what "scales with"
  means — linearly, up to a log factor in the target accuracy.

- > "Adam adds per-parameter scaling: it divides each coordinate's step by a running estimate of
  > that coordinate's gradient magnitude"

  It divides by √(running mean of the **squared** gradient) — an RMS, not a mean magnitude. Not
  the same statistic, and the difference is why Adam is scale-invariant per coordinate. Also
  omitted: the bias correction, which is the actual novelty over RMSProp and is the reason the
  first few hundred steps behave.

- > "so rarely-updated parameters take proportionally larger steps"

  This is Adagrad's motivation more than Adam's; Adam's exponential moving average forgets, so
  the "rarely updated" framing does not carry over cleanly.

- > "real training uses a random minibatch … as an unbiased estimate of the true gradient"

  Unbiased **if sampled with replacement** (or if the epoch is treated as a whole). The
  shuffle-then-partition scheme everyone actually uses gives without-replacement sampling,
  for which individual minibatch gradients are not independent and the standard SGD analysis
  needs modifying. Small point, but the chapter says "unbiased" as if it were free.

- The four surfaces: "Saddle — flat in the middle, so the gradient nearly vanishes". The surface
  is f = 0.4x² − 0.4y² + 0.05y⁴, Hessian at the origin diag(0.8, −0.8). It is not flat; it has
  a strictly negative curvature direction, and gradient descent escapes it in O(log(1/y₀))
  steps from any y₀ ≠ 0. "Flat" is wrong; "the gradient is small in a neighbourhood of the
  stable manifold" is right. Since the very next sentence is a claim about high dimensions, the
  distinction matters.

## Overclaiming

- > "In high dimensions these vastly outnumber genuine local minima."

  This is Dauphin et al. (2014), which is an argument from random matrix theory plus empirical
  evidence — not a theorem, and it has been argued about since. Stated as fact, uncited. Flag:
  **needs a hedge and a citation**.

- > "The noise this introduces turns out to help: it shakes the optimiser out of the sharp,
  > narrow minima that generalise badly."

  The sharp/flat-minima generalisation story is a **hypothesis** (Hochreiter & Schmidhuber 1997;
  Keskar et al. 2017) that was substantially undermined by Dinh et al. (2017), who showed that
  sharpness as usually measured is not invariant to reparameterisation, so a "sharp" minimum can
  be turned into a "flat" one without changing the function. Presenting it as "turns out to
  help" — a settled empirical finding — is exactly the kind of overclaim this course elsewhere
  avoids. Flag: **contested, stated as fact**.

- > "Everything else in this course is detail on top of this line."

  Rhetoric. Attention is not detail on top of gradient descent.

## Derivation gaps

- The η < 2/L threshold is asserted, then verified numerically on the reader's own example —
  but the two-line derivation that connects them is missing and would be the highlight of the
  section: for L(w) = a(w−c)², the update gives (w−c) ← (1 − 2ηa)(w−c), so the iteration
  converges iff |1 − 2ηa| < 1 iff 0 < η < 1/a = 2/L. The chapter has already computed both
  sides; it just never multiplies them together.
- The momentum claim "the effective step … is roughly ten times larger" is the geometric series
  Σβ^k = 1/(1−β) = 10 for β = 0.9. Verified — but the reader is not told where 10 comes from,
  and it is one line.
- Why squaring "punishes large mistakes disproportionately" is asserted with an example rather
  than the derivative argument (∂/∂e of e² is 2e, so the *gradient* scales with the error).
  The gradient version is the one that matters for the rest of the chapter.
- Nothing is said about **why the loss must be differentiable**, which is the actual constraint
  the rest of the course lives under and which explains the whole of chapter 9's
  "why cross-entropy and not accuracy".

## Citation check

| Citation | Verdict |
|---|---|
| Cauchy 1847, *Méthode générale pour la résolution des systèmes d'équations simultanées* — "the first description of gradient descent" | Title and year correct. The "first" is the conventional attribution and is fair. Note it is a two-page note in C. R. Acad. Sci. and does not contain a convergence analysis, which the phrasing might suggest. |
| Robbins & Monro 1951, *A Stochastic Approximation Method* — "why a noisy gradient still converges" | Real paper, but the characterisation overreaches. R&M is a **root-finding** procedure for M(x) = α with noisy observations; the step-size conditions Σa_n = ∞, Σa_n² < ∞ come from it and are the ancestor of SGD's schedule, but the paper is not about gradients of a loss, and SGD convergence for that setting is later work. Fair as "the origin of the step-size theory"; not fair as stated. |
| Kingma & Ba 2014, *Adam* | Correct. Would be worth noting the convergence proof in the original paper was later shown to be flawed (Reddi et al., 2018, *On the Convergence of Adam and Beyond*) — relevant to a course that is otherwise careful about what a paper established. |

## What was genuinely well done

- The Under-the-hood section is **numerically correct wherever I could check it**, which is not
  a low bar:
  - "for L(w) = (w−1.5)² the second derivative is 2, so the threshold is precisely 1" — correct,
    and matches the figure's behaviour;
  - "The valley surface has curvatures of 0.12 and 4.4, a ratio of about 37" — I read the actual
    surface out of `src/viz/losslandscape.js`: f = 0.06x² + 2.2y², Hessian diag(0.12, 4.4),
    ratio 36.67. The text matches its own code exactly. This is rare and I want it on record.
  - β = 0.9 ⇒ ~10× — correct (1/(1−β)).
- Introducing the **condition number** by name, and tying it to the observed zig-zag, is the
  right level of rigour and is the correct explanation.
- "Notice the steps get smaller near the bottom without anything telling them to" is a good
  observation and is exactly right for a smooth loss.
- Sequencing the four surfaces as four distinct failure modes is well designed; each one
  isolates a real phenomenon rather than being decorative.

## Terminology

- "slope" / "gradient" / "derivative" are used interchangeably. Acceptable in 1-D; the chapter
  then says "in more dimensions, the gradient", which is the right moment to say that the
  gradient is a **vector of partial derivatives** and that "the direction of steepest ascent"
  is a *theorem* about it (Cauchy–Schwarz), not its definition. Exercise 1's answer relies on
  that theorem without it ever being stated.
- "loss" vs "cost" vs "objective" — the course commits to "loss" throughout, which is fine and
  consistent. Good.
- The learning rate is η in the formula and `lr` in the code, unremarked. Trivial, but the
  course is otherwise careful to bridge notation and code.
