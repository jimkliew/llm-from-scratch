# 06 — Backpropagation

The best chapter in the course on the technical content, and the worst on history. The
forward/reverse-mode framing is correct and precise; the motivating cost estimate is computed
with the wrong scaling law, and the historical claim is wrong by twelve years.

## Errors

### E1 — the naive-differentiation cost is extrapolated with the wrong scaling. **CERTAIN.**

> `print(f"a 1-billion-weight model would take {elapsed * 2_000_000 / 3600:.0f} hours")`

The factor 2 × 10⁶ is (10⁹ / 500) — the ratio of *parameter counts*, applied as if the cost of
one forward pass were independent of the model size. It is not: the forward pass of a
billion-parameter model is itself ~2 × 10⁶ times more expensive than the 500-parameter one.
Finite-difference gradients cost **n forward passes each of cost Θ(n)**, i.e. Θ(n²).

Measured here: 500 weights → 7.0 ms, so the cell prints **"4 hours"**, whereas the honest
extrapolation is

    7.0 ms × (2×10⁶)² ≈ 2.8 × 10¹⁰ s ≈ 890 years

per training step. The chapter's rhetorical point survives — it survives *better* — but the
number on screen is wrong by six orders of magnitude, and it is wrong in the direction that
weakens the argument. Four hours per step is bad; it is not obviously "a different complexity
class". Fix: square the ratio, and say why.

### E2 — "The gap between 'the technique exists' and 'anyone realised what it was for' was sixteen years." **CERTAIN — historically false.**

> "Reverse-mode AD was published by Seppo Linnainmaa in 1970 … Rumelhart, Hinton and Williams
> popularised it for networks in 1986. The gap … was sixteen years."

Paul Werbos's 1974 Harvard PhD thesis, *Beyond Regression*, explicitly derives and applies
reverse-mode differentiation to multilayer networks; he restates it for the ML audience in
Werbos (1982). Independent rediscoveries by Parker (1985) and LeCun (1985) precede RHW as well.
So somebody realised what it was for in **1974**, four years after Linnainmaa — not sixteen.

The sentence is *nearly* rescuable, and the rescued version is more interesting: the technique
existed in 1970, was applied to networks in 1974, and was **ignored for twelve years** until
1986 — which is a better story about how fields fail to notice things than the one told.

The chapter's own verb choice ("popularised") shows the author knows RHW were not first; the
concluding sentence then contradicts it.

## Imprecision

- > "The number that prints is why neural networks did not work for thirty years."

  This is false and the chapter's own Under-the-hood refutes it four screens later.
  Nobody was training networks by finite differences and failing; backprop was available from
  1974 and in wide use from 1986. Networks did not work for reasons of data, compute,
  initialisation, and architecture. See also chapter 3, which attributes the same thirty years
  to vanishing gradients, and chapter 4, which attributes it to initialisation. Three chapters,
  three different "the reason".

- > "roughly the same cost as one forward pass"

  The cheap-gradient principle (Baydin et al. §3; originally Griewank) bounds reverse-mode cost
  by a **small constant** times the function evaluation — the usual figure is 3–4×, and for a
  transformer the backward pass is conventionally counted as ~2× the forward. "Roughly the
  same" understates it. "Within a small constant factor, independent of the number of
  parameters" is both true and makes the point better, because the point *is* the independence.

- > "Multiply a hundred numbers slightly below 1 and you get essentially zero; multiply a
  > hundred slightly above 1 and you get an overflow."

  0.9¹⁰⁰ = 2.66 × 10⁻⁵ — small, not "essentially zero" in float64 (which underflows near
  10⁻³⁰⁸). 1.1¹⁰⁰ = 1.38 × 10⁴ — a large number, and nowhere near float64 overflow (~1.8 × 10³⁰⁸).
  Both verified. "Explodes" and "vanishes" are the right words; "overflow" is a specific
  floating-point event and this is not one. Same class of imprecision as chapter 5's "infinity".

- > "This is a complete automatic differentiation engine. … PyTorch is this idea with fast
  > kernels bolted on."

  It is a complete **scalar** reverse-mode engine. What is absent, and is not "fast kernels":
  tensor-valued nodes and the vector–Jacobian products they require, broadcasting semantics
  (and their non-trivial gradient reductions), in-place operation tracking, higher-order
  derivatives (this engine cannot differentiate `backward`), and control over the tape's
  lifetime. Any one of those is a design problem, not a performance problem. The engine is
  excellent; the claim about PyTorch is not.

- > "Gradient checkpointing … typically cutting memory by roughly √L for about a 30% time penalty."

  Ambiguous "by": the result (Chen et al., 2016) is that activation memory drops **to** O(√L),
  i.e. **by a factor of** √L, at the cost of one extra forward pass. The ~30% figure is from
  that paper and is for their setting; it is not universal. Also "L" is undefined here — the
  chapter has used L for the loss, for Lipschitz constant (ch. 5), and now for depth.

- > `dy = de * -1.0   # ...but flips the sign for the thing subtracted`

  Correct, but `dy` is ∂L/∂**target**, which is a quantity nobody ever wants, and computing it
  invites the reader to think targets are differentiable parameters. Worth a word.

- Chain-rule cell: `# a nudge in x moves y by 3x as much (dy/dx = 3)`. "3x" here means
  "three times", but `x` is the variable in the very same sentence. Read literally the comment
  says dy/dx = 3x, which is a different function. Use "3×" or "three times".

## Overclaiming

- "Not 'faster'. A different complexity class." True and well put — but see E1: the number
  printed immediately above it does not demonstrate a different complexity class, because it
  was computed assuming the wrong one.

- > "which is exactly how people debug real backprop implementations"

  True, and I would add the detail that makes it usable: the check is on **relative** error
  with h ≈ 10⁻⁵ in float64 and a tolerance around 10⁻⁷, and it fails at ReLU kinks. The chapter
  says "they agree" without saying what agreement means numerically, which is the only hard
  part of actually doing it.

## Derivation gaps

- **∂L/∂z_i = p_i − y_i is asserted with the word "almost everything cancels".** This is the
  single most important identity in the course — it is used in chapter 9, promised again for
  chapter 14, and is the justification for fusing softmax and cross-entropy. It is four lines:

      L = −Σ_k y_k log p_k,   p_k = e^{z_k}/Σ_j e^{z_j}
      ∂p_k/∂z_i = p_k(δ_ki − p_i)
      ∂L/∂z_i = −Σ_k (y_k/p_k)·p_k(δ_ki − p_i) = −y_i + p_i Σ_k y_k = p_i − y_i

  the last step using Σ_k y_k = 1. Showing it costs five lines in a section that already
  contains harder material, and the hypothesis it needs (y a probability vector, typically
  one-hot) is currently unstated.

- The reason reverse mode gives *one row* of the Jacobian per sweep is asserted. The one-line
  version — a forward sweep propagates a tangent (Jv), a reverse sweep propagates a cotangent
  (vᵀJ) — is precise, memorable, and is how the rest of the field talks about it.

- The topological-sort correctness argument in `backward()` is commented ("Visit nodes so that
  every node comes after everything feeding into it") but not argued. That the DFS post-order
  gives a valid topological order on a DAG is worth one sentence, because the whole engine is
  wrong without it.

## Citation check

| Citation | Verdict |
|---|---|
| Linnainmaa 1970, *The representation of the cumulative rounding error of an algorithm as a Taylor expansion of the local rounding errors* | **Correct.** Master's thesis, University of Helsinki; the 1976 BIT paper is the accessible version. The "about rounding error, with no connection to neural networks" characterisation is accurate and is a nice detail. |
| Rumelhart, Hinton & Williams 1986, *Learning representations by back-propagating errors*, Nature | **Correct** title/venue/year. "Popularised" is the right verb — see E2 for the sentence that then contradicts it. |
| Baydin et al. 2015, *Automatic differentiation in machine learning: a survey* | **Correct.** arXiv 2015, JMLR 2018. Genuinely the right reference for forward vs reverse, so the characterisation is fair. |
| **Missing: Werbos (1974).** | Its absence is what produces E2. |

## What was genuinely well done

- **The forward/reverse-mode section is correct and precise**, including the shape argument
  (n billions, m = 1), and — unusually — including the converse: "if you ever needed the
  derivative of many outputs with respect to one input, forward mode would be the better
  choice." Most treatments present reverse mode as simply better. This one gets it right.
- **The `+=` explanation.** Correct, motivated by a real case (residual connections), and the
  failure mode named precisely: "produces wrong gradients that still look plausible". That is
  the actual experience of the bug.
- I ran the 60-line engine verbatim. `dL/dw = -16.0, dL/db = -8.0, dL/dx = 8.0` — correct, and
  it correctly handles `L = e*e` where both operands are the *same object*, which is precisely
  the case the `+=` paragraph is about. The example was chosen so that the explained subtlety is
  actually exercised. That is careful design.
- **"Activation memory, not parameter memory, is usually what makes a large model refuse to fit
  on a GPU."** True, non-obvious, and the kind of thing that is normally learned by hitting it.
- The multiplication rule stated as "each input's gradient is the incoming gradient times the
  other input", with the consequence drawn out (∂L/∂w ∝ x), is the right way round.

## Terminology

- **L is overloaded three ways**: the loss (this chapter), the Lipschitz/smoothness constant
  (ch. 5 Under the hood), and network depth (ch. 3 "a network L layers deep", and again here in
  "cutting memory by roughly √L"). Three meanings, no warning.
- "local slope" is used for what papers call the **local Jacobian** or the **vjp**. Fine as a
  teaching word, but the reader will not find "local slope" anywhere else.
- "the graph" is used for both the computation graph of a single expression and the network
  architecture. Distinguish them once.
- `dL`, `de`, `dpred` in the by-hand cell are all ∂L/∂(that thing), i.e. the *adjoint*, not the
  differential — the naming reads like a differential and means an adjoint. The engine gets
  this right by calling the field `.grad`; the hand-written cell does not.
