# 02 — Numbers, vectors, and similarity

Mathematically the cleanest chapter so far. The one derivation it does show, it shows properly.

## Errors
None found. Every numeric claim I checked is right.

## Imprecision

- > "cosine similarity, which is pinned between −1 and +1"

  Undefined when either vector is zero, and the chapter's own exercise 1 answer explicitly
  admits the zero vector as a case ("or one is zero"). One clause: "for non-zero vectors".

- > "Point them at right angles → the number is exactly zero, no matter how long they are."

  Correct, but "right angles" is only defined for non-zero vectors — the same gap as above.
  The chapter is careful in the exercise and sloppy in the prose; make them agree.

- **Under the hood, the variance argument — missing hypothesis:**
  > "If q and k each have d components drawn independently with variance 1, then q·k is a sum
  > of d independent products, so its variance is d"

  This needs **mean zero**, and it needs q and k independent of each other. Without mean zero
  the statement is false: take q_i, k_i i.i.d. with mean μ and variance 1. Then
  E[q_i k_i] = μ², Var(q_i k_i) = E[q_i²]E[k_i²] − μ⁴ = (1+μ²)² − μ⁴ = 1 + 2μ², so
  Var(q·k) = d(1 + 2μ²) ≠ d, and worse, E[q·k] = dμ² grows *linearly* in d, so the "typical
  magnitude grows like √d" conclusion is wrong too — it grows like d. Since the whole
  justification for 1/√d_k rests on this, the hypothesis is not cosmetic. Say
  "independent, mean zero, unit variance".

- > "its variance is d and its typical magnitude grows like √d"

  "Typical magnitude" is the standard deviation here. The chapter uses *variance* and
  *magnitude* in the same breath without saying they differ by a square root. That is the exact
  confusion the √d_k factor exists to resolve, so it is worth one extra sentence.

- > "Dividing by √d_k puts the variance back to 1."

  In expectation over both q and k. Conditional on a fixed query q (which is the situation
  inside a real attention head — one query, many keys), the score variance is ‖q‖²/d_k, which
  concentrates on 1 only as d_k grows. Chapter 10's demonstration cell runs into exactly this
  and prints numbers that contradict its own prose — see that note.

## Overclaiming

- > "Feed numbers that large into a softmax and it saturates — one entry gets essentially all
  > the weight and the gradients vanish."

  Directionally right and the standard story, but stated with more confidence than the
  literature supports. Vaswani et al. give this as a conjecture ("We suspect that for large
  values of d_k…"), in a footnote, with the same variance argument. The course states it as
  established fact and calls it "the entire justification". It is *the stated* justification;
  it is not a theorem. One hedge would fix it.

- > "attention deliberately uses the unnormalised dot product, because magnitude carries useful
  > signal about how strongly a token wants to be attended to."

  Plausible and commonly said, but as far as I know unestablished. Softmax is shift-invariant
  but not scale-invariant, so key/query magnitude acts as a per-head temperature — that is a
  precise and defensible thing to say. "A token wants to be attended to" is an anthropomorphic
  restatement, not a reason. Flag: **needs checking / speculative**.

## Derivation gaps

- The law-of-cosines bridge is **shown, not asserted**, and shown correctly. This is the right
  standard and I want to record it as the benchmark the later chapters should be judged against.
- The variance argument is asserted at the one point where it would cost two lines to show:
  Var(q_i k_i) = E[q_i²k_i²] − (E[q_i k_i])² = 1·1 − 0 = 1 under independence and mean zero,
  hence Var(Σ) = d by independence of the terms. That is the whole derivation and it is missing.
- Worth adding: the *independence of the d products* is itself a consequence of the componentwise
  independence, and should be stated rather than slipped in.

## Citation check
No papers cited in this chapter. 3Blue1Brown recommendation is a resource, not a claim.

## What was genuinely well done

- The algebraic/geometric equivalence is derived rather than announced, and by the shortest
  honest route. This is exactly what I want and almost never get.
- The explicit warning that cosine is right for meaning comparison and wrong inside attention
  is a distinction I have seen professionals get wrong.
- Connecting the 5×5 cosine grid to `Q @ K.T` in chapter 10 *before* the reader meets attention
  is good scaffolding and, importantly, is literally true rather than a loose analogy.
- The block structure claim ("the three animals form a bright square") is verifiable from the
  supplied numbers and is correct.

## Terminology

- `q @ k` is described as "the @ operator does exactly the loop above". For 1-D arrays, yes.
  `@` is matrix multiplication and its behaviour on 1-D operands is a special case
  (NumPy promotes and then strips). The chapter uses `@` for genuine matrix products from
  chapter 4 onward without ever noting the overload.
- `d` (ch. 2) vs `d_k` (ch. 10) are used for the same quantity within the same paragraph.
  Pick one; papers use d_k.
