# 03 — The neuron

The collapse proof is done properly. The history and the universal approximation theorem are
both stated too loosely.

## Errors

**None certain in the mathematics.** Two historical claims I would call wrong; see Overclaiming.

Numeric check: `0.25**10 = 9.5367e-07`. The text says "At ten layers that is 10⁻⁶". Correct.

## Imprecision

- > "the universal approximation theorem (Cybenko, 1989)" … "can approximate any continuous
  > function on a bounded domain to any accuracy"

  Three things wrong with the statement of the hypothesis:
  1. It is **compact**, not "bounded" — Cybenko's theorem is uniform density in C(I_n) where
     I_n = [0,1]^n. On a merely bounded (non-closed) domain, uniform approximation of an
     arbitrary continuous function fails (take 1/x on (0,1)).
  2. Cybenko's result is for **continuous sigmoidal / discriminatory** activations. It does not
     cover ReLU, which is what the chapter has just spent a page arguing for. ReLU universality
     follows from Leshno–Lin–Pinkus–Schocken (1993) — any non-polynomial activation — or from
     Hornik (1991). Citing Cybenko immediately after "ReLU is the one that won" is a mismatch.
  3. Hornik, Stinchcombe & White (1989) is the independent, contemporaneous result and is
     usually co-cited. Not an error to omit, but a reader going to papers will meet it.

- > "It needs to not be straight."

  Necessary but not sufficient in the sense implied. A non-linearity that is *piecewise* linear
  with a single bend (ReLU) works; but the precise condition for universality is
  non-polynomial (Leshno et al.). "Not straight" would admit z², which is a polynomial and
  gives you only polynomials of bounded degree no matter how deep you stack it. The chapter's
  own framing ("the whole requirement") is therefore too strong. This is cheap to fix and
  interesting: a quadratic activation is a genuinely instructive counterexample.

- > "GELU (a smooth approximation used in most transformers, including the one you'll train in
  > chapter 14) both exist to keep a trickle of gradient flowing through the negative half."

  GELU is x·Φ(x). Calling it "a smooth approximation" (of ReLU, presumably) is loose — it is not
  monotone, it dips below zero, and it was motivated as a stochastic-regulariser expectation,
  not as a ReLU smoother. More importantly the stated *reason* is only locally true: GELU's
  derivative also → 0 as z → −∞, so it does **not** keep a trickle flowing through the whole
  negative half, unlike leaky ReLU which keeps exactly 0.01 forever. Lumping the two together
  under one explanation is wrong about GELU.

  Also "used in most transformers" is dated: GELU is GPT-2/BERT-era; LLaMA, PaLM, Mistral and
  most current open models use SwiGLU. Flag: **likely out of date**.

- > "half of it is exactly flat"

  Half of the *domain*, yes. Worth being explicit since the following sentence draws a
  conclusion from it.

## Overclaiming

- > "This limitation, published in 1969, largely stalled the field for a decade."

  Minsky & Papert, *Perceptrons* (1969). Two problems:
  (a) the XOR non-separability was not news in 1969 and was not the book's contribution — its
      substantive results are about *order-limited* perceptrons and predicates like parity and
      connectedness; and Minsky & Papert explicitly discuss multilayer machines, saying they
      considered the extension unpromising rather than impossible;
  (b) the causal claim ("stalled the field") is a contested historiographical thesis, not a
      fact. Funding collapse in the 1970s is usually attributed to a bundle of causes including
      the Lighthill report (1973) and unmet ALPAC/machine-translation promises.
  Flag: **likely wrong as stated**; at minimum it should be hedged.

- > "This is the vanishing gradient problem, and it is the single biggest reason deep networks
  > didn't work before roughly 2011."

  "The single biggest reason" is not defensible. The usual list is: no large labelled datasets,
  no GPUs, bad initialisation (pre-Glorot/He), and vanishing gradients. Glorot & Bengio (2010)
  and He et al. (2015) attack initialisation, not the activation, and were arguably as
  important. And note the chapter itself, in chapter 4, credits initialisation. The two
  chapters contradict each other's superlatives.

- > "PyTorch is this idea with fast kernels bolted on" — see chapter 6 note; same pattern.

## Derivation gaps

- The linear-collapse proof for two layers is shown in full. Good. It then says "The argument
  extends to any depth by induction" — this is one line
  (W'_{k+1} = W_{k+1}W'_k, b'_{k+1} = W_{k+1}b'_k + b_{k+1}) and would cost nothing.
- The sigmoid-derivative bound σ(z)(1−σ(z)) ≤ 1/4 is asserted. It follows from AM–GM on
  p(1−p) ≤ 1/4 in one step. Show it.
- "no straight line separates (0,1),(1,0) from (0,0),(1,1)" is asserted. The two-line proof
  (w₁·0+w₂·0+b ≤ 0, w₁+w₂+b ≤ 0, w₁+b > 0, w₂+b > 0 ⇒ add the last two and subtract the first
  two for a contradiction) is exactly the kind of thing a reader can follow and would enjoy.

## Citation check

| Claim | Verdict |
|---|---|
| "universal approximation theorem (Cybenko, 1989)" | **Real paper, mis-stated hypotheses** (bounded vs compact; sigmoidal vs ReLU). |
| "published in 1969" (Minsky & Papert, unnamed) | Real, but the characterisation is the popular myth rather than the book's content. Also: the book is not named or linked, which is odd given every other chapter links papers. |
| "the answer is frequently exponential in the input dimension" | Correct in spirit — this is the standard curse-of-dimensionality width bound. Uncited; a reader would want Barron (1993) or Maiorov & Pinkus. |

## What was genuinely well done

- **"It says nothing about how many units you need … and nothing about whether gradient descent
  can actually find those weights."** This is exactly the right caveat on UAT and it is the one
  that is almost always omitted. Real credit here.
- The dead-ReLU explanation is causally correct and complete: negative for all inputs ⇒ zero
  gradient ⇒ no update ⇒ still negative. The loop is closed, which most treatments do not do.
- Making the AND→OR change a single number, then asking the reader to find it, is a good
  exercise because the answer is derivable rather than lookupable.
- The `w = 0` observation ("that input stops mattering entirely") tied to real trained nets
  being full of near-zero weights is a good, true, checkable aside.

## Terminology

- **"Squash"** for ReLU is wrong-headed: the chapter's own text says ReLU "isn't bounded",
  so it does not squash. This word will collide with the reader's first paper.
- "the three activations you will actually meet" — in 2026 the three you will meet are ReLU,
  GELU and SwiGLU; sigmoid and tanh survive mainly inside gates. Fine for pedagogy, but the
  claim is about the future, and it is wrong about it.
- "bias: a fixed nudge up or down, setting how eager the neuron is to fire" — "fire" is
  borrowed from spiking neurons and does not apply to a ReLU/sigmoid unit. As a
  computational neuroscientist I would rather this word were retired here; it is the source
  of a large amount of confusion in my own field's reading of this literature.
