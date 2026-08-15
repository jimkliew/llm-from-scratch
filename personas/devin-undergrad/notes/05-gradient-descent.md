# 05 — Loss and gradient descent

This is the chapter with the two worst verified problems in the course: a
factually wrong claim about what the code prints, and a training demo whose
success is silently cherry-picked by a hardcoded seed.

## Claims I verified

### VERIFIED FALSE — "The loss goes to infinity in about twenty steps"

The text, directly under the gradient-descent cell:

> "Run it, then set `lr = 1.1` and run it again. **The loss goes to infinity in
> about twenty steps.** This is not a rare edge case; it is the single most
> common way a training run dies."

The cell's comment says the same: `# Try lr = 1.1  -> watch it explode.`

I ran the cell verbatim with `lr = 1.1`. It does not go to infinity in twenty
steps. It does not go to infinity in forty steps, which is all the loop runs:

```
lr=  0.1: final w=1.49947    final loss=0.4
lr=  0.9: final w=1.49947    final loss=0.4
lr=  1.1: final w=-5877.59   final loss=3.45637e+07
lr= 0.01: final w=-0.282802  final loss=3.57838
```

At step 20 the loss is **2.35e4**. After the full 40 steps it is **3.46e7** — a
big number, printed by `round(loss(w), 6)` as an ordinary decimal. Nothing about
the output says "infinity" or "explosion".

I extended the loop to find out when it *does* overflow: never, in the sense the
text means. Python floats raise before they reach `inf`:

```
*** OverflowError: (68, 'Result not representable') ***
```

and that happens at around step **1,900**, not twenty. The iteration is
`w−1.5 ← (1−2·1.1)(w−1.5) = −1.2·(w−1.5)`, so you need `1.2ⁿ ≈ 10¹⁵⁴` — about
1,935 steps.

**Why this matters more than a rounding quibble:** the chapter is teaching me to
recognise a diverging run. It tells me the symptom is `inf` within twenty steps.
The actual symptom — for this loss, at this learning rate — is a loss that grows
smoothly by ~44% per step and is still a perfectly finite number after forty.
If I were debugging a real run and looking for `inf`, I would conclude
everything was fine. Exercise 2 in this same chapter then asks "the loss rises
steadily, reaching `inf` after a few dozen steps" — the exercise is consistent
with the false claim, not with the code.

Fix: either say what actually happens ("the loss grows by about 44% every step
and is 34 million after forty — that is what divergence looks like; left long
enough it overflows"), or raise `lr` to something like 2.5 where it really does
blow up fast, or run more steps. The honest version is *better* teaching,
because "silently growing" is the failure mode people actually miss.

### VERIFIED — the other three learning rates behave as claimed

- `lr = 0.9`: "still works, but it oscillates wildly on the way down" — true;
  the error multiplier is −0.8 so it alternates sign while shrinking. Reaches
  the same final `w` as `lr = 0.1`.
- `lr = 0.01`: "perfectly stable and far too slow to arrive" — true, ends at
  `w = -0.28` after 40 steps, nowhere near 1.5.
- The panel's claim that the threshold is exactly 1 for `L(w)=(w−1.5)²` — true
  and I checked the arithmetic: `η < 2/L` with `L = 2`.

### VERIFIED — the slope cell and MSE cell

```
w= -1.0  loss= 6.650  slope= -5.000  ->  increase w
w=  0.0  loss= 2.650  slope= -3.000  ->  increase w
w=  1.5  loss= 0.400  slope= +0.000  ->  stop
w=  3.0  loss= 2.650  slope= +3.000  ->  decrease w
```

`MSE : 0.045`. Both fine. The `slope=+0.000` at the minimum is a nice touch —
central differences give exactly 0 there, which is more convincing than a
near-zero number would be.

### VERIFIED — the XOR training cell works **for seed 0 only**, and the chapter never says so

> "Here is everything so far, working: the XOR network from chapter 4, finding
> its own weights."

Seed 0:
```
predictions: [0.045 0.978 0.978 0.018]   final loss 0.00081
targets    : [0.    1.    1.    0.   ]
```

The cell hardcodes `rng = np.random.default_rng(0)`. I re-ran it across seeds
0–9 with everything else identical:

```
  seed 0: final loss 0.00081  preds [0.04 0.98 0.98 0.02]  learned=True
  seed 1: final loss 0.00033  preds [0.03 0.98 0.98 0.01]  learned=True
  seed 2: final loss 0.00077  preds [0.02 0.98 0.96 0.02]  learned=True
  seed 3: final loss 0.12513  preds [0.5  0.5  0.99 0.02]  learned=False
  seed 4: final loss 0.00054  preds [0.03 0.98 0.98 0.03]  learned=True
  seed 5: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
  seed 6: final loss 0.00038  preds [0.02 0.98 0.98 0.02]  learned=True
  seed 7: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
  seed 8: final loss 0.16671  preds [0.33 0.99 0.33 0.33]  learned=False
  seed 9: final loss 0.00055  preds [0.03 0.98 0.98 0.03]  learned=True
```

**4 runs in 10 fail to learn XOR.** Three of them land on exactly 0.16671 with
predictions `[0.33, 0.99, 0.33, 0.33]` — that is the dead-ReLU collapse chapter
3 warned me about, happening live, in the chapter's flagship demo.

This is a genuine missed opportunity dressed up as a bug. The chapter has
already taught me (a) that random init is mostly bad, and (b) that ReLU units
can die. It then pins the seed so that neither ever shows. If instead the cell
ran five seeds and printed all five losses, the learner would see the real thing
— that training is stochastic and sometimes just fails — which is the single
most important fact about training that no introductory course tells you. As
written, it teaches "run the loop, get XOR", and the first time someone's own
run lands on 0.1667 they will think their gradients are wrong.

At minimum, add one sentence: "the seed is fixed because roughly a third of
random starts collapse — try changing it."

### VERIFIED — the backward pass in that cell is correct

I checked `d_pred = (pred - Y) * pred * (1 - pred) / len(X)` against a numerical
gradient. It's right (MSE-through-sigmoid, averaged over the batch). But see
below — it appears here with no derivation.

## Explanation-to-code gaps

**The training cell is a chapter ahead of itself and says so.**

```python
    # backward (chapter 6 derives every one of these lines)
    d_pred = (pred - Y) * pred * (1 - pred) / len(X)
    d_W2, d_b2 = h.T @ d_pred, d_pred.sum(0)
    d_h  = (d_pred @ W2.T) * (h > 0)
    d_W1, d_b1 = X.T @ d_h, d_h.sum(0)
```

Four dense lines with transposes, a batch-size division, and a `(h > 0)` mask,
in a chapter that has so far shown me `slope_numerically`. The comment is honest
about deferring, but chapter 6 **does not** derive these lines — it derives
scalar backprop and then builds a scalar `Value` autodiff engine. Nowhere in
either chapter does anything explain why `d_W2 = h.T @ d_pred` (i.e. why the
matrix version transposes) or where `.sum(0)` for the bias comes from. That is
precisely the step from "I understand the chain rule" to "I can write a
backward pass", and it is the gap I care about most in the whole course.

Concretely, I still cannot answer: given `Z = X @ W + b`, what is `dW` in terms
of `dZ`? The course shows me the answer twice and derives it zero times.

**Also: the sigmoid appears from nowhere.** `pred = 1 / (1 + np.exp(-(...)))`.
Chapter 4's forward pass explicitly had "no bend on the last one", and the panel
explained why. Now there is a bend on the last one, unremarked, and it is
sigmoid rather than the softmax the panel said belongs in the loss. And the loss
is MSE-on-sigmoid, which chapter 9 will (correctly) tell me is the wrong loss for
classification. Three inconsistencies with the surrounding chapters in one cell.

**Momentum and Adam are named in the body and defined only in the panel.** The
body says the narrow valley "is why momentum and Adam exist" and then stops. The
panel gives the two-line momentum update. No code. Given that the chapter's own
summary is "everything else in this course is detail on top of this line", a
five-line momentum implementation in a cell would be cheap and would let me
*see* the zig-zag get damped.

## Hand-waving

- **"Squaring does two jobs"** — genuinely well argued, one of the better bits.
  But "it punishes big mistakes far more than small ones" is presented as
  self-evidently desirable, and it isn't: it's exactly why MSE is fragile to
  outliers, and why nobody uses it for language models. One clause of honesty
  would help.
- **"A billion dimensions ... the arithmetic is unchanged."** True, and the
  framing is good, but "compute the slope in every direction at once" is doing a
  lot of concealing — *how* is the whole of chapter 6, and the sentence makes it
  sound like a detail rather than the thing that makes any of this possible.
  (To be fair the very next sentence says exactly that. Fine.)
- **The four loss surfaces** are all delivered through a widget I can't run.
  Same complaint as chapter 4: "the gradient points mostly across the valley
  rather than along it" is a claim I could check in eight lines of NumPy, and
  the chapter would be stronger for containing those eight lines. The panel even
  gives me the numbers (curvatures 0.12 and 4.4, ratio ~37) — put them in a
  runnable cell.

## Missing pieces

For actually training something, this chapter does not tell me:

- **Minibatches.** Mentioned in one panel sentence. Every real training loop is
  built around a data loader and an epoch loop, and neither word appears.
- **When to stop.** No mention of validation loss, overfitting, or any stopping
  criterion. The cell runs a hardcoded 4000 steps.
- **How to pick a learning rate** beyond "not too big, not too small". The
  panel's `η < 2/L` is exact and unusable in practice. LR schedules and warmup
  aren't mentioned at all, and they are not optional for transformers.
- **What "the loss" is when there are many examples.** The cell averages over 4
  points. Nothing says the loss you minimise is an average over a dataset you
  can't fit in memory.

## What was genuinely good

The core explanation is excellent and I want to be clear about that. This
sequence:

> "The slope is positive on the right of the minimum and negative on the left.
> It always points uphill. So to reduce the loss, move the opposite way."

followed immediately by `w ← w − η ∂L/∂w`, followed by a five-line loop with the
whole algorithm on one commented line — that is exactly the right order
(observation, formula, code) and it is the clearest presentation of gradient
descent I have read.

The convergence panel is rigorous in a way I did not expect: deriving that the
divergence threshold for this specific loss is exactly 1, and connecting it to
the `lr = 1.1` experiment, is real teaching. It's a shame the experiment it
connects to is described wrongly in the body.

"Notice the steps get smaller near the bottom without anything telling them to:
the slope itself is shrinking" — good observation, the kind of thing that makes
the mechanism feel inevitable rather than arbitrary.

## The exercises

**Ex 1 (why subtract).** Answer b. Fine, and distractor (d) "It is a convention;
adding would work equally well" is a good trap.

**Ex 2 (loss reaching `inf`).** Answer b, lower the learning rate. The *content*
is right but the premise — "the loss rises steadily, reaching `inf` after a few
dozen steps" — is the false claim from the body text, restated. As I verified,
this chapter's own code does not do that. Reword to "the loss rises steadily and
is growing by tens of percent per step".

**Ex 3 (code, `descend`).** I ran the real assertions against four
implementations:

```
  PASS  correct
  fail  forgot start:        with steps=3 the path should have 4 entries (start + 3 steps), got 3
  fail  append-before-step:  with steps=3 the path should have 4 entries (start + 3 steps), got 3
  fail  starter:             descend returned None — did you forget to return the path?
```

**This is the best-designed exercise in the course.** Both natural off-by-one
mistakes are caught, and the message names the fencepost explicitly
("start + 3 steps"). The `path[1]` assertion pins the arithmetic
(`-2.5 → -1.7`), and the 200-step assertion checks it actually converges rather
than just producing the right-length list. Prompt gives enough information; the
sentence "So `steps=3` returns a list of length 4" removes the only genuine
ambiguity. Difficulty: right — about five minutes, and the fencepost is a real
(small) trap.

The success message is also the right one: "That loop is, genuinely, how every
model in this course was trained."

## Pacing

The first two thirds are paced perfectly. The last cell (XOR training) is a
cliff — it introduces batched matrix backprop, sigmoid output, and a 4000-step
loop all at once, four lines of it explicitly deferred to a chapter that doesn't
cover them. That cell needs either a lot more scaffolding or to move after
chapter 6.
