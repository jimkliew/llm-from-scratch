# 03 — The neuron

## Claims I verified

### VERIFIED — the neuron cell runs, but the invited change is a dud

```
z      = 0.10000000000000012
output = 0.10000000000000012
```

Then the comment says:

> `# Flip the sign of w[2] and run again. One weight changed the answer entirely.`

I did. `z` goes 0.1 → 1.3.

That is a change, but "entirely" is overselling a 1.2 shift, and worse, **the
demonstration wastes the one interesting thing on the page**. Both values are
positive, so ReLU is a no-op in both runs — `output == z` twice. The cell is
called "the whole neuron" and the squash never does anything. Pick weights where
flipping the sign takes `z` negative and the output snaps to exactly 0. Then the
learner sees the activation function *act*, which is the entire subject of the
next section.

Also `0.10000000000000012` is float noise in the very first output of the
chapter. `round(z, 6)` or nicer numbers would cost nothing.

### VERIFIED — the AND gate

```
(0, 0) -> z= -1.5 -> 0
(0, 1) -> z= -0.5 -> 0
(1, 0) -> z= -0.5 -> 0
(1, 1) -> z=  0.5 -> 1
```

Correct. And `b = -0.5` does give OR, as the text says. This cell is the best
one in the chapter — it makes "the bias is a threshold" concrete in a way three
paragraphs of prose would not.

### VERIFIED WRONG (boundary) — "any bias strictly between −1 and 0 works"

The exercise's success message claims:

> "any bias strictly between −1 and 0 works"

I swept it:

```
b=    -1.5: OR? False
b=    -1.0: OR? False
b=  -0.999: OR? True
b=    -0.5: OR? True
b= -0.0001: OR? True
b=     0.0: OR? True     <-- claim says this shouldn't work
b=     0.5: OR? False
```

`b = 0.0` **works**, because `step` is defined with `z > 0`, so `(0,0)` gives
`z = 0` which is not `> 0` and correctly outputs 0. The true range is
`b ∈ (−1, 0]`, half-open. Small, but this is precisely the kind of off-by-a-
boundary that the chapter is teaching me to care about — the whole section is
about the bias setting "the bar the sum has to clear", and the answer key gets
the bar wrong. And it is *interesting*: the asymmetry comes from `>` vs `>=`,
which is a real design choice in a threshold unit.

### VERIFIED — the activation plot cell runs

`viz.line` emits a well-formed three-series payload. Can't see the picture, but
the data is right (ReLU flat then linear, sigmoid 0→1, tanh −1→1).

## Explanation-to-code gaps

**The XOR impossibility is asserted, not shown.** The box says:

> "Try to build XOR ... with one neuron and you will fail, no matter what
> numbers you choose."

The chapter has just spent a whole cell letting me *build* AND and OR by editing
one number. The natural next move is to let me try XOR and watch it be
impossible. There is no cell for it. I want a four-line cell that brute-forces a
grid of `(w0, w1, b)` and prints "best accuracy over 10,000 candidate neurons:
75%" — that turns "you will fail" from a claim into a result. As written I am
asked to take the most famous negative result in the field on trust, in a course
whose stated promise is that nothing is a black box.

**`neuron()` takes a scalar `b` and a vector `w`, but chapter 4's layer needs a
matrix.** The transition is silent. `x @ w + b` where `w` is `(3,)` and where
`w` is `(3, 4)` are different mental objects, and the chapter that introduces
the first never signals that the second is coming.

## Hand-waving

The chapter is mostly good on reasons — better than most. Two places it slips:

**1. "It needs to not be straight."**

> "The activation function's job is to put a bend in the line. That is the whole
> requirement — it doesn't need to be smooth, or bounded, or biologically
> plausible. It needs to not be straight."

This is asserted as *the whole requirement* and it isn't true. `f(z) = z²` is
not straight and is a terrible activation. `f(z) = |z|` is not straight and is
mediocre. The real requirement involves the derivative not vanishing or blowing
up across the range you operate in — which the Under-the-hood panel then
explains correctly two screens later. So the body text states a rule that its
own appendix contradicts. Either weaken it ("it needs to not be straight — and,
as we'll see, its *slope* also has to behave") or move the panel's point up.

**2. "and, crucially, does not squash gradients toward zero for large inputs the
way sigmoid does. Chapter 6 is where that turns out to matter enormously."**

The pattern "X matters, chapter N explains why" appears four times in this
chapter. Once is a promise; four times is deferral. At least one of them should
be cashed here — the sigmoid derivative peaking at 0.25 is a one-line
calculation I can do with calc I, and the chapter's audience is told they need
no calculus, so a two-line numeric demo (`print(max(sig(z)*(1-sig(z))))`) would
land it without any calculus at all.

## Missing pieces

- **Where do `w` and `b` come from?** The chapter says "people wired them by
  hand" for the AND gate and leaves it there. Initialisation is not mentioned;
  it turns up as a throwaway in chapter 4's appendix. I finished this chapter
  thinking weights start at zero.
- **Shapes.** `x @ w + b` with `x` shape `(3,)` — what happens with a batch of
  inputs, `(N, 3)`? Every real forward pass is batched. Never mentioned in this
  chapter or the next.
- **GELU / SiLU.** The panel says GELU is "used in most transformers, including
  the one you'll train in chapter 14" but the chapter body says "the three
  activations you will actually meet" and GELU isn't one of them. So the plot
  is mislabelled relative to where the course is going.

## What was genuinely good

The collapse proof in the panel:

> "y = W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂). Set W' = W₂W₁ and
> b' = W₂b₁ + b₂ and you have y = W'x + b'"

Two lines of algebra, no hand-waving, and it makes "why non-linearity" a
*theorem* rather than a vibe. This is the single best paragraph in the first
three chapters.

The dead-ReLU explanation is also excellent, and honest about the cost of the
thing it just recommended: "A unit whose input is negative for every example in
the data has gradient exactly zero, forever." Most courses sell ReLU without
mentioning the bill.

And the universality caveat — "It is often quoted as if it settles things; it
does not" — is exactly the scepticism I want.

## The exercises

**Ex 1 (why activation).** Answer b, and the distractors are well chosen —
(c) "to make the maths differentiable" is a genuinely tempting wrong answer
since ReLU famously isn't differentiable at 0.

**Ex 2 (dead ReLU).** Answer b. Straightforward if you read the panel; the panel
is collapsed by default, so this may be harder than intended for someone who
skipped it.

**Ex 3 (code, OR gate).** I ran it. `b = -0.5` passes all four assertions.

The assertion messages are the best in the course so far — they are per-case and
they say what should have happened:

```
OR of (0,1) should be 1 — a single input should be enough
```

That is a real hint, not "assertion failed".

**But the difficulty is wrong.** The prompt already contains the answer:
"OR needs a sum of 1 to pass, AND needs a sum of 2." Combined with a starter
that has the exact line marked `# <- change this one number`, there is nothing
to do but pick a number between the two. I solved it in about three seconds. If
the hint were removed it would be a decent one-minute problem. As it stands it
is a reading-comprehension check, not an exercise.

And per the verification above, its success message states the valid range
incorrectly.

## Pacing

Right for the concepts, too slow for the code. Three cells to establish
`z = x·w + b` is one cell more than needed; the space would be better spent on
the XOR-impossibility cell that isn't there.
