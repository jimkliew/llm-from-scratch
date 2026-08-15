# 06 — Backpropagation

Best chapter in the course conceptually, and it contains the single most
consequential omission in it.

## Claims I verified

### VERIFIED WRONG BY ~2,000,000× — the "8 hours" extrapolation

The opening cell's whole rhetorical job is to make numerical gradients look
hopeless:

```python
print(f"a 1-billion-weight model would take {elapsed * 2_000_000 / 3600:.0f} hours")
print("...for ONE step of training. There are hundreds of thousands of steps.")
```

I ran it:

```
500 weights took 14.0 ms
a 1-billion-weight model would take 8 hours
...for ONE step of training.
```

The scaling factor `2_000_000` is `1e9 / 500` — the ratio of *weight counts*.
But `numerical_gradient` costs `2n` calls to `loss`, and `loss(w)` is itself
`np.sum((w - 3.0)**2)`, which is **O(n)**. So the algorithm is O(n²), not O(n).
Scaling to a billion weights costs `(2e6)²` more, not `2e6`.

```
honest figure = elapsed * 2e6 * 2e6 / 3600  =  1.56e7 hours  ≈  1,800 years
```

So the correct number is not 8 hours. It is about **1,800 years per training
step**.

Two things are wrong here, and the second is worse than the first:

1. The arithmetic is off by a factor of two million.
2. **The understated number weakens the chapter's own argument.** "8 hours for
   one step" is bad but it sounds like something you could throw hardware at.
   The chapter goes on to say backprop is "not 'faster'. A different complexity
   class" — which is exactly right, and is exactly what the miscalculation
   erases. Getting this number right makes the point *land harder*.

Fix: `elapsed * (2_000_000 ** 2) / 3600 / 24 / 365` and print years. Or, more
honestly, drop the extrapolation and say "this is O(n²): 2n forward passes, each
O(n)."

### VERIFIED — the chain rule cell

```
dL/dx = 6.0
measured : 6.0
```

Analytic 3×2 = 6, central difference at h=1e-6 gives 6.0 exactly. Checking a
claim numerically in the same cell that makes it is exactly the right move.

### VERIFIED — backprop by hand

```
forward:  z=-2.0  pred=-1.0  e=-4.0  L=16.0
backward: dL/dw=-16.0  dL/db=-8.0  dL/dx=8.0
checked  : dL/dw = -16.0
```

Correct, and the numerical check agrees to 6 decimals. Good cell.

### VERIFIED — the autodiff engine produces correct gradients

```
dL/dw = -16.0   dL/db = -8.0   dL/dx = 8.0
Value(data=-1.0000, grad=-16.0000)
```

Matches the by-hand cell exactly. The engine works.

### VERIFIED BROKEN — the chapter's own suggested follow-up does the opposite of
what it says

The engine cell ends with:

```python
# Now try something with a ReLU in it and see the gate close:
#   h = (x * w).relu();  out = h * Value(3.0);  out.backward()
```

I pasted those three lines at the bottom of the cell, exactly as instructed.
`x * w` is `2.0 * -1.0 = -2.0`, so the ReLU output is 0 and the gate should be
shut — `x.grad` and `w.grad` should both be **0.0**.

```
=== the suggested follow-up, run VERBATIM in the same cell ===
after relu experiment:  x.grad = 8.0   w.grad = -16.0
expected if the gate is closed: 0.0 for both
```

**The gate does close** — but you cannot see it, because `x.grad` and `w.grad`
still hold `8.0` and `-16.0` from the `L.backward()` twelve lines earlier. The
ReLU backward adds `0.0` to numbers that are already non-zero. The learner
follows the instruction, sees two large non-zero gradients, and concludes the
gate *didn't* close — or that they broke something.

With fresh `Value`s it works perfectly:

```
=== same thing with fresh Values ===
fresh: x2.grad = 0.0   w2.grad = 0.0
```

I also confirmed the general form of the problem:

```
=== does calling backward() TWICE double the grads? ===
after 1st: 4.0
after 2nd: 8.0   (no zero_grad anywhere in the class)
```

### The bigger issue behind that: **there is no `zero_grad`, and no mention that you need one**

This is the omission I'd fix first in the whole course.

The chapter says:

> "This is a complete automatic differentiation engine. It is about sixty lines,
> and **PyTorch is this idea with fast kernels bolted on**."

And separately, correctly and emphatically:

> "**Why gradients get accumulated with `+=`:** ... Using `=` instead of `+=`
> silently keeps only the last path and produces wrong gradients that still look
> plausible. It is one of the classic bugs."

So the chapter explains *why* accumulation is necessary within one backward
pass, and never mentions the immediate consequence: **accumulation across
backward passes is also happening, and it is wrong, and you must zero the
gradients between training steps.** `optimizer.zero_grad()` / `loss.backward()`
/ `optimizer.step()` is the first thing anybody writes in PyTorch, and
forgetting it is the #1 beginner bug — the exact same bug the chapter is proud
of warning me about, in its other direction.

The engine as given cannot be used to train anything for more than one step.
Chapter 5 ran 4,000 steps. Nothing connects those facts.

Fix: three lines. Add

```python
    def zero_grad(self):
        for v in self._topo():      # or just: for p in params: p.grad = 0.0
            v.grad = 0.0
```

and one sentence: "The `+=` that makes one backward pass correct makes two
backward passes wrong. Every framework makes you call `zero_grad()` between
steps for exactly this reason."

And fix the ReLU suggestion to use fresh values, or to zero first.

## Explanation-to-code gaps

**The engine is scalar; everything real is tensors, and the chapter doesn't say
so.** `Value` holds a Python float. Chapter 5's training loop used
`X.T @ d_h` on arrays. The chapter claims this engine *is* PyTorch minus speed —
but the difference is not just speed, it is that `Value` has no shape, no
broadcasting, and therefore no answer to the question I actually have: **given
`Z = X @ W + b`, what is `dW`?**

That question is the entire content of "writing a backward pass by hand", it is
what chapter 5 used four undeferred lines of, and neither chapter answers it. I
can now differentiate `x*w+b` for scalars. I still cannot write the backward
pass for a linear layer, and I don't know how to get there from here.

A single worked box — "for `Z = XW`, `dW = Xᵀ dZ` and `dX = dZ Wᵀ`; here is why
the transposes appear" — would close the largest gap in the course.

**VERIFIED — the engine supports four operators and the chapter works around its
own gaps without saying so.** I probed every operator a learner would reach for:

```
ok    Value(2.0) * 3
ERR   3 * Value(2.0)          -> TypeError: unsupported operand type(s) for *: 'int' and 'Value'
ERR   Value(2.0) - Value(1.0) -> TypeError: unsupported operand type(s) for -: 'Value' and 'Value'
ERR   Value(2.0) ** 2         -> TypeError: unsupported operand type(s) for ** or pow()
ERR   Value(2.0) / Value(1.0) -> TypeError: unsupported operand type(s) for /
```

Look at the chapter's own usage line in light of that:

```python
e = x * w + b + y * Value(-1.0)
L = e * e
```

`y * Value(-1.0)` instead of `- y`, and `e * e` instead of `e ** 2` — the
chapter is silently routing around its own missing `__sub__` and `__pow__`,
having written the by-hand cell four screens earlier as `e = pred - y` and
`L = e ** 2`. A learner who transcribes the by-hand version into the engine gets
a `TypeError` on the second line. That is a five-minute-to-hit trap in the
chapter's flagship code, and the fix (`__neg__`, `__sub__`, `__pow__`,
`__radd__`, `__rmul__`) is about twelve lines.

Without `__pow__`/`exp` I also cannot build the sigmoid or softmax I have
already been shown. The chapter says "yes, this is all of it", which is true of
the *mechanism* and false of the *usability*.

## Hand-waving

Very little — this chapter argues for its claims better than any other. The
places it doesn't:

- **"roughly the same cost as one forward pass"** — stated twice, never
  justified. It's true (about 2× for the standard case) and the reason is
  interesting: each op's backward does a constant number of multiplies per
  forward multiply. One sentence.
- **"Three fixes appear later in this course ... residual connections (chapter
  13)"** — chapter 13 does not exist. The chapter tells me the vanishing
  gradient problem has three solutions and delivers one and a half of them, with
  a pointer to a chapter that isn't written.
- **The topological sort is presented without comment.** `build()` is a
  recursive DFS producing a post-order, then reversed. For a reader who is
  "assumed to know nothing", that is a data-structures lecture hiding inside a
  code comment. It also recurses — a 10,000-node graph blows Python's stack. Two
  sentences would fix the first; the second is worth a footnote given the
  chapter's "this is PyTorch" framing.

## Missing pieces

- `zero_grad` (above). Non-negotiable.
- Tensor/matrix backward rules (above).
- **Gradient checking as a practice.** The chapter does numerical verification
  twice and never says "this is a technique you should use on your own code, and
  here is the tolerance you should expect". It's one sentence from being a
  transferable skill.
- **Memory.** The panel is excellent on this ("Activation memory, not parameter
  memory, is usually what makes a large model refuse to fit on a GPU") but the
  engine stores every intermediate `Value` and nothing points at that as the
  concrete instance of the panel's claim.
- **`detach` / stopping gradient.** Comes up the moment you do anything real.

## What was genuinely good

A lot. This chapter is the reason I'd keep reading.

- **The opening move** — show the naive algorithm, time it, then say "the number
  that prints is why neural networks did not work for thirty years." Motivating
  an algorithm by making the alternative viscerally painful is the right
  pedagogy. (It would be even better with the correct number.)
- **"Effects along a path MULTIPLY. That is the entire idea."** followed
  immediately by a numerical check. That's the whole chain rule, with no
  calculus notation, and then evidence.
- **The two rules** — "Addition passes the gradient through untouched" /
  "Multiplication swaps" — and then the observation that this is *why*
  `∂L/∂w ∝ x`: "a weight on a large input has more influence, so it gets a
  larger gradient." That last clause turns a mechanical rule into an intuition I
  will keep.
- **The `+=` box** is genuinely first-rate and correctly identifies a bug that
  "produces wrong gradients that still look plausible".
- **The panel on forward vs reverse mode**: "n is billions of parameters and
  m = 1, because the loss is a single scalar. Forward mode would need billions
  of sweeps; reverse mode needs exactly one." That reframes backprop from
  "the algorithm" to "the correct choice for this shape of problem", which is a
  much more useful thing to know.
- **The Linnainmaa history** — reverse-mode AD published in 1970 as a paper about
  rounding error, sixteen years before anyone connected it to networks. Good.

## The exercises

**Ex 1 (why backprop is cheap).** Answer b. Well-written distractors.

**Ex 2 (`+=` vs `=`).** Answer b. Good — this is the chapter's key insight and
the question tests it properly rather than testing recall.

**Ex 3 (predict, `dL/dw` for `z = x*w`, `x=5`, `w=2`, incoming grad 3).**
Answer 15. Correct and quick; tests the "multiplication swaps" rule, which is
the right thing to test.

**Ex 4 (code, write `_backward` for `__add__`).** I ran the real checker.

This is a **well-designed** exercise and I want to say so, because the three
assertions escalate properly:

```python
c = a + b; c.backward()          # catches "did nothing"
x = Value(2.0); y = x + x        # catches "=" instead of "+="
r = (p * q) + p                  # catches it in combination with mul
```

I verified the middle one is the load-bearing test: with `self.grad = out.grad`
instead of `+=`, the first two assertions pass and only the `x + x` case fails,
with the message

> `for y = x + x, dy/dx should be 2.0 (the gradient arrives twice and must add up), got 1.0`

which tells you the rule, the expected value, and what you got. That is a model
failure message. The success text then names exactly what happened
("only that third one would have caught it. Real frameworks test exactly this").

**Prompt information: sufficient** — "addition passes the incoming gradient
through unchanged — to *both* inputs — and gradients accumulate" is almost the
answer, which is arguably too generous, but this is the chapter's punchline so
I'd leave it.

**Difficulty: slightly too easy** given the hint, but the checker is rigorous
enough that it's still worth doing. It's the only code exercise in the course
where I couldn't find a wrong answer that sneaks through.

## Pacing

Right, and the escalation (slow way → chain rule → by hand → engine) is the best
structured sequence in the course. The one place it's too fast is the jump from
the by-hand cell to the 60-line class: closures capturing `out`, a `set` of
parents, and a recursive topological sort arrive together with no warm-up. For
someone told they need to know no Python, that page is a wall.
