# 03 — The neuron

Best chapter so far in terms of *ideas*. Worst chapter so far in terms of Python
that nobody taught me.

## Where I got lost

**1. `lambda`. This stopped me dead.**

```python
relu = lambda z: np.maximum(0, z)
```

I have done a few weeks of Python. I know `def name(x):` and I know you call it
with `name(3)`. I have never seen the word `lambda`. It's not explained, not
commented, and it appears in the *first* code cell of the chapter, on line 8.

I eventually decided it must mean "this is a function called relu that takes z
and gives back np.maximum(0, z)" — by comparing it to `def step(z)` in the later
cell, which is written the normal way and does a similar job. But I had to jump
forward in the chapter to work that out, and I'm still not sure why the same
chapter writes one function with `def` and one with `lambda`. If there's no
reason, please just use `def` twice.

**2. Passing a function into a function.**

```python
def neuron(x, w, b, activation):
    z = x @ w + b
    return activation(z)
...
print("output =", neuron(x, w, b, relu))
```

That last line passes `relu` — no brackets — as an *argument*. In my class,
arguments were numbers and strings. A function being a value you can hand to
another function is a genuinely new idea and it goes past without a single word
of comment. And then inside, `activation` (a parameter name) gets *called* with
`activation(z)`.

I did get there in the end, and honestly it's kind of a cool idea. But it took a
long time and it wasn't mentioned, which made me think I was supposed to already
know it.

**3. "A single neuron can only cut its input space with one straight line."**

This is the sentence I most want fixed, because I think it's important and I
*nearly* got it.

The neuron takes numbers in and gives one number out. Where's the line? I know
`y = mx + b` from Algebra II — that's a line, and `z = x @ w + b` looks
suspiciously similar, so I suspect that's the connection. But nobody says so.

What I think is going on, and I'm about 60% confident: if you have two inputs x0
and x1, then `w0·x0 + w1·x1 + b = 0` is an equation you could rearrange into
`x1 = mx0 + c`, which *is* a line — and the neuron fires on one side of it and
not the other. If that's right, then showing me that rearrangement — literally
solving `1·x0 + 1·x1 − 1.5 = 0` for x1 to get `x1 = −x0 + 1.5` — would make the
whole XOR argument obvious instead of mystical. It's about four lines of algebra
that I can definitely do, and it's the exact algebra I've been trained in. It
feels like a wasted opportunity.

Right now, "cut its input space with one straight line" is the load-bearing idea
of the last third of the chapter, and it's asserted rather than shown.

**4. "you can prove, in one line of algebra, that the whole tower collapses to a
single layer."**

I can't. That's the thing. The one line of algebra is in the Under the hood panel
and it's `y = W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2)` — capital
Ws, which are matrices, which I still don't know.

So the most important claim in the chapter ("this is why you need the squash") is
supported by a proof I'm locked out of. And being *told* I could prove it in one
line, when I can't, is a small kick.

What would have worked: do it with plain numbers and no matrices. "Layer one:
h = 2x + 1. Layer two: y = 3h − 4. Substitute: y = 3(2x + 1) − 4 = 6x − 1. That's
still a straight line. Two layers bought you nothing." That's Algebra II. I could
follow it, check it, and *believe* it. Then tell me it works the same way for
many inputs.

**5. "does not squash gradients toward zero for large inputs the way sigmoid
does."**

"Gradients" is used four times in this chapter (plus all over the Under the hood
panel) and it's never defined. I know chapter 6 is coming. But exercise 2 then
*tests* me on gradient behaviour, so it's not really optional vocabulary.

**6. f-string format specifiers.**

```python
print(f"{x} -> z={z:5.1f} -> {step(z):.0f}")
```

`:5.1f` and `:.0f` — never seen. I can guess it's about decimal places from
context. Minor, but it's another small "you're supposed to know this" moment, and
they add up.

## Words I didn't know

- `lambda`
- "non-linear" / "non-linearity" — used in bullet 3 and in the Under the hood
  title. I can half-guess "not a straight line" from the context ("The bend is
  the point"), which is actually a good rescue, but the word arrives first.
- "activation function" — appears in the figure's interaction list before the
  prose names it
- ReLU, sigmoid, tanh — all three named in the figure list before any of them is
  explained. I have never heard of tanh in my life and after reading the chapter
  I still only know it's a squiggly line between −1 and 1.
- gradient / "squash gradients toward zero"
- "expressive power" (Under the hood)
- "fire" — as in "how eager the neuron is to fire". I worked it out but it's
  biology jargon dropped in without a nod.
- `np.linspace`, `.tolist()`
- `np.maximum` vs `max` — is `np.maximum(0, z)` different from `max(0, z)`? Not
  said.
- "vanishing gradient problem", "induction", "variance", "GELU", "universal
  approximation theorem" (all Under the hood — fine, but I peeked and it was a
  wall)

## Where I had to re-read

- The three opening bullets. First pass I didn't realise they were *steps in
  order* — I read them as three separate facts about neurons. The formula
  `f(Σ x_i w_i + b)` underneath is what told me they were sequential, once I
  decoded it. Numbering them 1/2/3, or writing "first... then... finally...",
  would fix that instantly.
- The whole "Why squash at all?" section, twice. Second pass I got the *shape* of
  the argument (no bend → layers pointless) even though I couldn't verify it.
- The AND gate cell — twice, but that's on me, and it was worth it.

## What actually clicked

This chapter has the best single explanation in the course so far.

- **"The bend is the point... It needs to not be straight."** That's it. That's
  the whole idea, in six words, and it's memorable. I will not forget this.
  Also "it doesn't need to be smooth, or bounded, or biologically plausible" —
  telling me what *doesn't* matter is unexpectedly clarifying, because it stops
  me hunting for hidden significance.
- **The AND gate.** This is the moment the neuron stopped being abstract. I
  traced all four rows by hand:
  - (0,0): 0 + 0 − 1.5 = −1.5 → not > 0 → 0
  - (0,1): 0 + 1 − 1.5 = −0.5 → 0
  - (1,0): −0.5 → 0
  - (1,1): 1 + 1 − 1.5 = +0.5 → 1
  It works! And then "make it OR by changing ONE number" — I got it before
  reading on (you need the bar at 0.5 so a single 1 clears it). That was the best
  five minutes I've had in this course. **A neuron is a thing that checks whether
  a weighted total clears a bar.** That sentence is doing more for me than any
  formula.
- **"the bias sets the bar the sum has to clear"** — perfect. Best definition of
  bias I can imagine. Much better than "a fixed nudge up or down" earlier in the
  chapter, which I didn't understand until I hit this comment.
- **"Set a weight to zero. That input stops mattering entirely — the neuron has
  learned to ignore it."** Instantly intuitive, and it made "weight" mean
  something ("how much I care about this input") rather than being a scary word.
- **XOR.** I drew the four points on graph paper: (0,0) and (1,1) want one
  answer, (0,1) and (1,0) want the other. I tried for about ten minutes to draw a
  single straight line separating them and it is genuinely impossible — they're
  diagonal from each other. Proving something to myself with a pencil felt
  amazing. And "This limitation, published in 1969, largely stalled the field for
  a decade" is a great hook.
  (Note that I could only do this because I *assumed* the "line" was in the
  x0-x1 plane. The chapter never said that. See problem 3 above — I got the
  payoff by guessing the setup.)
- "Real trained networks are full of near-zero weights" — a nice concrete fact
  that makes the toy feel connected to the real thing.

## Questions I still have

1. Where *is* the straight line, exactly? Is it in a graph of x0 against x1? Can
   I draw it for the AND neuron? (I think it's x1 = −x0 + 1.5, and if so, please
   just print that.)
2. What is a gradient? It's mentioned constantly and it's clearly the key to
   everything.
3. Why does ReLU's flat half not throw away information? Half of every input is
   just... deleted. How does that not lose things?
4. If a neuron can be "dead", how would you ever know? Does anyone check?
5. Where do the weights come from in a real network? The AND gate was hand-wired
   by a person. The chapter says "Before neurons learned anything, people wired
   them by hand", which implies they learn them now — but how?
6. Is there one activation function per neuron, or one per layer, or one for the
   whole network?
7. `tanh` — what does it stand for and what's it for? Sigmoid at least has a
   formula I saw (`1/(1+np.exp(-z))`), tanh is just `np.tanh` which explains
   nothing.
8. If sigmoid is bad because of the gradient thing, why does it still exist?

## The exercises

**Exercise 1** — "Why does a neuron need an activation function at all?"
I'd pick **b** ("Because without a bend, stacking layers gains you nothing").
Confident. The chapter says this in bold in a callout box, so it's hard to miss.
(a) is wrong because ReLU isn't between 0 and 1 — the chapter explicitly says
it's "unbounded above", which was actually a useful thing to have read.
(c) I can't evaluate at all, because I don't know what "differentiable" means or
what gradient descent is — so it *might* be true for all I know. I'd rule it out
only because (b) is the thing the chapter shouted at me. That's not really
understanding, that's test-taking.

**Exercise 2** — dead ReLU.
I'd pick **b** ("outputs 0 and stops learning entirely — it is 'dead'").
Confident, but *only* because the interactive figure's bullet said "a neuron
stuck at zero also stops learning" and the Under the hood said "The unit is
dead". I'm pattern-matching on the word "dead", not on understanding *why* zero
gradient means no learning — I don't know what a gradient is. If the wording had
been different I'd have been guessing between (a) and (b).

**Exercise 3** — set `b` so the neuron computes OR.
**Yes, I can do this: `b = -0.5`.**
Reasoning: OR must fire when the sum is 1, so the bar has to sit below 1 and
above 0. −0.5 puts it at 0.5. Check: (0,0) → −0.5, off. (0,1) → 0.5, on.
(1,1) → 1.5, on. Correct.

One complaint though: **the chapter gives away the answer before the exercise.**
The paragraph right after the AND cell says "Change the bias to -0.5 and it
becomes OR." Then the exercise asks me to do exactly that. I'd already read the
answer, so I can't tell whether I'd have got it cold. (I think I would have — I
did solve it from the `# Now make it OR` comment before reading on — but the
exercise itself is spoiled.) Either move that paragraph after the exercises, or
make the exercise NAND or something else.

## Did I want to keep going?

Yes — the AND gate made me feel clever, and I now really want to know what a
gradient is because the chapter keeps dangling it.
