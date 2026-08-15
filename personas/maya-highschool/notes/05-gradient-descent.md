# 05 — Loss and gradient descent

The first half of this chapter is the best teaching in the course so far. The
second half contains the single most brutal code cell I've hit. Both things are
true.

## Where I got lost

**1. `∂L/∂w`. The symbol appears and is never mentioned again.**

>     w \leftarrow w - \eta \, \frac{\partial L}{\partial w}
>
> "That is gradient descent, complete. The \eta is the learning rate: how far to
> step."

Look at what that sentence explains and what it doesn't. It explains η. It does
not explain:

- **∂** — a curly d. I have never seen this character. Not once, anywhere.
- **∂L/∂w** as a whole. It looks like a fraction with L on top and w on the
  bottom, which would be "L divided by w", which I'm nearly sure is wrong.
- **←** — an arrow instead of an equals sign. I *think* it means "becomes", i.e.
  the same thing the code does with `w = w - lr * grad(w)`. But an arrow where I
  expect `=` made me stop and wonder if something subtler was being said.

Here's the frustrating part: the chapter has *already told me what this means*,
in plain words, two paragraphs earlier — "how much the loss moves per unit of
weight — is the slope". And the code says `w = w - lr * grad(w)`, which I can
read perfectly. So the concept is fine. It's purely that the formula uses three
notations, explains one of them, and moves on.

One sentence would fix it entirely: "∂L/∂w is just a compact way of writing
`grad(w)` — the slope of the loss with respect to that weight. The curly ∂ means
'we're changing only this one weight and holding the rest still'."

**2. Where did `2 * (w - 1.5)` come from?**

```python
def loss(w):  return (w - 1.5) ** 2 + 0.4
def grad(w):  return 2 * (w - 1.5)
```

The chapter spends a whole (excellent) code cell teaching me to get the slope by
**nudging** — `(loss(w+h) - loss(w-h)) / (2*h)`. I understood that completely. It
is measuring rise over run with a tiny run, which is exactly the slope idea from
Algebra II.

Then the very next cell throws that away and just *asserts* an exact formula for
the slope, with no derivation, no comment, and no acknowledgement that anything
happened. `grad(w) = 2*(w - 1.5)`.

I stared at this for ages. Where does the 2 come from? Where did the `+ 0.4` go?
Why is there a `-1.5` still in there? I checked it numerically against the
previous cell's `slope_numerically` and they agree, so it's *true*, but I have no
idea *why*, and I couldn't produce the equivalent for a different loss function.

I suspect this is calculus and I suspect I'm not supposed to be able to do it.
But then say so! One line — "getting that exact formula is calculus, which we're
deliberately not doing; you could equally use `slope_numerically` here and get
the same answer, just slower" — would have kept me on board. Instead the silence
made me feel like I'd missed a step that everyone else caught.

(Also: the `+ 0.4` vanishing bothered me for ten minutes on its own. Adding a
constant doesn't change the slope, which I can see once I think about it — moving
a whole curve up doesn't tilt it — but that's a genuinely nice fact that goes
unremarked.)

**3. The XOR training cell. This is a wall.**

```python
    d_pred = (pred - Y) * pred * (1 - pred) / len(X)
    d_W2, d_b2 = h.T @ d_pred, d_pred.sum(0)
    d_h  = (d_pred @ W2.T) * (h > 0)
    d_W1, d_b1 = X.T @ d_h, d_h.sum(0)
```

The comment says "(chapter 6 derives every one of these lines)" and I understand
this is a preview. But it isn't just the maths I can't read — it's that almost
every piece of *Python* here is new to me at once:

- `rng.normal(0, 1, (2, 4))` — what are the three arguments?
- `np.zeros(4)`
- `.T` (still never explained, three chapters after first appearing)
- `(h > 0)` used as if it were a number. A comparison producing something you
  can multiply by? That's genuinely startling.
- `.sum(0)` — sum along... what? The 0 is doing something and I don't know what.
- `d_W2, d_b2 = a, b` — two things on each side of one `=`.
- `-=`
- Two statements on one line separated by `;`
- `.ravel()`, `.round(3)`, `float(...)`
- `losses[::20]` — two colons inside brackets

That's twelve unfamiliar things in fifteen lines. Individually each is small.
Together it's the point where I stopped reading the code and started skimming it,
which is the habit this course has otherwise been really good at preventing.

**4. Two things in that cell contradict chapter 4.**

I noticed both and it shook my confidence in my own understanding.

(a) **Chapter 4 said `W @ x` with "one row per neuron".** Here it's `X @ W1`
with the data on the *left*, and `W1` has shape `(2, 4)` for a layer of 4
neurons — so now it's one *column* per neuron. The convention flipped between
chapters with no comment. I spent a while assuming I'd misremembered chapter 4.
I hadn't; I went back and checked.

(b) **Chapter 4 said `# output layer (no bend on the last one)`.** Here the last
layer *is* bent: `pred = 1 / (1 + np.exp(-(h @ W2 + b2)))`. That's the sigmoid
formula from chapter 3, appearing on the output with no mention, no name, and no
explanation of why the rule from last chapter no longer applies.

Both of these are the kind of thing where a beginner concludes "I don't
understand this" when actually the book changed its mind.

**5. The nested conditional expression.**

```python
direction = "decrease w" if s > 0 else "increase w" if s < 0 else "stop"
```

I can just about parse an `if/else` written on one line. Two of them chained is
past me — I couldn't tell you what happens when `s` is exactly 0 without
squinting for a minute. This is in an *explanatory* cell whose whole job is to
make the slope idea obvious, so the fancy syntax is working against the lesson.

**6. `1e-5`.**

`def slope_numerically(w, h=1e-5)` — I've met scientific notation in science
class so I got there (0.00001), but I've never seen it in code, and I didn't know
Python function arguments could have default values either. Two small new things
in one line.

**7. The papers list is mangled.**

> "1847Méthode générale pour la résolution des systèmes d'équations
> simultanéesAugustin-Louis Cauchy"

Year, title and author are jammed together with no spaces. Small thing, but it
made me think the page was broken.

## Words I didn't know

- ∂ (partial derivative symbol) — completely new, never explained
- ← (assignment arrow)
- η / "eta"
- MSE / mean squared error (the expansion is given in a comment, which is good)
- "the minimum" / "local minimum" (used in the figure bullets — "which minimum
  you fall into" — before it's defined)
- tangent ("the dashed line is the tangent") — I've heard "tangent" in geometry
  as a line touching a circle. Its use here for "a line with the same slope as
  the curve at a point" is related but not obviously the same thing to me.
- diverge / divergence ("the readout reports divergence")
- saddle
- contour map (I've seen these in geography! but it isn't connected to that)
- momentum, Adam ("it is why momentum and Adam exist" — named twice in the main
  text, not just Under the hood, with no explanation of what they are)
- SGD / stochastic / minibatch (Under the hood, and in the section title)
- convex, Lipschitz, condition number, curvature, unbiased estimate (Under the
  hood — a total wall, closed it after two lines)
- `rng`, "seed", "normal" (as in `rng.normal`) — a normal distribution is
  presumably a thing, I don't know what
- "generalise badly"

## Where I had to re-read

- The loss formula. `L = \frac{1}{n}\sum_{i=1}^{n} (\hat{y}_i - y_i)^2`. The Σ
  now has *limits* on it (i=1 at the bottom, n on top), which is more notation
  than chapter 2's version had, and it's still never been taught. I decoded it
  only by reading the code cell underneath first and matching it up:
  `np.mean((pred - actual) ** 2)`. Reading the code first and the formula second
  is now my standard strategy for this course, which I think tells you something.
- "The slope is positive on the right of the minimum and negative on the left."
  Two passes. Then I drew the parabola myself with the vertex at 1.5 and it was
  suddenly obvious — going uphill to the right means positive slope. I knew this
  from graphing parabolas in Algebra II and nobody told me I already knew it.
- The four surfaces in the two-weight figure, twice. Worth it.

## What actually clicked

Genuinely a lot. The core of this chapter is the clearest thing in the course.

- **"collapse 'how badly is this model doing?' into a single number, called the
  loss. Lower is better; zero is perfect."** Clean, complete, no jargon. And
  starting with *measuring wrongness* before *fixing it* is the right order.
- **Why we square.** "it makes every error positive (so +2 and -2 don't cancel
  out), and it punishes big mistakes far more than small ones", followed
  immediately by `error of 0.1 costs 0.01 / error of 1.0 costs 1.0 -- 100x more,
  not 10x`. That's a design decision *justified with a number I can check*. I
  understood why someone chose squaring instead of just being told they did. More
  of this please — it's the difference between learning a fact and learning why
  anyone would want the fact.
- **`slope_numerically`.** This is the best code cell in the course. It computes
  a slope by literally nudging the input and seeing how much the output moved.
  That is rise over run, which I have done a hundred times in Algebra II, and
  it means I now believe I could compute a slope for *any* function without
  knowing any calculus. That's an enormous confidence boost. (It would be even
  better if it said "this is just rise over run with a very small run" out loud —
  I got there myself but the connection to what I already know was left on the
  table.)
- **"The slope always points UPHILL. So to go downhill: move the OPPOSITE way.
  That single sentence is gradient descent."** Perfect. I could explain gradient
  descent to a friend right now, from this one sentence, and I could not have
  done that an hour ago.
- **The `w = w - lr * grad(w)` line with the comment `# <-- the whole algorithm,
  one line`.** Seeing the entire idea as one readable line of Python, after being
  told it's the thing everything else is built on, is a great moment.
- **`lr = 1.1` making it explode.** "This is not a rare edge case; it is the
  single most common way a training run dies." I love that the course tells me
  the failure modes and lets me cause them. Breaking it on purpose taught me more
  than the working version.
- **The four surfaces.** Bowl / narrow valley / bumpy / saddle. "Where you begin
  decides which minimum you fall into" is a striking, slightly unsettling fact
  about how these things are built. And the narrow valley zig-zag makes the
  learning-rate tradeoff *visible*: you can't step big because of one direction,
  and you need to step big because of the other.
- **"Notice the steps get smaller near the bottom without anything telling them
  to: the slope itself is shrinking."** This is a lovely observation and it made
  the whole thing feel less like a hack.
- **"A billion dimensions... the arithmetic is unchanged."** Honest, and it
  answers a question I'd been carrying since chapter 2 about not being able to
  picture high dimensions. "You can't draw it, but you don't need to" is exactly
  the permission I wanted.
- The cliffhanger — "how do you get the slope for a billion weights without
  nudging each one separately?" — is a genuinely good question that I would not
  have thought to ask, and now I want the answer. Best chapter-ending in the
  course.

## Questions I still have

1. What is ∂ and how is it different from a normal fraction?
2. Where does `2 * (w - 1.5)` come from? Is there a rule, and can I learn it, or
   is it out of scope for me?
3. If `slope_numerically` works and is so simple — why not just use it for
   everything? The chapter ends by saying nudging a billion weights one at a time
   is too slow, so I *think* the answer is "speed, and only speed". But that
   means backprop is an optimisation, not a new idea? Is that right?
4. How do you pick a learning rate in real life? Just try numbers until it
   doesn't explode? Is there a better way?
5. On a bumpy surface, how do you know if the minimum you landed in is a good
   one? You can't see the whole landscape.
6. What are momentum and Adam? They're named in the main text as if I should
   know them.
7. The loss for XOR went down, but did the network get the *right answers*? Loss
   0.001 and "correct" aren't obviously the same thing.
8. In the XOR training cell, `W1` starts random but `b1 = np.zeros(4)` starts at
   exactly zero. Why is it OK for the biases to all start the same when the
   weights have to be random? (I only know weights must be random because I
   skimmed the Under the hood in chapter 4.)
9. 4000 steps for XOR — four data points and a network with about 17 numbers in
   it. Real models have billions of numbers. How is that not impossible?

## The exercises

**Exercise 1** — why subtract the gradient rather than add it?
**b** ("the gradient points in the direction of steepest increase, and we want to
decrease the loss"). Completely confident. The code comment literally says "The
slope always points UPHILL. So to go downhill: move the OPPOSITE way." This is a
good exercise because it tests the one sentence that matters.
(d) is a nice distractor — "it's just a convention" is exactly the kind of thing
I'd have believed a week ago.

**Exercise 2** — loss rises to `inf`, what do you try first?
**b** (lower the learning rate). Confident, because I *made this happen myself*
by setting `lr = 1.1`, and the text says it's the most common way training dies.
This is the exercise I'm most sure of in the whole course so far, precisely
because I caused the bug on purpose first.

**Exercise 3** — implement `descend(grad, start, lr, steps)`.
**Yes, I think I can actually write this one**, and it's the first code exercise
where I feel that. The demo loop is right there and does nearly this.

```python
def descend(grad, start, lr, steps):
    w = start
    path = [w]
    for i in range(steps):
        w = w - lr * grad(w)
        path.append(w)
    return path
```

My reasoning on the length: start goes in before the loop, then one appended per
step, so `steps=3` gives 1 + 3 = 4. Matches what the exercise says. I'm about
85% confident. My remaining worry is whether `path = [w]` and then reassigning
`w` accidentally changes what's in the list — I'm not sure how that works in
Python. (In chapter 4 I was worried about reassigning `x` in a loop too. Nobody
has told me the rule for this and I keep bumping into it.)

Passing `grad` in as an argument would have thrown me completely if chapter 3
hadn't done the same trick with `activation`. So that pattern *did* stick, even
though it was never explained — I just got used to it.

## Did I want to keep going?

Yes, badly — "how do you get the slope for a billion weights at once" is the best
question anyone has asked me all week, and I want the answer.
