# 04 — Networks and the forward pass

This is where I fell off. Not because the *ideas* were too hard — the XOR walk-
through is brilliant — but because one specific piece of machinery was skipped
entirely and everything after it is built on top of it.

## Where I got lost

**1. What a matrix multiply actually *does*. This is the big skip.**

> "Stack those rows and you have a matrix — and computing the whole layer becomes
> a single matrix multiply."

```python
W = np.array([[ 1.0,  1.0],
              [ 1.0,  1.0],
              [-2.0,  0.5]])
z = W @ x + b                      # all three neurons at once
```

Here is my problem, precisely.

In chapter 2 I was taught what `@` means, and I was taught it *well*: "multiply
each pair of matching numbers; add up the results", with an explicit for-loop
next to it. I trusted that. I could do it by hand.

Then in chapter 4, `@` is used on things of **different sizes**. `W` has three
rows of two numbers. `x` has two numbers. There are no "matching pairs" — six
numbers on one side, two on the other. The definition I was given does not apply
and **the chapter never gives me a new one.** It just says "becomes a single
matrix multiply" and moves on, as if "matrix multiply" is a thing I've heard of.

I did eventually reverse-engineer it, and I want to write down my guess so
someone can tell me if I'm right: I think `W @ x` does the chapter-2 dot product
**once per row of W**, and collects the three answers into a list of three
numbers. So:

- row 0: 1.0×1.0 + 1.0×0.5 = 1.5
- row 1: 1.5
- row 2: −2.0×1.0 + 0.5×0.5 = −1.75

then add `b = [0.0, -1.0, 0.3]` giving `[1.5, 0.5, -1.45]`.

If that's right — and the comment "one row per neuron" hints that it is — then
saying *that sentence out loud* is all that was needed. "A matrix multiply is
just one dot product per row. That's it." One line. Instead I spent twenty
minutes and I'm still not certain.

And this chapter is the one place where the course's own excellent habit — show
the explicit for-loop next to the short version — is *not* used, and it's exactly
the place I needed it most.

**2. The operands silently swapped order.**

Chapter 2: `q @ k`. Chapter 3: `x @ w + b`. Chapter 4: `W @ x + b`.

The input used to be on the left. Now it's on the right. Nobody mentions this. In
chapter 2 order clearly didn't matter (multiplying pairs and adding is the same
either way — I checked). So I assumed order never matters, and then chapter 4
flipped it for no stated reason, which made me think I'd misunderstood something.

Does `x @ W` give the same answer as `W @ x`? I genuinely don't know, and I'd
guess "no" only because the sizes look wrong when I try it. This needs one
sentence: "note the order matters now, and here's why."

**3. `.shape` and the trailing comma.**

```python
print("shapes :", W.shape, "@", x.shape, "->", z.shape)
```

`.shape` is never explained. Running it, `x.shape` prints `(2,)` — a bracket, a
2, a comma, and nothing after the comma. That looks like a typo or a bug. Is it a
list with a missing item? A two-by-nothing? This is exactly the sort of small
weirdness that makes a beginner think the code is broken and stop.

And then **exercise 2 tests me on shapes**, which were only ever demonstrated by
a print statement, never taught.

**4. The figure introduces a whole vocabulary of things that don't exist yet.**

> "A square plot of a two-dimensional dataset, with points coloured by class and
> the background shaded by which class the network predicts there... A readout
> gives the parameter count and the percentage of training points currently
> classified correctly."

Up to now, a network has been a thing that takes numbers and returns a number.
Suddenly there are: classes, a dataset, training points, predictions, correctness
percentages, and a "decision boundary". Nobody has told me that the network is
supposed to be *guessing a label for each dot*, or where the "right answer" comes
from, or what makes a prediction "correct".

I pieced it together — I think each dot has a colour that is the true answer, the
network guesses a colour for every point on the whole square, and the
"% correct" counts how often it agrees on the dots. But that's me constructing
the entire idea of supervised learning by myself, from a figure caption, one
chapter before the course apparently intends to introduce it.

**5. "The next two chapters are about not using chance."**

Great line, but it means I have to sit through a whole interactive figure whose
central concept (training, being right, being wrong) hasn't been introduced.

**6. `\hat{y}`.**

>     h = f(W_1 x + b_1), \qquad \hat{y} = W_2 h + b_2

The little hat over the y. Never explained. I'm guessing it means "the guess"
rather than "the truth" — that's the only thing that makes sense — but again,
guessing.

(Same note as chapter 2: in the version I'm reading these come out as raw
`\hat{y}` and `\qquad`, so if the maths ever fails to render this is unreadable.)

**7. The Under the hood panel is now completely out of reach.**

`\sum_{i=0}^{d}\binom{n}{i}`, "hyperplane", "polynomial in n, exponential in
depth", "He initialisation", "variance 2/n_in". I read the first sentence and
closed it. Which is fine! Except the *last* part of it — "Set all weights to zero
instead and every neuron in a layer computes the same thing and receives the same
gradient forever" — sounds like something I actually want to know, and it's
buried behind two paragraphs of notation. Some of the buried content is beginner
content.

## Words I didn't know

- matrix multiply (the operation — the word "matrix" is defined, the *operation*
  isn't)
- element-wise ("ReLU, applied element-wise")
- `.shape`
- `dtype=float`
- ŷ (y-hat)
- decision boundary (in the chapter subtitle *and* the figure, never defined —
  the caption "the line is where it is exactly undecided" is actually a decent
  definition but it arrives after two other uses)
- class / classified / classification
- dataset, training data, training points
- seed / random seed
- parameter, parameter count ("A hundred-billion-parameter model" — I've heard
  "parameters" in news articles about AI and I still don't know if it means
  weights, or weights + biases, or something else)
- piecewise-linear
- "fold" (as in "each hidden ReLU unit adds one fold") — I sort of like this word
  but it's metaphorical and undefined
- hidden layer / hidden neurons — "hidden" is used from the first code cell
  (`h = ...`, "hidden :") but never explained. Hidden from *what*? From me?
- logits, regression, softmax, He initialisation, hyperplane, symmetry breaking
  (Under the hood)

## Where I had to re-read

- The whole "A layer is a matrix" section — four or five passes, and I only got
  it by inventing the row-by-row rule myself. See above.
- The `forward` function:
  ```python
  W1, b1, W2, b2 = params
  ```
  Four names on the left of one `=`. I've never seen that. I worked out it must
  be unpacking the tuple in order, but the first read I thought it was a typo.
- Two passes on realising that the "forward pass" code cell and the "XOR solved
  by hand" code cell **contain the same network**. Same W1 `[[1,1],[1,1]]`, same
  b1 `[0,-1]`, same W2 `[[1,-2]]`. The first cell prints XOR's answers and never
  says so; the second cell presents them as a new revelation. I sat there going
  "wait, haven't I already seen this?" and lost confidence that I was reading
  carefully. Either merge them or say "you already ran this — look what it was
  doing".

## What actually clicked

Real credit here, because the core of this chapter is superb.

- **"Multiply. Bend. Multiply. Bend. A hundred-billion-parameter model is this,
  with bigger matrices and more of them."** This is the second-best sentence in
  the course after "guess what comes next". It gave me a mental model of a giant
  model that I can actually hold in my head, and it made the size of real models
  feel less mystical.
- **The XOR table.** I traced every row by hand and it worked:
  | x0 x1 | h0 = x0+x1 | h1 = relu(x0+x1−1) | out = h0 − 2h1 |
  |---|---|---|---|
  | 0 0 | 0 | 0 | 0 |
  | 0 1 | 1 | 0 | 1 |
  | 1 0 | 1 | 0 | 1 |
  | 1 1 | 2 | 1 | 0 |
  That last row is *magic*. h1 sits at zero doing nothing for three rows, then
  wakes up on the fourth and gets subtracted twice, knocking 2 down to 0.
  **This is the moment I understood why you need more than one layer.** The
  chapter 3 cliffhanger paying off exactly as promised is really satisfying
  course design, and the ReLU is doing visible work here — without the `max(0,·)`
  on h1, row (0,1) would give h1 = 0 and h1 = −1 and the whole thing breaks. I
  checked that myself and it felt great.
- **"Two crude detectors, combined, produce something neither could express
  alone — and that is, in miniature, the entire reason depth works."** Yes. I get
  it. That sentence earned its place.
- **"This is why GPUs matter... this exact operation is what graphics hardware
  was already built to do."** I'd always wondered why AI needs graphics cards.
  One sentence, question answered, and it's a nice reward for sitting through the
  matrix section.
- **"Almost every one of these is bad: Press randomise twenty times and count how
  many look right. That ratio is the actual problem in machine learning."**
  Excellent. It sets up the next chapter by making me *feel* the problem instead
  of being told about it. This is the best-motivated cliffhanger so far.
- The instruction "set hidden neurons to 0 and press randomise a few times... No
  amount of luck produces a curve, because the architecture cannot represent
  one." Concrete, testable, memorable.

## Questions I still have

1. **Is `W @ x` just "one dot product per row of W"? Please confirm.** Everything
   downstream depends on this and I'm running on a guess.
2. Does the order matter — is `W @ x` different from `x @ W`?
3. Why does `x.shape` print `(2,)` with that dangling comma?
4. Why is there no bend on the last layer? The comment says `# output layer (no
   bend on the last one)` but doesn't say why. (The Under the hood explains it,
   but in terms of "logits" and "regression" which I don't have.)
5. What is a "parameter"? Is a 100-billion-parameter model one with 100 billion
   numbers in its Ws and bs?
6. Why is the middle layer called "hidden"?
7. In the figure, where do the dot colours come from? Who decides the right
   answer?
8. If random weights are almost always bad, and there are billions of them —
   how does anything ever find a good setting? (I know this is chapter 5's job.
   But I want to record that I *want* to know, which means the setup worked.)
9. Can a network have layers of different sizes — like 2 inputs, 8 hidden, 3
   hidden, 1 out? The code only shows equal-ish ones and exercise 3 implies yes.

## The exercises

**Exercise 1** — why does 0 hidden neurons never give a curve?
I'd pick **b**, but unhappily, and I want to flag a problem with the option's
wording. It says the network "computes W·x + b **and then squashes it**". But the
chapter's own `forward` code says `# output layer (no bend on the last one)` —
so with no hidden layer there's *no squash at all*. The correct answer contains a
statement the chapter contradicts.

I'd still pick (b) because it's the only one that mentions the real reason
(straight in, straight out), and because (a) and (d) are clearly wrong — (a)
because the figure explicitly says no amount of luck helps, (d) because XOR being
non-separable is about a *straight line*, not about the data. (c) — "ReLU can
only produce straight lines" — actually confused me for a while, because ReLU
*is* two straight pieces, so it's half-true, and with 0 hidden neurons ReLU isn't
even in the picture. If I were rushing I might well have picked (c).

**Exercise 2** — W is (6, 3), input is length 3, how long is the output?
**6.** I'm fairly confident, but I want to be honest about *how* I got it: I
pattern-matched off the print statement in the first code cell, which showed
`(3,2) @ (2,) -> (3,)` — first number of W wins. I did not reason it out from any
rule, because no rule was given. If the example had happened to be square (2,2)
I'd have had nothing to copy and I'd have been stuck.

Reasoning it *properly* would go: one row per neuron, 6 rows means 6 neurons,
each neuron makes one number, so 6 numbers out. That reasoning is available and
lovely — and it's exactly the sentence the chapter didn't write.

**Exercise 3** — write `forward(x, layers)` for any depth.
**No, I could not write this correctly.** Two things beat me:

- Getting `W` and `b` out of each pair. I've seen `W1, b1, W2, b2 = params` in
  this chapter so I'd try `for W, b in layers:` and hope. I'd have about 50%
  confidence.
- "Apply ReLU after every layer except the last one." I don't know how to say
  "except the last one" in a for-loop. I know how to loop over things. I don't
  know how to know *which iteration I'm on*, or how to loop over all-but-the-last.

Here's my honest attempt:

```python
def forward(x, layers):
    for W, b in layers:
        x = W @ x + b
        x = np.maximum(0, x)     # <- but this bends the last one too, which is wrong
    return x
```

I know that's wrong and I know *why* it's wrong, and I can't fix it. That's a
frustrating place to be left. Reassigning `x` inside the loop was also a leap I
wasn't sure was allowed — nothing in the course has shown a variable being
overwritten with its own transformed value in a loop, and it feels illegal even
though I think it works.

## Did I want to keep going?

Yes, but this is the first chapter where I finished feeling like I was faking it
— I can retell the XOR story perfectly and I still can't tell you what `@` does.
