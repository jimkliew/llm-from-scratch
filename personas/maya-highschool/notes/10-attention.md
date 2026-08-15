# 10 — Attention

The finish line from chapter 1. The Q/K/V idea landed — I understand what
attention is *for* and roughly what it *does*. But chapter 1 promised "You will
understand every symbol of this by chapter 10", and I want to check that promise
honestly, symbol by symbol, because it isn't quite kept — and it fails on exactly
the two symbols nobody ever taught me.

## Where I got lost

**1. `.T` — never explained, and it's in the most important line in the course.**

```python
scores = Q @ K.T / np.sqrt(d_k)
```

`.T` first appeared in chapter 5 (`h.T @ d_pred`), again in chapter 6's Under the
hood, and now here, in the line the entire course has been building towards. It
has never been defined. Not once. Not in a comment, not in prose, not in a
callout.

I know the word "transpose" only because chapter 1's preview mentioned nothing
and I looked at the letter T and guessed. I do not know what it does to a grid of
numbers. I can't compute `K.T` by hand. So I cannot compute the most important
line in the course by hand, which was the thing I was promised.

**2. `@` between two matrices is a different operation again, and it's never
introduced.**

- Chapter 2: `q @ k`, two lists → one number. Taught properly, with a loop.
- Chapter 4: `W @ x`, grid times list → list. Not taught; I guessed "one dot
  product per row".
- Chapter 10: `Q @ K.T`, grid times grid → grid. Not taught at all.

Also `X @ W_q` where X is (5, 8) and W_q is (8, 4). That's a third distinct
behaviour of the same operator, and by now I'm just accepting that `@` means
"some multiplication happens and the shapes work out". Which is exactly the "and
then magic happens" the orientation chapter promised wouldn't be here.

This is the single biggest structural problem in the course for me. `@` is used
in every chapter from 2 onwards and it silently means three different things.

**3. `d_k` is never defined in words.**

`d_k` appears in chapter 1's preview, in chapter 2's "Where this is going" box,
and throughout chapter 10, including in the formula and in exercise 3. The only
definition anywhere is `d_k = K.shape[-1]` in code, which requires knowing
`.shape` (never taught) and `[-1]` (negative indexing, never taught).

Working backwards I *think* it means "how many numbers are in each key vector".
The chapter title-drops "d_model, d_k = 8, 4" in a later cell which supports
that. But this is a symbol in the headline formula and I had to infer it.

**4. The figure's alt text is broken.**

> "A real model learns these instead, and its dimensions have no such tidy
> names — but the arithmetic is identical.the 0.0 0.0 0.0 0.0 2.2 0.0 0.0 0.0
> cat 2.4 0.0 0.0 0.0 0.0 0.0 0.8 0.0 mouse 2.3 0.0 0.0 ..."

A table has been flattened into the middle of a sentence with no break — "the
arithmetic is identical.the 0.0 0.0..." runs together. On first read I thought
the text had been corrupted. I eventually worked out it's a table of the
hand-written vectors (the=[0,0,0,0,2.2,0,0,0] and so on), and once I did that it
was actually really useful — "cat is mostly animal with a little thing" is
checkable against the numbers. But I nearly skipped it as garbage.

**5. The whole √d_k justification is out of reach.**

> "The dot product of two random d-dimensional vectors has variance d, so its
> typical magnitude grows like √d."

I don't know what variance is. `raw.std()` is standard deviation, which I've
half-heard of. So the *reason* for the most arbitrary-looking part of the formula
is stated in terms I don't have, in the main text (not the optional panel).

What I *can* follow, and what does work:
- the printed output showing spread growing with d_k
- `softmax of large scores: [0.98, 0.018, 0.002, 0.0]` vs after scaling
- and the chain "one token takes essentially everything and the others get ~0. A
  weight of ~0 means a gradient of ~0, so the model stops learning."

That last chain is great and I follow every link of it. So the *consequence* is
teachable at my level and the *cause* isn't. I'd have been happy with: "big
numbers in, softmax picks one winner, winner-takes-all means everything else gets
zero gradient and dies. Dividing by √d_k keeps the numbers small. Why √d_k
specifically is in the panel."

**6. Why does −∞ become a weight of exactly zero?**

> "Every position above the diagonal is forced to −∞ before the softmax, which
> makes its weight exactly zero."

I can *accept* this but I can't *see* it. It requires knowing that e^(−∞) = 0,
and I've only just been told (by inference, in chapter 9) what e even is. One
clause — "because e to a very large negative power is essentially zero" — closes
it.

Also `-np.inf` as an actual value you can put in an array is a startling idea in
itself.

**7. Two different random APIs in one chapter.**

`rng = np.random.default_rng(0)` in one cell, `np.random.seed(0)` +
`np.random.randn(...)` two cells later. Chapters 5 and 6 used the first style.
I assume they do the same thing but I can't tell, and inconsistency in a course
this careful makes me wonder if I've missed a distinction.

**8. Dense numpy in the "complete" cell.**

`np.triu`, `np.ones_like`, `.astype(bool)`, `np.where`, `axis=-1`,
`keepdims=True`, `K.shape[-1]`. Seven things I can't read in a nine-line function
that's presented as the payoff of the whole course. The English comments carry me
through the *logic* — scores, mask, softmax, blend — but I'm reading a
description, not code.

## Checking chapter 1's promise, symbol by symbol

Chapter 1 said: "You will understand every symbol of this by chapter 10."

```python
scores  = Q @ K.T / np.sqrt(d_k)
scores  = scores + causal_mask
weights = softmax(scores)
output  = weights @ V
```

| symbol | do I understand it? |
|---|---|
| `Q`, `K`, `V` | **Yes.** Query/key/value, and what each is for. This is a real win. |
| `softmax` | **Yes.** Chapter 9 taught it properly. |
| `np.sqrt` | Yes (guessed in chapter 1, confirmed). |
| `causal_mask` | **Yes, conceptually.** Don't look at the future, and I know why. |
| `weights` | Yes — proportions that sum to 1. |
| `d_k` | **Half.** Inferred, never stated. |
| `@` | **No.** Three different behaviours, never taught after chapter 2. |
| `.T` | **No.** Never explained anywhere in ten chapters. |

Six and a half out of eight. Honestly that's much better than I expected in
chapter 1, and I want to say so. But the two failures are both *notation that was
never taught*, not concepts that were too hard — which makes them the most
annoying kind of failure, and the most fixable.

## Words I didn't know

- transpose / `.T`
- variance (main text), standard deviation / `.std()`
- `d_k`, `d_model` (used, never defined in prose)
- identity / "the projections are the identity" — I think this means "don't
  change anything", but "identity" as a name for that is new
- projection / "project X into three different spaces" — chapter 2 used
  "projection" to mean a shadow of one arrow onto another, which is a *completely
  different* meaning, and both appear in the same course with the same word. I
  spent a while trying to connect them.
- saturates
- causal (as an adjective for a mask)
- attention head / "the interpretable heads people find in trained models" —
  "heads" appears twice with no definition (the multi-head chapter isn't written)
- permutation-invariant, attention sinks, O(n²), RNN, hidden state,
  parallelised, FlashAttention, sliding-window, linear attention (Under the hood)
- `np.triu`, `np.ones_like`, `.astype`, `np.inf`, `axis=-1`, `keepdims`,
  `.shape[-1]`

## Where I had to re-read

- The figure alt text — three passes, mostly to work out it wasn't corrupted.
- The `attention()` function — four passes. Each pass I got the *shape* of it a
  bit better and the *code* not at all.
- "a token can be easy to find for one reason and contribute something entirely
  different — a verb can advertise 'I need a subject' while passing along tense
  information." Two passes and then it landed hard. Best sentence in the chapter.
- The causal mask callout, twice — the second half ("one pass yields hundreds of
  training signals rather than one") is a big idea compressed into one clause and
  I nearly missed it.

## What actually clicked

- **The dictionary analogy.** "You have a query ('cat'), it is compared against
  the keys, and on an exact match you get back a value. Miss by one letter and
  you get nothing. Attention is the same three parts, made soft." That is a
  *perfect* teaching move. I know what a dictionary lookup is. Making it fuzzy —
  score every key, blend all the values by how well they matched — is a small
  step from something familiar, and it means I understood the shape of attention
  before any notation appeared. This is the course at its absolute best.
- **The Q/K/V one-liners.** "I'm a verb — where's my subject?" / "I'm a noun,
  I'm animate." Giving the vectors *dialogue* made three abstract letters into
  three characters with jobs. I will remember these.
- **cat attends 41% to mouse, and the two `the`s find each other.** Concrete
  numbers on a sentence I can read, and then: "None of that was programmed. It is
  dot products between vectors whose dimensions happen to mean something."
  That's chapter 2's dot product, eight chapters later, doing the actual thing.
  The payoff of a long setup, and it works.
- **`chased`, the only verb, keeps 90% on itself.** A detail that made the whole
  mechanism feel real — of course it does, there's nothing else like it.
- **Why the mask isn't optional.** "If position 3 could see position 4,
  predicting position 4 would be trivial — it would simply copy the answer,
  achieve near-zero loss, and learn nothing whatsoever." Instantly obvious once
  said, and I'd never have thought of it. It's cheating on a test by looking at
  the answer sheet. And the efficiency half — one forward pass giving a training
  signal at *every* position — explains something I'd been quietly confused about
  since chapter 5 (how you'd ever afford to train on trillions of tokens).
- **W_Q/W_K decide where, W_V decides what.** "Because they are separate, a token
  can be easy to find for one reason and contribute something entirely
  different." Before this, three matrices looked like arbitrary triplication.
  After it, they look necessary. The chapter even warns "it is easy to skim
  past", which is the kind of signposting I need.
- **"Attention itself has none [no parameters]... Attention is a mechanism for
  routing information; the model learns what to route, not how to route."**
  In the optional panel, but I understood every word, and it's the clearest
  summary in the chapter.
- **"'dog bites man' and 'man bites dog' are, to this operation, the same set of
  vectors."** Also in the panel. That's a genuinely shocking fact — the mechanism
  everyone raves about doesn't know word order! — and it's completely accessible.
  It should be in the main text; instead it's between a paragraph about O(n²) and
  one about FlashAttention.
- **The RNN comparison.** "step t cannot begin until step t−1 is done, so
  training cannot be parallelised... it turned a sequential problem into a matrix
  multiply, which is exactly what GPUs do. The architecture didn't just work
  better; it could consume hardware that already existed." I understood this
  despite not knowing what an RNN is, and it answers "why did this change
  everything" in a way that's about economics rather than magic. Great.

## Questions I still have

1. **What does `.T` do?** Ten chapters and I still don't know.
2. What does `@` do when both sides are grids?
3. What exactly is `d_k`?
4. Why does the projection make Q, K and V *smaller* (d_model 8 → d_k 4)? Is
   that deliberate compression or an accident of the example?
5. If attention has no notion of order, and word order obviously matters, how is
   the fix done? (Chapter 12, which doesn't exist.)
6. What's an attention "head"? The word appears in the main text and the panel
   and the next chapter is unwritten.
7. Every row of the attention weights sums to 1 — but the panel says the model
   can't decide "nothing is relevant" and dumps spare weight on the first token
   ("attention sinks"). That seems like a real design flaw. Is it? Did anyone
   plan for that?
8. The output of attention is a new vector per token. Then what? Does it go into
   another attention layer? How many times? The chapter ends without saying what
   happens next, and the chapters that would say are unwritten.
9. In the demo, Q = K = V = X to start. If a real model's W matrices started
   random, would attention just be noise until it trained?
10. Chapter 2's "projection" (a shadow onto an arrow) and chapter 10's
    "projection" (multiplying by W to get a new space) — are these the same idea
    or two uses of one word?

## The exercises

**Exercise 1** — why project X three separate ways?
**b** ("So that where attention goes and what it carries can be decided
independently"). Completely confident — it's the chapter's own bolded point,
stated twice, once with the verb/tense example that made it stick. Good question
on the one idea that most deserves testing.

**Exercise 2** — why is near-zero loss without the mask bad?
**b**. Completely confident. The callout explains it and the reasoning is
self-evident once stated. (a) is a nice trap for someone who's absorbed "lower
loss is better" from chapter 5 without thinking — I like that this exercise
punishes the shallow version of an earlier lesson.

**Exercise 3** — 512 tokens, d_model 768, d_k 64: what shape is the attention
weight matrix?
**512 × 512.** Confident — but I want to be honest about how I got there, because
it wasn't from the maths.

I got it from the figure caption: "row i, column j is how much token i attends to
token j. Every row sums to 1." If there are 512 tokens and there's a row and a
column per token, it's 512 by 512. That's a *good* reason and I'm pleased with
it.

What I could **not** do is derive it from `Q @ K.T`, because I don't know what
`.T` does or how `@` works on grids. So this exercise is answerable by
understanding the concept without understanding the formula — which is arguably
fine, but it also means it doesn't catch that I can't read the formula.

I also noticed 768 and 64 are red herrings, which felt like a deliberate and fair
test of whether I know what the matrix *is*. Nice.

**Exercise 4** — implement `attention(Q, K, V, causal=False)`.
**Partly.** I could produce the non-causal version by copying:

```python
def attention(Q, K, V, causal=False):
    d_k = K.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)
    weights = softmax(scores)
    return weights @ V
```

...though "copying" is the honest word — I'd be transcribing a cell from two
screens up, and I couldn't tell you what `K.shape[-1]` or `K.T` evaluate to.

The causal part I **cannot** write:

```python
mask = np.triu(np.ones_like(scores), k=1).astype(bool)
scores = np.where(mask, -np.inf, scores)
```

`np.triu` (upper triangle?), `k=1`, `np.ones_like`, `.astype(bool)`, `np.where`
with three arguments — five unknowns in two lines, and none of them appear
anywhere else in the course. I understand perfectly what the mask needs to *do*
("prevent every position from attending to any later position") and I have no
route from that understanding to those two lines.

If the exercise wanted to test my understanding rather than my numpy, it could
ask me to write a plain double loop:

```python
for i in range(n):
    for j in range(n):
        if j > i:
            scores[i][j] = -np.inf
```

I could write *that*, and it would prove I understood the mask. That version
doesn't exist anywhere in the chapter, and I think it should — the same
loop-then-shortcut pairing chapter 2 used for the dot product.

## Did I want to keep going?

Yes — and there's nowhere to go, because chapters 11 onwards aren't written. I've
finished the course understanding what attention is, and still not knowing what
`.T` means.
