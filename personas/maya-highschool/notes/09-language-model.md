# 09 — Predicting the next token

This chapter finally connected back to chapter 1's promise ("guess what comes
next") and made it mechanical. The counting model is a great teaching move. But
there's a maths trap in here that made me get a *wrong answer* and think I was
stupid, and I want to be loud about it.

## Where I got lost

**1. The log base. This one actually broke me.**

> "Assign 100% to the right token and the loss is 0. Assign 1% and the loss is
> 4.6."

I checked this on my calculator. log(0.01) = −2. So the loss should be 2, not
4.6. I did it three times. I thought I'd misread the sentence.

The only `log` I have ever been taught is base 10 — that's the `log` button on my
calculator and that's what "log" means in Algebra II. `np.log` is apparently a
*different* log, and nowhere in this chapter, or the course, is that mentioned.

I only worked it out because 4.6 ÷ 2 ≈ 2.3, and 2.3 rang a bell as something to
do with the `e` in the softmax formula on the previous page. So I'm now guessing
that `np.log` is "log base e" and that the two are connected. That's a lot of
detective work to do to reconcile a stated fact with my calculator.

This matters a lot, because:
- It made me distrust the chapter, and then distrust myself.
- **It gives me the wrong answer to Exercise 3.** (See below.)
- The whole point of "assign 1% and the loss is 4.6" is to make the punishment
  *feel* big, and getting 2 instead undermines the lesson.

One parenthesis — "(log here means natural log, base e — that's what `np.log`
computes)" — would have cost seven words and saved me twenty minutes.

**2. `P(x_t \mid x_1, x_2, \ldots, x_{t-1})`**

> "Given a sequence of tokens, output a probability for every token in the
> vocabulary being the next one. P(x_t | x_1, x_2, …, x_{t-1})"

The English sentence is perfect. The formula next to it is unreadable to me:
- What does the vertical bar mean? I'd guess "given", because the sentence
  before it says "given", but I've never seen the notation.
- `x_t`, `x_{t-1}`, subscripts again.
- `\ldots` is presumably "and so on".

Actually I think I *did* eventually decode it, purely because the English version
was directly above and I could line them up word by word. That's the right way
round and I want to credit it. But it's the fourth chapter in a row where a
formula appears that I can only read by matching it to a sentence — which raises
the question of what the formulas are for, for a reader like me.

**3. `words, counts = zip(*options.items())`**

The `*` in front of a thing inside a function call. No idea. Zero. I know `zip`
now (from chapter 7, where I worked it out myself), I know `.items()` (from
chapter 8, ditto), but the star is completely opaque and it's doing something
essential in the generation loop.

**4. `follows = defaultdict(Counter)` and `follows[a][b] += 1`**

A dictionary whose values are dictionaries, indexed twice in a row. I understand
what it's *storing* — for each word, how often each other word followed it — and
the comment says so ("Count what follows what"), which is enough to follow the
lesson. But I couldn't build one. Also `defaultdict` is a third new
collections-module thing (after `Counter` and now this) that arrives unexplained.

**5. Temperature is introduced and then abandoned.**

The softmax formula includes `T`. The `softmax` function has a `temperature=1.0`
parameter. Then: "The T is temperature, and chapter 15 is about what it does."

Chapter 15 does not exist — the contents list says everything after 10 is "NOT
YET WRITTEN". And the figure's controls include "temperature (for generation)",
so I'm being invited to play with a slider whose meaning is deferred to a chapter
that isn't there. That's the third or fourth pointer into empty space (chapters
12, 13, 14, 15 are all referenced).

I'd rather have one sentence — "higher T flattens the probabilities, making
output more random; lower T sharpens them" — than a pointer to nothing.

**6. Why `e` specifically?**

>     p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}

"Exponentiate everything (making it positive), then divide by the total (making
it sum to 1)." That English sentence is excellent — I understand *what* softmax
does and *why both properties are needed*.

But why `e`? Any positive base would make things positive. `2^x` would too. I
know `e` exists (it's a button on my calculator, roughly 2.718) but I have never
been told what it *is* or why it's special. So there's an arbitrary-looking
choice sitting at the centre of the most important function in the course.

## Words I didn't know

- n-gram (in the chapter subtitle, before any definition), unigram, trigram
  (bigram *is* defined, sort of: "This is a bigram model")
- `P( | )` conditional probability notation
- distribution / probability distribution (used as "a real probability
  distribution" — I know what a probability is, not what a distribution is)
- logit (defined well, actually — "a raw score for every token... which can be
  any number at all")
- softmax (defined well)
- cross-entropy (the name is never explained, only the formula — why "cross"?
  why "entropy"?)
- calibration ("That asymmetry is what teaches calibration")
- temperature (deferred)
- overflow ("prevents exp() overflowing")
- sparsity / smoothing / back-off / perplexity / entropy / argmax / maximum
  likelihood / self-supervision (Under the hood)
- `defaultdict`, `zip(*...)`, `random.choices(weights=)`, `random.seed`,
  `{:5.1%}`, dict comprehension

## Where I had to re-read

- The cross-entropy paragraph, four times, because of the log base thing. I kept
  assuming the error was mine.
- `V^n` and "1.25 × 10^14 possible trigrams". I checked: 50,000³ = 1.25 × 10^14.
  It's right, and being able to verify a scary-looking number myself is one of
  the best feelings this course gives me. Two passes but a good two passes.
- The bigram generation output. On first read I didn't realise the point was that
  the sentence would be *bad*. "Locally fine, globally nonsense" is the key and
  it's below the code; I'd have benefited from it being above.

## What actually clicked

- **"That is the whole of what a language model does. Everything else —
  answering questions, writing code, using tools — is this, run repeatedly, with
  the output fed back in."** This closes the loop from chapter 1 perfectly. Nine
  chapters later, the promise is paid off and I believe it now instead of just
  accepting it.
- **"Not a word. Not an answer. A hundred thousand numbers that sum to 1."**
  This is the sentence that changed how I think about ChatGPT. It doesn't produce
  text. It produces a giant list of numbers, and something *else* picks. That
  distinction is huge and I'd never have guessed it.
- **"You do not need a neural network to do this. You can just count."**
  Brilliant. Building a working language model out of counting, in fifteen lines
  I can almost read, completely demystifies the category. And then the killer
  line: "That is a language model. A small, bad one — but the task is exactly the
  task GPT performs. The difference is entirely in HOW the numbers are computed."
  That reframes the last nine chapters as "here's how to compute the numbers
  better", which is a very clarifying way to see the whole course.
- **The generated bigram nonsense.** "every adjacent pair is fine, and the whole
  is nonsense... It has no idea a sentence started." I could *see* the failure,
  and it made me want the fix. Best kind of motivation.
- **The three cross-entropy cases.** confident-and-right / unsure /
  confident-and-wrong, with the loss printed for each. Being able to see that
  being confidently wrong costs enormously more than being unsure is a genuinely
  new idea to me about how you'd *want* a model to behave. "it teaches the model
  to never be certain about something it cannot know" is a lovely sentence.
- **"Counting cannot generalise; it can only look things up."** Nine words, whole
  problem. And the pairing with "The cat sat on the ___" vs "A feline rested upon
  the ___" makes it concrete — to a counter those share *nothing*, which is
  obviously absurd once you see it.
- **The subtract-the-max trick** in softmax, with the comment explaining it. I
  don't know what "overflow" is, but I understood that big numbers break things
  and that this fixes it, and the exercise hint explains *why* it's allowed (the
  constant cancels). That's a real piece of practical craft explained at my
  level.
- **The self-supervision point** in the Under the hood: "Cross-entropy on the
  next token needs no labels — the text is the label. That is what makes training
  on trillions of tokens of ordinary internet text possible at all." That's an
  answer to a question I'd had since chapter 4 (where do the right answers come
  from?), and it's a genuinely mind-expanding fact. **Buried in the optional
  panel, again.** This is now a pattern: the best beginner-facing insight in the
  chapter is sitting inside the expert box.

## Questions I still have

1. Is `np.log` a different log from the one on my calculator? What base is it and
   why?
2. What is `e` and why is it the base of softmax rather than 2 or 10?
3. What does the `|` mean in `P(x_t | x_1, ...)`?
4. What is temperature? (Deferred to a chapter that doesn't exist.)
5. Why is it called "cross-entropy"? Neither word is explained.
6. The model outputs a hundred thousand numbers. Who picks which token? Is it
   always the biggest, or is there randomness? (The bigram cell uses
   `random.choices` with weights, so I think it's random-but-weighted — but the
   chapter doesn't say whether real models do the same.)
7. If cross-entropy loss goes to infinity for a probability approaching zero,
   what happens if the model gives *exactly* zero? Does training explode?
8. A bigram model "has no idea a sentence started". How much context does a real
   model actually have? Is it thousands of words?
9. The task is defined as predicting the next token — so how does a model ever
   answer a *question*? It's just continuing text. I can half-see it (the
   continuation of "Q: ... A:" is an answer) but the jump from "autocomplete" to
   "assistant" is the thing I most want explained, and the contents list says
   that chapter isn't written.

## The exercises

**Exercise 1** — what does a language model produce given a prompt?
**b** ("A probability for every token in the vocabulary"). Completely confident —
it's the bolded definition at the top of the chapter, and the "Not a word. Not an
answer." line explicitly kills (a) and (c). Good, well-aimed question.

**Exercise 2** — why not a 10-gram model?
**b** ("The number of possible contexts explodes, so nearly every context you
meet has been seen zero times"). Confident, and I could reproduce the arithmetic
that supports it (50,000³). 

I want to flag (d) as a *genuinely* tricky distractor though: "Longer contexts
contain too much irrelevant information". The chapter itself says, two paragraphs
later, that a fixed window "either misses it or **drowns in irrelevance**". So
(d) is a thing the chapter also asserts — just about a different problem. I
picked (b) because the explosion argument is the one attached to n-grams
specifically, but I hesitated, and a reader skimming could reasonably land on (d)
with the chapter's own words backing them.

**Exercise 3** — cross-entropy loss when the model gives 0.5.
**Here's what I would actually have written: 0.30.**

Because −log(0.5) on my calculator is −(−0.301) = 0.301 ≈ 0.30.

I now believe the intended answer is **0.69** (natural log), but I only know that
because I spent twenty minutes reverse-engineering the "1% → 4.6" claim earlier
in the chapter. A student who didn't do that detective work gets this question
wrong while doing *exactly the right reasoning with exactly the right formula*.

That's the worst possible kind of exercise failure: it doesn't teach me anything,
it just tells me I'm wrong when I'm not. This is the single most fixable problem
I've hit in the whole course.

**Exercise 4** — implement a numerically stable `softmax(logits)`.
**Yes — but only by copying.** The exact function appears twice in this chapter's
code cells, and the exercise hint restates the whole algorithm. So:

```python
def softmax(logits):
    z = logits - logits.max()
    e = np.exp(z)
    return e / e.sum()
```

I'm confident that's right. But I should be honest: I did not derive any of it. I
copied. What I *do* genuinely understand is *why* subtracting the max is legal —
the hint's explanation ("the constant cancels between numerator and denominator")
is clear and I believe it, though I couldn't prove it. And I understand what the
function is for. So this exercise taught me something even though I didn't
struggle: it made me look closely at code I'd otherwise have skimmed.

It's also the first code exercise in the course I've been able to finish, which
after chapters 2, 4, 6, 7 and 8 is a real relief. More exercises at this level,
please — "adapt a thing you just saw" is a rung I can reach; "invent something
using Python you've never been shown" is not.

## Did I want to keep going?

Yes — but the log thing shook my trust, and I spent the last part of the chapter
checking the course's arithmetic instead of learning from it.
