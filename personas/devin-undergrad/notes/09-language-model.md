# 09 — Predicting the next token

## Claims I verified

### VERIFIED — the counting language model

```
after 'the':
    42.9%  cat
    28.6%  dog
    14.3%  mat
    14.3%  rug

after 'cat':
    33.3%  sat
    33.3%  ran
    33.3%  slept

after 'sat':
   100.0%  on
```

Correct, and `after 'sat': 100.0% on` is a good accidental illustration of the
sparsity problem the chapter is about to make.

### VERIFIED — `distribution()` silently returns a non-distribution for unseen words

The chapter says of this cell:

> "Count what follows what, divide by the total, and you have a **real
> probability distribution**."

I asked it for a word not in the corpus:

```python
>>> distribution("helicopter")
{}
```

Not an error, not a uniform, not a `KeyError` — an empty dict. `follows` is a
`defaultdict(Counter)`, so the lookup silently creates an empty counter,
`total` is 0, and the comprehension iterates over nothing so the
`ZeroDivisionError` never fires either. The function returns something that
sums to 0.

This is not a crash, but it *is* the chapter's own thesis happening invisibly.
Three screens later:

> "Almost every context you ever meet will have been observed zero times.
> Counting cannot generalise; it can only look things up."

The cell that could have shown me that in one line instead hides it behind a
`defaultdict`. Adding `print(distribution("helicopter"))` to the cell would make
the argument concrete and cost nothing. As it stands the chapter argues for
neural language models with prose while its code quietly swallows the evidence.

### VERIFIED — softmax and cross-entropy cells

```
         mat  logit   2.0  ->  62.52%
         rug  logit   1.0  ->  23.00%
         cat  logit   0.1  ->   9.35%
  helicopter  logit  -0.5  ->   5.13%
sums to 1.0
```

```
   confident and right: P(mat)=98.02%  loss= 0.020
                unsure: P(mat)=28.87%  loss= 1.243
   confident and wrong: P(mat)= 0.66%  loss= 5.020
```

All correct. The text's claim "Assign 1% and the loss is 4.6" checks out
(`-ln(0.01) = 4.61`). Exercise 3's answer (`p = 0.5` → `0.69`) checks out.

The three-way comparison (right / unsure / confidently wrong) is a genuinely
good design — it makes the asymmetry visible as *numbers* rather than as an
assertion about logarithms.

### VERIFIED PROBLEM — `temperature=0` returns `nan`, and the chapter points at a
chapter that doesn't exist

The softmax cell exposes a `temperature` parameter and the chapter says:

> "The `T` is temperature, and **chapter 15** is about what it does."

Chapter 15 is `NOT YET WRITTEN`. So the parameter is introduced, defaulted, made
inert (nothing in the chapter varies it), and deferred to nothing.

Any learner who wants to know what it does will do the obvious thing — set it to
0, because greedy decoding is the thing everyone has heard of:

```
softmax(logits, 0.0) -> [nan nan nan nan]
```

Silent `nan`, because `x / 0` gives `inf`/`-inf` and `inf - inf` is `nan`. No
error, no warning in the output. That's the worst possible failure mode and it's
one line from being handled.

If temperature can't be taught here, either drop the parameter from the
signature or spend three lines on it (`T=0.5` sharpens, `T=2` flattens — run it,
print two rows). It's a five-minute addition and it's the only interactive knob
in the chapter.

### VERIFIED — bigram generation, though "globally nonsense" is a stretch

```
the mouse ran away . the dog . the dog was happy . the mouse ran away . the mouse ran away . the rug
```

> "Locally fine, globally nonsense. Each pair of words is plausible because each
> pair was observed. Nothing connects word 3 to word 15."

The *mechanism* claim is right. The *output* claim isn't quite: what I actually
see is repetition, not nonsense — "the mouse ran away" three times and "the dog
was happy" once. On a 4-sentence corpus a bigram chain mostly reproduces the
corpus, which demonstrates memorisation rather than incoherence. To show what
the text describes you'd need a bigger corpus. As printed, a sceptical reader
could reasonably conclude the bigram model works fine.

## Explanation-to-code gaps

**The chapter is called "Predicting the next token" and contains no tokens.**
Chapter 7 spent a whole chapter turning text into integers and this chapter uses
`text.split()` — whitespace-separated words — throughout, in every cell. The
vocabulary is strings; the "logits" are a hand-written length-4 array with words
attached by `zip`. Nothing connects to chapter 7's BPE or chapter 8's embedding
table.

That means the actual object the chapter defines —

> "Given a sequence of tokens, output a probability for every token in the
> vocabulary being the next one. **A hundred thousand numbers that sum to 1.**"

— is never constructed. Not even at toy scale. The gap between "here is a
`softmax` over 4 hand-written logits" and "here is a `(vocab_size,)` vector
produced by a model from an embedded context" is the entire chapter, and it
isn't crossed.

**There is no neural language model in the chapter titled "from counting n-grams
to a neural language model."** That's the subtitle. The chapter delivers the
n-gram half, the loss, the softmax, and then a "Where this is going" box. The
neural half is deferred to attention. Bengio 2003 is in the papers list — a
concatenate-embeddings-and-MLP model is about twenty lines with everything the
course has already taught (embedding table from ch8, forward pass from ch4,
backprop from ch6, softmax and cross-entropy from *this chapter*), and it is
the single missing piece that would let a reader say "I built a language model."
Every prerequisite exists. The chapter stops one cell short.

**Cross-entropy's gradient is stated in chapter 6's panel and never used.**
Chapter 6 says: "the gradient of the loss with respect to the logits collapses
to `∂L/∂zᵢ = pᵢ − yᵢ`... You will meet this exact expression again in chapter
14." Chapter 14 doesn't exist. So the course derives the single most useful
gradient identity in the subject and never applies it. Applying it here, in a
twenty-line trained bigram-with-embeddings, would close the loop.

## Hand-waving

- **"Real models do not count. They compute a raw score for every token — a
  logit — which can be any number at all."** *How*? This is the pivot of the
  chapter and it's asserted. The answer ("a matrix multiply from the final
  hidden state against the transposed embedding table") is one sentence and one
  shape, and without it "logit" is a word rather than a thing with a
  provenance.
- **"there are 1.25 × 10¹⁴ possible trigrams"** — that's `50000³ = 1.25e14`. But
  the sentence says "with a 50,000-token vocabulary, there are 1.25×10¹⁴
  possible trigrams", and `50000³` is `1.25e14` only if you count trigrams as
  three tokens — which is right. Fine. What's hand-wavy is stopping there: the
  interesting number is how many *distinct* trigrams actually occur in a large
  corpus (a few billion), and that ratio is the real argument.
- **"which is exactly the pressure you want, because it teaches the model to
  never be certain about something it cannot know."** This is a nice sentence
  that isn't quite an explanation — cross-entropy doesn't teach calibration on
  its own, and log-loss also famously drives overconfidence in practice. The
  panel's version ("it also happens to be exactly the negative log-likelihood,
  so minimising it is maximum likelihood estimation") is the real reason and is
  much better.

## Missing pieces

- **The output projection.** How do hidden states become `vocab_size` logits?
  Never shown; it's the largest single matrix in most models.
- **How training data is constructed** from a text corpus — the sliding-window,
  input/target-shifted-by-one arrangement. This is genuinely simple and it's the
  thing that makes "self-supervised" click, and the chapter says self-supervision
  is "the single economic fact that made large language models happen" while
  never showing the two lines of slicing that implement it.
- **Sampling.** Greedy vs multinomial vs top-k vs nucleus. `random.choices` in
  one cell is the only sampler shown; temperature is deferred to a missing
  chapter.
- **Perplexity in code.** The panel defines it beautifully. Computing it on the
  bigram model would be three lines and would give the chapter a number to
  improve on.

## What was genuinely good

**The task definition box is the best framing in the course:**

> "Given a sequence of tokens, output a probability for every token in the
> vocabulary being the next one. Not a word. Not an answer. A hundred thousand
> numbers that sum to 1."

"Not a word. Not an answer." does more work than a page of explanation would.
Everything downstream — sampling, temperature, why models hallucinate, why they
can't say "I don't know" — follows from taking that literally, and most
treatments never state it this plainly.

**"You do not need a neural network to do this. You can just count."** Starting
from a working, comprehensible, obviously-inadequate model and then breaking it
is the right structure. The chapter earns the transformer instead of assuming it.

**The confident-and-wrong row** (`P=0.66%, loss=5.020`) is a better argument for
cross-entropy than any amount of prose about logarithms.

**The panel is excellent throughout**, especially:

> "Accuracy — did the argmax match? — is a step function: almost everywhere
> flat, so its gradient is zero almost everywhere and it cannot train anything."

That's a question I've actually had ("why not just optimise accuracy?") answered
in one sentence with the real reason. And the Shannon framing — "language
modelling is compression, and a better model is a better compressor" — is the
kind of connection that reorganises how you think about the field.

The "two problems any real model must solve" box is a good chapter-ending: it
names generalisation and long selective context, assigns the first to
embeddings, and hands the second to attention. Clean hand-off.

## The exercises

**Ex 1 (what does a model produce).** Answer b. Directly tests the chapter's
central point. Good.

**Ex 2 (why not a 10-gram).** Answer b. Good, and distractor (d) "Longer
contexts contain too much irrelevant information" is a nicely chosen wrong
answer because it's a real problem, just not *this* one.

**Ex 3 (predict, cross-entropy at p=0.5).** 0.69. Verified. Right difficulty —
it forces you to notice the loss is in nats, not bits, which is worth noticing.

**Ex 4 (code, stable `softmax`).** I ran the real checker against three
implementations.

```
  PASS  stable            (subtract max)
  fail  naive exp:        your softmax produced inf or nan on large logits
                          — subtract the maximum before exp()
  PASS  subtract min      <-- SHOULD NOT PASS
```

**VERIFIED HOLE.** The prompt is explicit: *"Implement `softmax(logits)` so it
is **numerically stable** — it must not overflow on large inputs."* A learner
who subtracts the **minimum** instead of the maximum passes every assertion:

```python
def softmax(logits):
    l = np.asarray(logits, dtype=float)
    e = np.exp(l - l.min())
    return e / e.sum()
```

It passes because the stability test is `[1002.0, 1001.0, 1000.1]` — a *tight
cluster*. Subtracting the min gives `[1.9, 0.9, 0.0]`, which is perfectly safe.
On logits that are actually spread out it does exactly what the exercise
forbids:

```
  logits [1000.0, 0.0]        -> [nan  0.]
  logits [800.0, 750.0, 0.0]  -> [nan nan  0.]
```

Fix: one extra line in the check with a *wide* range, e.g.
`softmax(np.array([1000.0, 0.0]))` and assert finiteness. Then the exercise
tests what it claims to test.

The rest of the checker is very good — asserting that a shift by 1000 gives an
*identical* answer (`np.allclose(big, p)`) is exactly the right property to
check, and the success message ("`exp(1000)` is infinity in float64, so the
naive version returns `nan` and silently poisons everything downstream") is the
most useful thing in the chapter's exercises.

**Prompt information: more than sufficient** — the hint gives the algorithm
away ("so subtract the maximum before exponentiating"), which makes it odd that
the checker then accepts subtracting the minimum.

**Difficulty: too easy** as written, because the answer is in the prompt.

## Pacing

Right up to "Why counting stops working", then it stops rather than ends. The
chapter's subtitle promises a neural language model and the chapter hands off
instead. Given that every ingredient has already been taught, this is the place
in the course where I most felt the material was ready and the chapter wasn't.
