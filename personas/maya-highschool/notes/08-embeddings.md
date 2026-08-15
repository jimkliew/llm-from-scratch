# 08 — Embeddings

The idea at the heart of this chapter — *meaning is position* — landed
completely, and the king/queen bit is genuinely magic. But there is one sentence
in the middle of the chapter that skips an entire step of the pipeline, and the
code got denser than anything I've seen yet.

## Where I got lost

**1. "Then squash those long, sparse rows down to a handful of dimensions with
PCA, keeping the directions along which words differ most."**

This is the worst single sentence in the course so far, and I want to explain why
carefully.

The chapter is building a pipeline. It even names it: "count, reweight, reduce".
Steps one and two each get a full runnable code cell, a heatmap, and several
paragraphs. Step three — *reduce* — gets **one sentence, one acronym, and no
code.**

And it's not a minor step. Everything after it depends on it:
- The main figure is a 2-D scatter plot, which only exists *because* of this step.
- The caption says "the first two principal components", using a phrase that
  hasn't appeared anywhere.
- The whole "words cluster" payoff of the chapter is a picture that step three
  produced.

What I know after reading that sentence: nothing. I don't know what PCA stands
for. I don't know what it does. "keeping the directions along which words differ
most" is a description of an *output*, not of a *method* — it's exactly the kind
of "and then magic happens" the orientation chapter promised there would be none
of. If it were called out as "here's a thing we're going to use as a black box
for now, chapter N explains it", I could live with that. It isn't. It's just
dropped in mid-paragraph as if it were obvious.

I also can't tell whether PCA is *essential* to embeddings or just a way of
drawing a picture of them. That's a big difference and I genuinely don't know
which it is.

**2. `PPMI` is never expanded.**

> "PPMI asks a better question: do these two co-occur MORE than chance predicts?"

The *question* it asks is explained well. The name is four capital letters that
are never unpacked. I don't know what any of them stand for. It's used as a
section title, so I can't skip it.

**3. Why a logarithm?**

```python
pmi = np.log(np.where(C > 0, C / expected, 1.0))
```

I've done logs in Algebra II, so I know what `log` *is*. What I don't know is why
one is here. The English explanation — "do these two co-occur more than chance
predicts?" — is answered perfectly well by `C / expected` on its own: bigger than
1 means more than chance. The `np.log` wrapped around it does something extra
that is never mentioned. So I have a step in the code with no counterpart in the
explanation, which makes me suspect the explanation is incomplete.

Same for `ppmi = np.maximum(pmi, 0)`. The comment says "clip negatives:
unreliable on small data", which at least tells me *something*, but "unreliable"
is doing a lot of work.

**4. The analogy `max` line. I could not read this at all.**

```python
best = max(((w, cos(target, v)) for w, v in vecs.items() if w not in
            {"king", "man", "woman"}), key=lambda p: p[1])
```

This is the densest line in the entire course. In one statement:
- a generator expression (round brackets with a `for` in them — like the list
  comprehension but with different brackets, and I don't know the difference)
- building tuples `(w, cos(target, v))` inside it
- `.items()` on a dictionary
- an `if ... not in` filter inside the comprehension
- a set literal `{"king", "man", "woman"}`
- `max(..., key=...)`
- a `lambda` (second sighting; still never explained since chapter 3)
- `p[1]` indexing into the tuple the comprehension built
- then `best[0]` and `best[1]` on the next lines

Nine things. In one line. In a cell whose stated purpose is "purely to show the
arithmetic".

And the frustrating thing is that the *arithmetic* — `king - man + woman` — is
one line above it and is completely beautiful and completely readable. The line
that matters, I understood instantly. The line that finds the answer, I gave up
on. So I ran the cell and trusted the printout, which is exactly the passive
mode this course has otherwise been so good at avoiding.

**5. Indexing an array with two numbers separated by a comma.**

```python
C = np.zeros((len(vocab), len(vocab)))
...
C[index[w], index[tokens[j]]] += 1
```

`C[a, b]`. I've only ever indexed with one number. Two numbers with a comma
inside one set of square brackets is new, and it's how you get at a single cell
of a grid — which is a genuinely important idea for everything in this course and
it's never mentioned. Same with `np.zeros((a, b))` taking a *pair* as its
argument, where earlier `np.zeros(4)` took a single number.

**6. `E \in \mathbb{R}^{V \times d}, \qquad x_t = E[\text{token}_t]`**

Total loss. I recognise nothing. `\in` is presumably "is in"? `\mathbb{R}` is
presumably real numbers? `V × d` is presumably the size? So maybe it says "E is a
grid with V rows and d columns and you look up row `token_t`"?

If that's what it says, then the *English* sentence right after it —
"looking up a token is just indexing a row" — says the same thing far better. The
formula adds nothing for me and costs me two minutes of feeling stupid. The
chapter promised "the formula only ever shows up after the picture that explains
it", and here it shows up *before* the sentence that explains it.

**7. `+ 1e-9` in the cosine function.**

```python
return a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
```

Chapter 2's `cosine` didn't have this. Something has been added silently and I
don't know why. I *guess* it's to avoid dividing by zero — `man` is the all-zeros
vector in this very cell, so its norm is 0 — but that's my inference and it's a
genuinely interesting bit of practical craft that goes unremarked.

**8. Exercise 3 is chapter 2's exercise 3 again, and I still can't do it.**

`top_k(target, vecs, words, k=3)` is `most_similar` from chapter 2 with a `k` on
it. I couldn't write that one, I said exactly why (walking two lists together,
comparing arrays, sorting), and nothing in the six chapters in between taught me
any of it. So I'm stuck in the same place, on the same task, six chapters later.
That's the most demoralising thing in the course.

## Words I didn't know

- one-hot (the code makes the *thing* obvious, which is good, but the *name* is
  never explained — why "hot"?)
- PCA, principal components
- PPMI, PMI
- sparse ("long, sparse rows")
- co-occur / co-occurrence
- corpus (again)
- centroid, orthogonal, norm-as-a-noun, Johnson–Lindenstrauss, skip-gram,
  negative sampling, matrix factorisation (Under the hood)
- `enumerate`, dict comprehension, generator expression, set literal, set
  subtraction, `.items()`, `axis=`, `keepdims=`, `np.where`, `np.errstate`,
  `.astype`, `max(key=...)`, `lambda` (again)
- `\in`, `\mathbb{R}` (formula)
- "differentiable" (exercise 1 option d — I've now seen this word three times
  across the course and still don't know it, which means I can never rule that
  option out on understanding)

## Where I had to re-read

- The whole PPMI cell, three times, and I still only half-have it. The *idea* is
  clear from the comments; the *code* is not.
- The co-occurrence counting loop, twice. Actually I mostly got this one — the
  `min(i + 4, len(tokens))` guard to avoid running off the end is clever and I
  worked it out on my own, which felt good.
- The "Static vs contextual" callout, twice, and it was worth it (see below).
- "A vocabulary of 100,000 tokens and 4,096 dimensions is a 410-million-entry
  matrix". I re-read this to check the arithmetic — 100,000 × 4,096 = 409,600,000
  — and it's right. I really liked being able to verify a big number myself. It
  makes "the model has billions of parameters" concrete for the first time.

## What actually clicked

- **The one-hot demonstration.** This is a perfect opening. It doesn't tell me
  ids are bad, it *shows* me: every pair scores exactly zero, so "cat is exactly
  as similar to kitten as it is to helicopter". I could see the problem before I
  was given the solution, which is the structure that works best for me. And it
  reuses chapter 2's dot product as the measuring instrument, so it felt like
  earlier work paying off.
- **"You shall know a word by the company it keeps."** Great quote, and then
  immediately made concrete: "Cat and dog both sit near sat, drinks, the." The
  jump from a poetic linguistics quote to a countable, checkable fact about text
  happens in one sentence and it's the best-executed transition in the chapter.
- **The heatmap of who appears near whom.** Same trick as chapter 2 and it works
  again. I can *see* the structure in the counting.
- **king − man + woman = queen.** This is the moment I'll remember from this
  chapter. Arithmetic on *meaning*. And the explanation — "The subtraction
  isolates 'royalty' as a DIRECTION" — is the thing that made it click rather
  than just being a party trick. The hand-built vectors (royal / female / young
  as three columns) make it completely transparent why it works: king is [1,0,0],
  man is [0,0,0], so king − man is literally "the royal part", and adding it to
  woman [0,1,0] gives [1,1,0] which is queen. I checked every one of those by
  hand and it's exact. Lovely.
- **The honest caveat.** "Analogy arithmetic is real but oversold... The original
  demonstrations also excluded the three input words from the answers — without
  that, the nearest vector is very often just one of the inputs... It is a real
  effect with a thumb quietly resting on the scale."

  This is my favourite paragraph in the entire course. It taught me something
  about the *result* and something about how results get presented. Being told
  that the famous demo has a hidden rule that makes it work is more educational
  than the demo itself. I trust this course much more because of this paragraph.
- **"Some analogies land cleanly; others do not. Both outcomes are
  informative."** Same spirit, and it invites me to break it, which I like.
- **The static vs contextual callout.** "'bank' gets a single position, averaging
  the riverbank and the financial institution into an unhelpful blur... Each
  layer of attention then rewrites those vectors using the surrounding words."
  This is the first time I've understood what attention is actually *for*. Not
  "it's the important bit" but "it's the thing that makes a word's vector depend
  on its neighbours". After eight chapters of attention being name-dropped, this
  is the sentence that finally gave it a job. It should honestly be earlier.
- **The bias paragraph in the Under the hood.** "socially loaded associations are
  learned as faithfully as grammatical ones... These are not glitches; they are
  accurate summaries of the training text, which is precisely the problem."
  That's a serious point made without preaching, and the geometry makes it
  *mechanical* rather than vague — the bias is a direction in the same space that
  royalty is. That's the clearest explanation of AI bias I've encountered.
  Like the glitch tokens in chapter 7, it's hidden inside the panel full of maths
  I can't read, which means most people like me will never see it.

## Questions I still have

1. **What is PCA?** What does it actually do to the numbers?
2. Is PCA part of how embeddings work, or only a way to draw them on a flat page?
3. Why the logarithm in PMI?
4. What does PPMI stand for?
5. Modern models learn the embedding table "by gradient descent along with
   everything else" — but gradient descent needs a *loss*, and there's no loss
   here. What is the model being wrong *about* while it learns word positions?
   (I think this is chapter 9, but the chapter states the claim as if it's
   already been explained.)
6. If the embedding table has 410 million numbers, and chapter 5 needed 4,000
   steps for a network with about 17 numbers — how many steps does a real model
   need? Is that even a sensible question?
7. Why 4,096 dimensions? Who picks that, and what changes if it's 1,000 or
   40,000?
8. The 2-D picture is called "a heavy projection" and "two words that look
   adjacent may be far apart in the dimensions the plot discarded". So how much
   should I trust the clustering picture that this chapter's main figure is
   built on? It feels like the chapter's headline evidence is undermined in its
   own footnotes.
9. If embeddings inherit biases from text, and you can't remove the text — can
   you do anything about it at all?
10. In the one-hot cell, `cat` and `helicopter` score 0 and so do `cat` and
    `kitten`. But what does a word score with *itself*? 1, presumably? Is that
    the only non-zero thing in the whole grid?

## The exercises

**Exercise 1** — what's fundamentally wrong with one-hot vectors?
**b**. Completely confident. The code cell demonstrates it and the comment states
it. (a) is a real problem too — a 100,000-long vector of zeros is wasteful — but
"fundamentally" points at (b), and the chapter says explicitly "Every
relationship between words has been destroyed", which is much stronger than
"wasteful". (c) is wrong because one-hot is *defined* over a vocabulary so the
question doesn't arise. (d) I cannot evaluate at all, because I still don't know
what "differentiable" means. That's the third exercise in this course with an
option I have to ignore rather than reject.

**Exercise 2** — "bank" in a river sentence and a finance sentence.
**b**. Completely confident. The "Static vs contextual" callout states it almost
word for word. Fine question, and it's testing something I'm glad to have
cemented, but again it's reading comprehension rather than reasoning.

**Exercise 3** — write `top_k(target, vecs, words, k=3)`.
**No.** And as I said above, this is chapter 2's exercise 3 with a `k` bolted on,
which makes it worse rather than better — I've now failed the same task twice,
six chapters apart, for exactly the same reasons, and nothing in between
addressed them.

Specifically I still cannot:
- walk `vecs` and `words` together (I'd fall back on `range(len(vecs))`)
- sort things by a computed score. `max(key=lambda ...)` appeared in this very
  chapter and I couldn't read it, and that's the *one-item* version. I'd need to
  do it k times or sort, and I know neither.

My honest attempt is embarrassing — I'd find the best one, remove it, find the
best one again, three times, using a loop and a list of "already used" words:

```python
def top_k(target, vecs, words, k=3):
    used = []
    out = []
    for _ in range(k):
        best_score = -2
        best_word = None
        for i in range(len(vecs)):
            if words[i] in used:
                continue
            s = cos(target, vecs[i])
            if s > best_score:
                best_score = s
                best_word = words[i]
        used.append(best_word)
        out.append(best_word)
    return out
```

I think this might actually work? It's clumsy and I'd be embarrassed to hand it
in, but I built it out of only the things I've been taught, which is something.
(`for _ in range(k)` is a guess — I've seen `_` used somewhere and assumed it
means "I don't need this variable".) If the course would just *tell* me how to
sort a list by a score, this exercise and chapter 2's would both open up.

## Did I want to keep going?

Yes — "king − man + woman" is the coolest thing I've seen in weeks, and I now
finally know what attention is *for*, so chapter 10 suddenly has a point.
