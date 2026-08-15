# 02 — Numbers, vectors, and similarity

This chapter is *so close* to working perfectly for me. The picture-first idea is
exactly right. It's the formulas and the last code cell that broke it.

## Where I got lost

**1. The Σ. This is the big one.**

> "Formally it is just: q \cdot k = \sum_{i} q_i k_i Multiply each pair of
> matching numbers; add up the results."

Two separate problems here.

First, in the version I'm reading, that formula is literally printed as
`q \cdot k = \sum_{i} q_i k_i` with the backslashes showing. I assume on the real
site it renders as proper maths, so I'll set that aside — but I want to flag that
if the maths ever fails to render, a beginner has no chance at all, because I
can't even guess what `\cdot` or `\sum` are meant to look like.

Second, and this is the real issue: **even rendered properly, I have never seen
Σ in my life.** I've never seen a subscript like `q_i` either. So the sentence
reads to me as: "Formally it is just: [three symbols I don't know]".

The word **"just"** made it worse. It's telling me this is the easy version, so
when I can't read it, the problem must be me.

The saving grace is the very next sentence — "Multiply each pair of matching
numbers; add up the results" — which is a *perfect* explanation and is exactly
what the for-loop in the code does. So the information is all there. It's the
*order* and the *framing* that hurt: symbol first, plain English second, labelled
"just".

What I'd have wanted: "Here's a shorthand mathematicians use for that loop.
Σ means 'add up'. The little `i` underneath is the loop counter — it's exactly
`for i in range(len(q))`. `q_i` means `q[i]`. So `Σ q_i k_i` is character-for-
character the for-loop you just wrote." That's the whole gap and it's about
three sentences wide.

**2. The double-bar symbols.**

>     \cos\theta = \frac{q \cdot k}{\lVert q \rVert \, \lVert k \rVert}

`\lVert q \rVert` — I have no idea what this is even supposed to look like.
Guessing from the sentence above it ("we divide the dot product by both
lengths") it must mean "the length of q". But nowhere does the text say "we
write the length of a vector as ‖q‖". It's the only symbol in the chapter that
appears with zero introduction. Also `\theta` — I've seen θ used for an angle in
geometry class, so I got that one, but only by luck.

**3. Cosine going negative.**

> "Perfectly aligned is 1, perpendicular is 0, opposite is −1."

Here's my actual state of knowledge: in geometry I learned cosine as
adjacent-over-hypotenuse in a *right triangle*. Every angle I ever used it on was
between 0 and 90 degrees, and the answer was always a positive number between 0
and 1. So "cosine is −1" is, from where I'm standing, impossible — you can't have
a negative side length.

I *believe* the chapter, because the dragging figure shows it. But I can't
reconcile it with what I was taught, and the chapter doesn't know I have this
problem so it doesn't help. Two sentences about "cosine isn't only for triangles,
it keeps going past 90 degrees and goes negative" would have fixed it. Right now
I have two conflicting cosines in my head.

**4. The nested list comprehension.**

```python
sim = np.array([[cosine(a, b) for b in vecs] for a in vecs])
```

Full stop. I stared at this for maybe five minutes and gave up. I know a
for-loop. I have never seen a for-loop written *inside* square brackets, let
alone two of them nested with the brackets interleaved. I can't even tell which
loop runs first. It also breaks the chapter's own promise — the previous cell
carefully showed me the dot product "as a loop, next to the one-character
version", which was lovely, and then this cell just does the scary version with
no plain-loop twin.

If someone had shown me:

```python
sim = []
for a in vecs:
    row = []
    for b in vecs:
        row.append(cosine(a, b))
    sim.append(row)
```

...I'd have understood it instantly, and *then* I'd have been happy to be shown
the short version.

**5. `import viz`.**

```python
import viz
viz.heatmap(sim, rows=words, cols=words, title="cosine similarity")
```

What is `viz`? `numpy` I can at least google. `viz` isn't explained anywhere and
I don't know if it's a real library, something the course wrote, or something I'd
need to install if I tried this at home. Small thing but it made me feel like the
code only works inside this website, which slightly undercuts "this is real
Python".

**6. The "Where this is going" box.**

> "scores = Q @ K.T / np.sqrt(d_k) That is this exact grid — every token's query
> vector dotted with every token's key vector"

"query vector" and "key vector" appear here for the first time with no
explanation. Also `K.T`. Also `d_k`. I get that it's a teaser and I'm not meant
to fully follow, but "You have already done the hard part" felt untrue — I
recognised maybe a third of that line.

**7. The Under the hood panel.**

I opened it because I'm nosy. "variance", "drawn independently", "softmax", "it
saturates", "the gradients vanish" — I understood zero percent of the second
paragraph. That's fine, it's marked optional and I closed it. But I'll note that
"That is the entire justification for the √d_k in chapter 10" is a bit of a tease
for someone who can't read it.

## Words I didn't know

- Σ (summation) and subscript notation `q_i`
- ‖ ‖ (the double bars — never introduced at all)
- θ (guessed: angle)
- "the origin" (I think I know this — the (0,0) point? — but it's used without
  saying so)
- "projection" (the figure explains it well, actually — "how far k reaches along
  q's direction" is good — but the word itself arrives cold)
- "normalising" / "unit vector" / "norm" (`np.linalg.norm` — "norm" is never
  defined as a word, it just appears in the function name; I worked out it means
  length)
- "magnitude" (used as a synonym for length, but never said to be one)
- "dimensions" — "extended to any number of dimensions". I can picture 2 and 3.
  I cannot picture 4. The chapter later says real vectors "have thousands of
  dimensions" and my brain just stops.
- numpy / `np.array` — never said what numpy *is*. It just appears in line 1.
- list comprehension (never named, just used)
- "query vector", "key vector"
- variance, softmax, saturates, gradients (all in Under the hood)

## Where I had to re-read

- The dot-product formula paragraph — four times, and I only got it from the
  English sentence, not the symbols.
- "A long arrow gives a big dot product even if it is pointing somewhere only
  vaguely similar." Took two passes. It's a good point but it's compressed. The
  next sentence, "Doubling a vector doubles its dot product with everything,
  without making it any more relevant", is the one that actually landed, and I
  think it should come first.
- The `words` / `vecs` code block. The column labels comment:

  ```python
  #                furry  pet-ish  vehicle
  words = ["cat", "kitten", "dog", "car", "truck"]
  vecs = np.array([...
  ```

  The labels `furry / pet-ish / vehicle` are sitting directly above the `words`
  line, so on first read I thought they were labelling the *words*, and I spent a
  while trying to work out how "cat" is "furry" and "kitten" is "pet-ish". They
  actually label the three columns of `vecs`, which is two lines further down.
  Moving that comment to just above `vecs = np.array([` would have saved me a
  full minute of confusion.

## What actually clicked

- **"A list of numbers like [3, 1] is called a vector. That is the whole
  definition."** Thank you. That's a definition I can hold. Three chapters of my
  life have been ruined by people making "vector" sound mystical.
- **The three bullet points about dragging the arrows** — same way → big
  positive, right angles → exactly zero, opposite → negative. This is the single
  best thing in the chapter. It's a *rule I can test*, and "worth noticing by
  doing, not by being told" is the right instinct.
- **"this single number measures agreement"**. That's the sentence I'd write on a
  flashcard. It gave me a reason to care before any symbols showed up.
- **The two-versions code cell.** Showing the explicit for-loop and then saying
  `# the @ operator does exactly the loop above` is exactly how you should teach
  a new operator. I now know what `@` means, which I did not after chapter 1.
  I'd honestly like every new operator in this course treated this way.
- **`(v[0]**2 + v[1]**2) ** 0.5` next to `np.linalg.norm(v)`.** Same trick, works
  again — and "Length is Pythagoras, extended to any number of dimensions" hooked
  it onto something I already know. Nice.
- **The heatmap result.** "the three animals form a bright square, the two
  vehicles form another... Nobody programmed that. It fell out of the numbers."
  Even though I couldn't read the code that made it, *that* is the moment I went
  "oh, that's what people mean when they say the model learns meaning". It's the
  emotional high point of the chapter and it nearly got wrecked by a list
  comprehension.
- The suggestion to change `k` to `[-1.0, 3.0]` and watch the sign flip. Small,
  concrete, I could actually do it.

## Questions I still have

1. What does a vector with 1000 dimensions *look* like? Is there any way to
   picture it, or do I have to stop picturing and just trust the arithmetic? I'd
   really like to be told explicitly "stop picturing, here's what to do instead".
2. Who decides the numbers in `vecs`? The comment says real ones are "learned
   from data" — how? That's the thing I most want to know right now.
3. Why three numbers per word here? Why not two, or five hundred? Does the number
   of dimensions mean something?
4. If cosine ignores length, and the chapter says attention "deliberately uses
   the unnormalised dot product" — then which one do models actually use, and
   why the inconsistency?
5. Is `@` real Python, or does numpy add it? Would `@` work on two plain lists?
6. Can the dot product be bigger than 1? The cosine is capped at 1, but the raw
   dot product — is there any limit?
7. What's the difference between a vector and a list? Is `np.array([3,1])`
   different from `[3,1]`, and if so, why bother?

## The exercises

**Exercise 1** — "Two vectors have a dot product of exactly 0."
I'd pick **b** ("They point at right angles to each other (or one is zero)").
Confident, not guessing. The chapter's bullet said "right angles → exactly zero,
no matter how long they are", which kills (d), and (a) is tempting but the
"(or one is zero)" in (b) covers that case so (b) is strictly better. (c) would
give a big positive number.

**Exercise 2** — `np.array([2, 0, -1]) @ np.array([3, 5, 4])`
I can do this one. 2×3 = 6, 0×5 = 0, −1×4 = −4. 6 + 0 − 4 = **2**.
This is my favourite exercise in the chapter because it's the first time I proved
to myself I actually understood something rather than just nodded along.

**Exercise 3** — write `most_similar(target, vecs, words)`.
**No. I could not write this.** I want to be precise about why, because it's not
that the idea is hard — the idea is easy, "check each one, keep the best".

What stops me:
- I don't know how to walk two lists at the same time. I'd need `words[i]` and
  `vecs[i]` together and I don't know if that's `for i in range(len(vecs))` or
  something else. I *think* I could bodge it with `range(len())`.
- "Skip any vector that is identical to target" — I don't know how to check if
  two numpy arrays are the same. In Scratch and in my Python class you use `==`.
  I have a bad feeling that `==` on two arrays doesn't just give True or False,
  because the earlier cells showed arrays doing things element-by-element. But I
  don't know what to use instead, and nothing in this chapter told me.
- Is `cosine()` from the earlier cell still available here, or do I have to write
  it again? The exercise says "the vectors and words are already defined for
  you" but says nothing about the function.

Best I could actually produce, and I'd expect it to be broken:

```python
def most_similar(target, vecs, words):
    best = -2
    best_word = None
    for i in range(len(vecs)):
        s = cosine(target, vecs[i])
        if s > best and s < 0.999:      # my hack for "skip itself"
            best = s
            best_word = words[i]
    return best_word
```

That `s < 0.999` is me guessing, and I know it's wrong if two different words are
nearly identical — like `cat` and `kitten` in this very example, which are at
about 0.999 by design. So my own hack fails on the chapter's own data. I noticed
that and it was demoralising.

This exercise needs either a hint about comparing arrays, or a rewrite so the
"skip itself" part is done by index (`skip_index`) rather than by value.

## Did I want to keep going?

Yes, because of the heatmap — but I finished this chapter feeling like the maths
notation is going to be my enemy for the whole course, and nobody has offered to
teach it to me.
