# 02 — Numbers, vectors, and similarity

I already know dot products, so I read this chapter mostly to see whether the
code cells are trustworthy. Mixed result: one of them is wrong.

## Claims I verified

### VERIFIED BROKEN — the "watch the sign flip" instruction does not flip the sign

The first code cell ends with:

> `# Try changing k to [-1.0, 3.0] and run again. Watch the sign flip.`

I did exactly that. `q` is `[3.0, 1.0]`, so:

```
by hand : 5.5
numpy   : 5.5
k=[-1,3] -> 0.0   sign flipped? False
```

3·(−1) + 1·3 = **0**, not a negative number. The suggested vector is *exactly
perpendicular* to `q`. There is no sign to watch.

This is bad in a specific way: two paragraphs earlier the chapter tells me
"Point them at right angles → the number is exactly zero", so the one number the
learner is invited to produce is the *other* bullet's example, silently. A
learner who trusts the instruction over the output will assume they mistyped.

`k = [-1.0, 3.5]` gives −0.5 and would actually flip the sign. Or say
"watch it hit exactly zero — these two are perpendicular", which is a better
lesson anyway.

### VERIFIED OK — length and normalising

```
length      : 5.0 == 5.0
unit vector : [0.6 0.8]
its length  : 1.0
```

Clean. The 3-4-5 triangle is a good choice because I can check it in my head.

### VERIFIED OK (with a caveat) — the similarity grid

```
[[1.    1.    0.986 0.155 0.16 ]
 [1.    1.    0.982 0.157 0.159]
 [0.986 0.982 1.    0.163 0.193]
 [0.155 0.157 0.163 1.    0.988]
 [0.16  0.159 0.193 0.988 1.   ]]
```

The claim "the three animals form a bright square, the two vehicles form
another, and the two blocks barely acknowledge each other" holds — off-block
values are 0.155–0.193 against on-block 0.98+. I also did what the comment
invites ("Add a word of your own to both lists") with a `bicycle` at
`[0.05, 0.05, 0.85]`; it landed at 0.997 with car and truck and 0.165 with cat.
Works as advertised.

**Caveat the chapter should own:** every component of every vector is
non-negative, so cosine here is mathematically incapable of going below 0. The
chapter spends three bullets teaching me that the dot product goes negative for
opposed vectors, then the one "real" example can never demonstrate it. Add a
sixth word with a negative component — an antonym-ish thing — or say explicitly
"note these are all non-negative, so nothing here can be anti-similar".

## Explanation-to-code gaps

`sim = np.array([[cosine(a, b) for b in vecs] for a in vecs])` is a nested
comprehension over rows. That is fine at 5 words and catastrophic at 50,000. The
chapter's own closing box says this grid *is* `Q @ K.T`, which is the vectorised
form — but it never writes the vectorised form. The bridge from
"double loop over rows" to "one matmul" is the single most important mechanical
skill in this whole subject and the chapter hands me the slow version and then
tells me the fast version is the same thing. Show both, next to each other, the
way the first cell showed the hand loop next to `q @ k`. It already knows this
is the right pedagogy — it used it one section earlier.

Concretely, I want:

```python
norms = np.linalg.norm(vecs, axis=1, keepdims=True)
unit  = vecs / norms
sim   = unit @ unit.T          # the same grid, one line, and it scales
```

## Hand-waving

Not much, and the Under-the-hood panel is genuinely rigorous. Two small things:

- "Formally it is just: q·k = Σ q_i k_i" — the word "just" is doing work it
  hasn't earned two paragraphs before the panel that proves the algebraic and
  geometric definitions agree. Minor.
- "when a model asks 'which earlier word is relevant to this one?', it is
  computing this number, millions of times a second." Billions, and per what?
  A throwaway number with no units.

## Missing pieces

- Nothing about numerical types. Everything here is float64; real models are
  bf16, and `q @ k` in bf16 behaves noticeably differently. Not a chapter-2
  topic, but one sentence would set expectations.
- The `+ 1e-9` epsilon that chapter 8's `cos` uses appears without comment
  there. This is where it should be introduced: what happens when you normalise
  a zero vector. I tried it — `np.linalg.norm` of a zero vector is 0.0 and the
  division gives `nan` with a warning. That is a five-line addition and it is a
  bug I will actually hit.

## What was genuinely good

The Under-the-hood panel is the best thing in the chapter, and specifically
this:

> "If q and k each have d components drawn independently with variance 1, then
> q·k is a sum of d independent products, so its variance is d and its typical
> magnitude grows like √d. ... That is the entire justification for the √d_k in
> chapter 10."

That is a *reason*, delivered eight chapters before I need it, and when I got
to chapter 10 I already knew why the line was there. This is exactly what I want
from a course and most of them don't do it. More of this.

Also good: putting the hand-written loop next to `q @ k` in the same cell. That
one move probably saves more confusion than anything else in the chapter.

## The exercises

**Ex 1 (choice, dot product = 0).** Answer b. The parenthetical "(or one is
zero)" makes it unambiguous, which matters because option (a) is otherwise
defensible. Good.

**Ex 2 (predict).** `np.array([2,0,-1]) @ np.array([3,5,4])`. I said 2. Ran it:
`2`. Right difficulty for a predict-type question — the `0` and the negative are
doing exactly the work they should.

**Ex 3 (code, `most_similar`).** I ran this for real against the checker's
assertions.

My first attempt used identity to skip the target:

```python
if vec is target:
    continue
```

Failed with: `the closest word to 'cat' should be 'kitten', but you returned 'cat'`.

That message is correct but it does not tell me *why*. The reason is that
iterating a 2-D NumPy array yields a **fresh view object each time**, so
`vecs[0] is target` is `False` even though they are the same data. That is a
real NumPy gotcha and the exercise walks straight into it without warning.
`np.allclose(vec, target)` passes.

I also tried the other obvious thing, `if vec == target:` — that raises
`ValueError: The truth value of an array with more than one element is
ambiguous.` The exercise harness reports raw errors from the learner's code
verbatim, so at least that one is legible.

**Prompt information: not quite enough.** The prompt says "excluding `target`
itself if it appears in the list" while the starter comment says "Skip any
vector that is *identical* to target". Those are different specs — one is about
list membership, the other about value equality — and the checker enforces the
second. One sentence would fix it: "compare values, not object identity —
`np.allclose` is the tool."

**Difficulty: right.** It's a genuine ten-minute problem and the payoff line
("with a scaling factor and a softmax instead of a hard `max`, it is what
attention does too") is the correct thing to say.

## Pacing

Right, bordering on slow for me. If you already know linear algebra the first
two thirds are a re-read, but the Under-the-hood panel earns the chapter on its
own. The "Where this is going" box pointing at `Q @ K.T / np.sqrt(d_k)` is the
right amount of forward pull.
