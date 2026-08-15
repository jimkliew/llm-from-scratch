# 01 — Orientation

## Explanation-to-code gaps

The two-loops framing (model vs harness) is the single most useful thing anyone
has told me about this subject, and I want to say that up front. But it is
stated and then dropped. There is no code for the outer loop anywhere in the
ten chapters that exist. "The harness is ordinary software you write" —
fine, show me twenty lines of it. The chapter says the second half of the course
is "the part almost nothing else on the internet teaches properly", and then
that half does not exist yet.

## Claims I verified

Only one code block here and it is explicitly read-only:

```python
scores  = Q @ K.T / np.sqrt(d_k)
scores  = scores + causal_mask
weights = softmax(scores)
output  = weights @ V
```

I pasted it into the runner anyway (I would; the page says "Breaking things is
the point"). It raises `NameError: name 'Q' is not defined`. That is fine and
expected for a teaser, but note the promise attached to it: *"You will
understand every symbol of this by chapter 10."*

**That promise is kept.** I ran chapter 10's `attention()` and it is this code
with `scores + causal_mask` replaced by `np.where(mask, -np.inf, scores)`.
Those are not the same operation — adding `-inf` to a masked position gives
`-inf`, so they agree numerically, but a reader who memorised the teaser will
write `+ causal_mask` and then have to invent the mask matrix themselves, which
chapter 10 never shows as an additive mask. Small, but it is exactly the kind
of "the two versions differ and nobody says why" that costs me an hour.

## Hand-waving

> "**A promise:** Nothing here is a black box. There is no chapter that says
> 'and then magic happens'."

This is a promise about a 21-chapter course. Eleven of those chapters are marked
`NOT YET WRITTEN` in the README. So the promise is currently unkeepable, and
the specific things promised —

> "By the end you will have trained a real transformer on your own machine and
> watched an agent read, search and edit a codebase, one protocol frame at a
> time."

— are in chapters 14, 20 and 19. None exist. If I paid for this I would want
that on the first screen, not in a README I might not read.

> "## What you need to know already — Nothing."

I do not believe this and I do not think the course believes it either. Chapter
2 opens with `np.array`, `@`, list comprehensions and `np.linalg.norm` in the
first three cells. Chapter 6 hands you a class with closures, a `set` of
parents, and a recursive topological sort. That is not "nothing"; that is
"comfortable Python". Saying "nothing" makes anyone who *does* struggle think
the problem is them.

## Missing pieces

- What am I actually going to build, and in what file, with what dependencies?
  Everything runs in a browser tab via Pyodide. Nowhere does it say how to get
  any of this onto my own machine, which is what "build one" means to me.
- No mention of what hardware anything needs.
- The route lists five parts. Only "Foundations", "Language" and the first
  chapter of "Transformer" exist. Say so here.

## What was genuinely good

The inner-loop/outer-loop split. I have read a dozen blog posts about agents and
every one of them blurred "the model called a tool" with "my code called a
tool". This chapter fixes that in two bullet points, and it is a genuinely
load-bearing distinction. Also: "This loop is pure mathematics — matrix
multiplies and one squashing function. It has no memory, no state, and no idea
what a 'tool' is." That sentence alone was worth the chapter.

The tone is right too — "guess the next chunk of text, over and over, very
fast" is honest in a way most introductions aren't.

## The exercises

None. Fine for an orientation chapter.

## Pacing

Right. It is short, it does one job, it does not pretend to teach anything.
My only complaint is the mismatch between what it promises and what exists.
