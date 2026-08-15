# 07 — Tokenization

Enormous relief. No calculus, no matrices, no classes, and the ideas are things I
can hold in my head. This is the chapter I'd send to a friend. It also has the
single most satisfying "oh, THAT'S why" moment in the whole course.

## Where I got lost

**1. `zip(w, w[1:])` — the clever line I couldn't read.**

```python
for a, b in zip(w, w[1:]):
    pairs[(a, b)] += 1
```

Three new things stacked:
- `zip` — never seen, never explained.
- `w[1:]` — slicing. I've seen `w[1]` for one item; `w[1:]` with a colon and
  nothing after is new.
- Pairing a thing with a shifted copy of itself to get all the neighbouring
  pairs. That's genuinely clever and I'd never have thought of it.

I got there in the end by writing it out for `("l","o","w")`: `w` is l,o,w and
`w[1:]` is o,w, so zipping gives (l,o) and (o,w). That's every adjacent pair.
It's beautiful once you see it — but "count every adjacent pair" is such a simple
instruction that seeing it done in a way I can't read felt disproportionate. A
plain version:

```python
for i in range(len(w) - 1):
    pairs[(w[i], w[i+1])] += 1
```

...would have been instantly readable and just as correct. The course's own habit
from chapter 2 (loop version next to short version) is exactly what's needed and
it isn't here.

**2. `words = [tuple(w) + ("</w>",) for w in corpus.split()]`**

List comprehension again, plus `tuple()`, plus adding a tuple to a tuple, plus
`("</w>",)` with that dangling comma I first met in chapter 4's `.shape`. Four
unfamiliar things in one line, and it's line 4 of the chapter's main code cell.

I could not have written this. I *did* work out roughly what it produces from the
comment ("start from characters") and the later print, so I wasn't blocked — but
I read this cell as a spectator, not a participant.

**3. `(a, b), count = pairs.most_common(1)[0]`**

I gave up on this line. There's a tuple being unpacked into another tuple and a
name, from something with a `(1)` and a `[0]` on it. I know what it's *for* from
the comment ("take the most common one"). I have no idea how it works.

**4. Dictionaries appear without introduction.**

```python
examples = {
    "1234": ["123", "4"],
    ...
}
for number, toks in examples.items():
```

Curly braces with colons inside. `.items()`. In my Python class we did lists and
loops; we never did dictionaries. Also `pairs[(a, b)] += 1` earlier — indexing
with a *tuple*, on a `Counter`, and having it start at 0 automatically. That's
three assumptions about dictionaries in a course that's never mentioned them.

I'll note that this doesn't hurt much here because the *point* of these cells is
in the printed output, not the code. But it's another brick in the wall.

**5. `{a!r}` and `{number:>5}`.**

More f-string syntax I don't know (chapter 3 had `:5.1f`, chapter 5 had `:+7.3f`,
now `!r` and `:>5`). Individually trivial, but that's four different formatting
mini-languages across five chapters and none of them is ever mentioned. Little
things like this are what make a beginner think "I am not the audience for this".

**6. Exercise 3 contradicts the chapter's own number.**

The chapter says English is "Roughly 0.75 words per token — about 4 characters
each". The exercise says "averages about 4 characters per token... (Assume ~5
characters plus a space per word)".

- Route A (the 4-characters rule): 2000 words × 6 chars = 12,000 chars ÷ 4 =
  **3,000 tokens**.
- Route B (the 0.75 words-per-token rule): 2000 ÷ 0.75 = **2,667 tokens**.

Those don't agree, and the chapter gave me both rules two paragraphs apart. I
spent a while assuming I'd made an arithmetic error before realising the two
stated facts are just slightly inconsistent with each other. For a question
that's supposed to be a quick confidence-builder, that's a bad experience.

**7. Exercise 4's input isn't the same shape as the chapter's data.**

In the code cell, `words` is a list of tuples of symbols. In exercise 4, `words`
is "a list of (tuple_of_symbols, count) pairs" — a different structure, with
counts attached, that never appears anywhere in the chapter. So I can't adapt the
code I just read; I have to handle a data format I've never seen. More on this
below.

## Words I didn't know

- corpus / corpora
- morphology ("It is finding real morphology") — I guessed from context that it
  means the parts words are built from, and the example (`low` + `est`) makes it
  almost self-explaining, which is nice
- inflection ("Every typo, name, compound and inflection is a new word")
- `<unk>`
- vocabulary (in the tokenizer sense — used in chapter 1 and again here, still
  never defined as "the fixed list of all tokens the model knows")
- context window (used as if familiar: "the unit of billing and of the context
  window")
- `zip`, slicing, `tuple`, `Counter`, `.most_common`, `.items()`, `!r`, `:>5`
- UTF-8, bytes, emoji-as-tokens (Under the hood)
- embedding matrix, softmax (Under the hood — "the output softmax is often the
  single most expensive layer")
- greedy / "merges are applied greedily"
- ▁ (in the papers list, "where the ▁ convention comes from" — but the chapter
  used ␣, a different symbol, so I don't know if these are the same thing)

## Where I had to re-read

- `merge_pair`. Two passes. It's a while-loop with a manual index and an `i += 2`
  in one branch and `i += 1` in the other, which took a moment — but I got there
  entirely on my own, and the reason I got there is that it's written in plain
  Python I've been taught. This function is proof that the readable style works.
- The strawberry cell — once for the code, once because I wanted to enjoy it.
- "The same word with and without a leading space. Different tokens. Genuinely."
  The word "Genuinely" made me re-read, which I think was the intent. It worked.

## What actually clicked

This chapter is full of things that clicked. It's my favourite so far.

- **"Start with characters. Find the most common adjacent pair. Glue it together
  into a new token. Repeat a few thousand times."** Four sentences and I
  understood an entire algorithm. I could do this on paper. I could explain it to
  someone else. That's the bar and this clears it easily.
- **"Nobody wrote down 'low' or the '-est' ending. The counting found them."**
  This is the same feeling as the heatmap in chapter 2 — structure appearing out
  of nothing but counting — but this time I could actually follow every step that
  produced it. That combination (surprising result + fully understood method) is
  the best thing this course does, and it happens here more cleanly than
  anywhere else.
- **Strawberry.** I have literally seen people on TikTok laughing at ChatGPT for
  this. "The model does not receive letters. It receives opaque integers."
  And then the analogy — "like asking someone to count the letters in a word they
  only ever heard spoken" — is perfect. I now understand a thing that is
  *actually in the news*, from first principles, in four lines of code. This is
  the payoff moment of the whole course for me so far. I told my mum about it.
- **"These aren't reasoning failures. They are failures to see something that was
  thrown away before the model ever ran."** Excellent sentence. It reframes a
  whole category of "AI is dumb" jokes into something mechanical and
  understandable.
- **The arithmetic example.** "1234" → ["123","4"] but "1235" → ["12","35"].
  Seeing two numbers one apart split completely differently made the problem
  obvious and concrete. I'd never have guessed that's why models are bad at maths.
- **Why not just letters, why not just words.** Laying out the two obvious
  options and showing both fail, *before* giving the answer, is exactly the right
  structure. I understood why BPE has to exist before I saw what it was.
- **The trailing space thing.** "This is why a prompt ending in a trailing space
  can measurably change a model's output." That's a practical, weird, checkable
  fact about a thing I use, and it comes directly from the mechanism I just
  learned. Immensely satisfying.
- **The multilingual cost note.** "Languages written in other scripts routinely
  need 2–5× more tokens for the same content... costs several times as much."
  I hadn't thought about that and it's a real-world consequence that isn't just
  technical. I appreciated it being there.
- The glitch-token story in the Under the hood — Reddit usernames that survived
  tokenizer training but got filtered out of the model's training data, leaving
  tokens the model has never seen in context. This is the most interesting thing
  in the chapter and it's *hidden inside the optional panel* alongside the
  hard stuff. I only found it because I've got into the habit of opening those
  panels and skimming for English sentences. It should be in the main text.

## Questions I still have

1. Where do the token *ids* come from? The figure mentions "its numeric id" and
   the strawberry cell says "three opaque ids", but the BPE code only ever
   produces strings like `"low"`. When does `"low"` become, say, 3419? Is it just
   the position in a list? This feels like a missing half-step between "we have a
   vocabulary" and "the model gets integers", and it's the actual bridge the
   chapter's opening promised ("Text becomes integers").
2. How many merges do real tokenizers do? The Under the hood says vocabularies
   are 32k–256k — is that the same as the number of merges?
3. Does every model have a different tokenizer? If I gave GPT's token ids to a
   different model would it be gibberish?
4. `</w>` marks a word ending — but the figure talks about spaces attaching to
   the *front* of the following word. Those seem like two different conventions
   for the same problem and both appear in one chapter. Which do real tokenizers
   use?
5. If tokenization causes the strawberry problem, why hasn't anyone just fixed it
   by feeding models letters? The chapter says character-level is "ruinous"
   because of attention cost — is that still true, or is it just tradition now?
6. Are the merges applied in a fixed order when tokenizing new text? The Under
   the hood says "greedily in training order", which suggests order matters a
   lot, but the main text doesn't mention that tokenizing is a *process* at all —
   it makes it sound like a lookup.
7. What is a "context window"? It's used twice as if I know.
8. Could you deliberately find glitch tokens in a model you had access to?

## The exercises

**Exercise 1** — why sub-word pieces rather than whole words?
**b**. Completely confident. The chapter's second bullet says the vocabulary
would be "unbounded" and unseen words become `<unk>`, "an information black
hole", and (b) is that sentence restated. (c) is obviously wrong given the
chapter mentions vocabularies of 32k+. Good, fair question.

**Exercise 2** — trailing space.
**b**. Completely confident — the bold callout says almost exactly this. Again
it's more of a reading check than a thinking check, but I don't mind, because
this is a fact I actually want cemented since it affects how I type prompts.
I'll note (a) is a *slightly* true distractor — the space does also cost a token
— so a careless reader could pick it. The word "worse results" rather than "more
expensive" is what rules it out, and I had to notice that.

**Exercise 3** — tokens in a 2,000-word article.
**~3,000 tokens**, using the exercise's own hint: 2,000 words × 6 characters
(5 + a space) = 12,000 characters, ÷ 4 characters per token = 3,000.
As noted above, the chapter's other rule (0.75 words per token) gives 2,667, and
the mismatch made me doubt myself. I'd answer 3,000 because the exercise supplies
the assumption to use, but I'd be annoyed.

**Exercise 4** — write `most_common_pair(words)`.
**No, I couldn't write this**, and I'm more frustrated by this one than by the
earlier code exercises because I feel like I *should* be able to.

I understand the task perfectly: go through every word, look at each neighbouring
pair, add that word's count to a running total for that pair, then return the
pair with the biggest total. I could do this with pencil and paper right now.

What stops me is entirely Python plumbing:
- Counting things needs a dictionary, and I've never been taught one. `Counter`
  appears in the chapter but I don't know how to make an empty one or what
  `from collections import Counter` is doing.
- Unpacking `(tuple_of_symbols, count)` in a for-loop — I'd guess
  `for symbols, count in words:` from having seen `for a, b in zip(...)`, but
  it's a guess.
- "Return the pair with the highest total" — finding the max *key* of a
  dictionary. No idea.

Attempt, which I'd expect to be wrong:

```python
def most_common_pair(words):
    counts = {}
    for symbols, count in words:
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i+1])
            if pair in counts:
                counts[pair] = counts[pair] + count
            else:
                counts[pair] = count
    # now find the biggest... and here I'm stuck
    best = None
    for pair in counts:
        if best is None or counts[pair] > counts[best]:
            best = pair
    return best
```

Honestly, writing that out, I think it might work? But I invented the dictionary
syntax from what I saw in the `examples = {...}` cell and I'm not confident `if
pair in counts` is real Python. I've never been shown any of this and I'm
guessing from three sightings. That's a bad way to have to learn.

Also, as noted: the exercise's `words` (tuples *with counts*) is a different
shape from the chapter's `words` (tuples without), so I couldn't even start by
adapting the code I'd just read.

## Did I want to keep going?

Absolutely yes — this is the first chapter where I finished feeling like I
understood something real about the AI I actually use, and I want more of that.
