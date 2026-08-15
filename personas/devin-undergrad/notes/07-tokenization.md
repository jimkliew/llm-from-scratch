# 07 — Tokenization

## Claims I verified

### VERIFIED (mostly) — the BPE cell's eight merges

```
merge 1: 'l' + 'o'      (seen 6x)  ->  'lo'
merge 2: 'lo' + 'w'     (seen 6x)  ->  'low'
merge 3: 'low' + 'e'    (seen 4x)  ->  'lowe'
merge 4: 'r' + '</w>'   (seen 3x)  ->  'r</w>'
merge 5: 's' + 't'      (seen 3x)  ->  'st'
merge 6: 'st' + '</w>'  (seen 3x)  ->  'st</w>'
merge 7: 'n' + 'e'      (seen 3x)  ->  'ne'
merge 8: 'ne' + 'w'     (seen 3x)  ->  'new'

'lowest' is now: ['lowe', 'st</w>']
```

The text says:

> "Within eight steps it has built `low`, `new`, and `st</w>` — the shared
> stems, and the ending that `slowest` and `newest` have in common."

All three merges do occur (steps 2, 8, 6). **But `low` is not a live symbol by
the end** — merge 3 immediately swallowed it into `lowe`. The final symbol set
after 8 merges is:

```
['</w>', 'e', 'low', 'lowe', 'new', 'r</w>', 's', 'st</w>']
```

so `low` survives only because `slow`/`slower`/`slowest` still contain it; the
`low*` words themselves are `lowe...`. And the one concrete output the cell
prints — `'lowest' is now: ['lowe', 'st</w>']` — shows neither `low` nor an
`-est` ending. The very next sentence says:

> "Nobody wrote down `low` or the `-est` ending. The counting found them."

It found `lowe` and `st</w>`. The claim survives on a technicality and the
printed evidence doesn't support it. This is fixable by saying what actually
happened — "notice it found `lowe`, not `low`, because `lower`/`lowest` share
the `e`; BPE's merges are greedy and don't respect morpheme boundaries" — which
is *more interesting* than the claim being made, and is a real property of BPE
that people get wrong.

### VERIFIED — the strawberry and arithmetic cells

Both are pure `print` statements with hardcoded token lists. They run. They also
don't *demonstrate* anything — `tokens = ["str", "aw", "berry"]` is asserted, not
produced. Given that the chapter has a working BPE two screens up and a live
tokenizer widget, hardcoding the split is a missed opportunity. Worse, it makes
a factual claim I can't check: real GPT-2 BPE tokenizes "strawberry" as
`["str", "aw", "berry"]`, which happens to be right, but the cell gives me no
way to know that and the same cell's number examples ("Older tokenizers chopped
numbers in inconsistent places") are explicitly labelled as illustrative.

### VERIFIED — Ex 3's arithmetic

2,000 words × ~6 chars (5 + space) = 12,000 chars ÷ 4 = **3,000 tokens**. Works.

## Explanation-to-code gaps

**This is the biggest one in the chapter, and it's structural: the chapter
trains a tokenizer and never encodes with it.**

BPE has two halves. Training learns an ordered merge list. *Using* it applies
those merges, in learned order, greedily, to a brand-new string. The chapter
does the first half in code and the second half only in a widget I can't run.

That matters because the second half is where all the interesting behaviour
lives, and the chapter *tells* me so:

> "Because merges are applied greedily in training order, the tokenization of a
> string depends on its full context."

> "The same word with and without a leading space. Different tokens. Genuinely."

I believe both. I cannot verify either, and I cannot write either. The `words`
variable in the training cell is a list of words already split into symbols —
there is no function anywhere that takes a `str` and returns token ids. So after
this chapter I know how a tokenizer is *built* and still cannot tokenize
anything.

It's maybe fifteen lines:

```python
merges = [...]                      # recorded during training
def encode(word):
    sym = tuple(word) + ("</w>",)
    for a, b in merges:             # in learned order — this ordering IS the algorithm
        sym = merge_pair(sym, a, b)
    return sym
```

and it would let the "trailing space" and "unseen word shatters into characters"
claims be *run* rather than asserted. Right now the two most-quoted facts in the
chapter are unverifiable from the page.

**Second gap: the training cell and Exercise 4 use different algorithms.** The
cell counts pairs over a list where every corpus occurrence is a separate entry:

```python
words = [tuple(w) + ("</w>",) for w in corpus.split()]
...
for w in words:
    for a, b in zip(w, w[1:]):
        pairs[(a, b)] += 1
```

Exercise 4 asks for the frequency-weighted form (`(tuple_of_symbols, count)`
pairs), and its success message says the unweighted version is "the classic bug
in a first BPE implementation." The chapter's own cell is the unweighted
version. It happens to be correct there only because the toy corpus has no
repeated words — which nothing in the text mentions. So the chapter shows me the
"bug" as the reference implementation, then grades me on not writing it. That
needs one comment: `# every word appears once here; real corpora need (word, count) pairs — see exercise 4`.

**Third gap: no token ids anywhere in code.** The chapter's thesis is "text
becomes integers" and "the model never sees the letters — it sees three opaque
ids." No code cell ever produces an integer. The `vocab -> id` mapping,
which is the actual output artifact of a tokenizer and the thing chapter 8's
embedding table indexes with, is never built.

## Hand-waving

- **"since attention cost grows with the square of the sequence length (chapter
  10), this is ruinous"** — forward reference used as a reason before the reason
  exists. It's correct, and chapter 10 does deliver it, so this is mild. But it
  is the only justification offered for rejecting character-level tokenization,
  and character-level models are a real, live research direction. One clause of
  honesty ("people do build character-level models; it's a genuine trade") would
  cost nothing.
- **"Modern tokenizers mostly fix this by forcing digits into fixed groups."**
  Which ones, and what groups? "Mostly" and "fixed groups" is exactly the kind
  of shrug the course elsewhere avoids. (Llama-style single-digit splitting and
  GPT-4's 3-digit groups are two different answers and it matters.)
- **"Roughly 0.75 words per token — about 4 characters each."** Fine as a rule
  of thumb, but stated with no source and immediately used for Exercise 3's
  arithmetic, which makes it feel like a measured constant.
- **"Languages written in other scripts routinely need 2–5× more tokens"** — no
  source, and it's a strong, checkable claim. I'd want a citation or a runnable
  comparison.

## Missing pieces

To build this for real I'd still need:

- **`encode` / `decode`** (above). Decode especially — how do you get text back
  out, including the `</w>` handling? Never shown.
- **Byte-level BPE.** The panel says real tokenizers start from the 256 bytes,
  not characters. That's a different algorithm from the one in the cell, and the
  panel mentions it in passing while the body teaches the character version as
  "the real algorithm". The body's phrase "Byte-pair encoding, complete. This is
  the real algorithm" is not accurate for any production tokenizer.
- **Special tokens.** `<|endoftext|>`, BOS/EOS, padding, chat-template tokens.
  Not mentioned. You cannot build a working pipeline without them.
- **Vocabulary size selection in practice** — the panel gives the trade-off well
  but no method.
- **Speed.** The cell is O(merges × corpus) with a full recount each round. Real
  BPE training uses incremental pair counts. Fine to omit, but the chapter says
  "this is the real algorithm", and the real one is not this.

## What was genuinely good

**This is the chapter that most changed how I think.** Specifically:

> "The model does not receive letters. It receives opaque integers. Asking how
> many r's are in 'strawberry' is like asking someone to count the letters in a
> word they only ever heard spoken — possible, if they happen to know the
> spelling, but it is a memory task rather than a looking task."

That analogy is the single best sentence in the course. It converts a party
trick into a structural fact, and "these aren't reasoning failures. They are
failures to see something that was thrown away before the model ever ran" is
exactly the reframing I needed.

The glitch-token passage in the panel is also excellent and is the kind of thing
that makes the subject feel real:

> "If a string appears in the tokenizer's training sample but is then filtered
> out of the model's training data, you get a token the model has essentially
> never seen in context. Its embedding stays near its random initialisation."

That's a *mechanism*, with a named example (SolidGoldMagikarp) and a cause
(Reddit usernames). Nobody else explains this properly.

"The tokenizer is frozen before training starts... Changing the tokenizer
afterwards invalidates the entire model" — short, important, and the kind of
engineering constraint that never appears in tutorials.

The BPE algorithm itself is genuinely well presented: "Start with characters.
Find the most common adjacent pair. Glue it together into a new token. Repeat a
few thousand times." Four sentences, and then working code that does exactly
that.

## The exercises

**Ex 1 (why sub-words).** Answer b. Fine.

**Ex 2 (trailing space).** Answer b. Good question — it tests the one practical
thing in the chapter. Slightly undermined by the fact that the chapter never
lets me *see* it happen in code.

**Ex 3 (predict, token count).** 3,000. Verified. Right difficulty for a
back-of-envelope question, and it's the kind of estimate I'll actually need for
cost work.

**Ex 4 (code, `most_common_pair`).** I ran the real checker against the correct
answer and against the specific bug it's designed to catch:

```
  PASS  correct
  fail  unweighted (the bug): expected ('e', 's') with a weighted count of 9, but got ('l', 'o')
                              — did you weight each pair by the word's count?
```

**This is a well-designed exercise.** The second assertion is the good one:

```python
tricky = [(("a","b"), 100), (("c","d"), 1), (("c","d"), 1)]
```

— a pair in one word seen 100 times vs a pair in two words seen once each. That
cleanly separates "count words containing the pair" from "count occurrences",
which is the actual bug. The failure message names the mistake instead of just
reporting a mismatch.

**Prompt information: sufficient** — "Weight each occurrence by the word's count
— a pair inside a word seen 50 times counts 50 times" is unambiguous.

**Difficulty: right**, about five minutes. My only complaint is the one above:
the chapter's own reference cell implements the wrong version, so a learner who
copies the pattern from the text fails their own exercise for a reason the text
gave them.

## Pacing

Right. The chapter is well-shaped: motivation, algorithm, consequences, cost.
It's the most *complete-feeling* chapter in the course despite the missing
encode step — because the "famous failures" section gives the material an
obvious payoff, which the more mathematical chapters lack.
