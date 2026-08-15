# 07 — Tokenization

No mathematical errors. Several claims about what the demonstration *shows* that the
demonstration does not show, and one Under-the-hood statement about BPE that is wrong as
written.

## Errors

### E1 — "the tokenization of a string depends on its full context." **LIKELY WRONG as stated.**

> "Because merges are applied greedily in training order, the tokenization of a string depends
> on its full context."

In every production BPE tokenizer I know of, the input is **pre-tokenized** first — GPT-2's
regex, or SentencePiece's whitespace/Unicode rules — and merges are then applied *within* each
pre-token and never across pre-token boundaries. Consequently the tokenization of a word does
**not** depend on the rest of the sentence. What *is* true, and is what the chapter's own
excellent leading-space example demonstrates, is that it depends on the whole **pre-token**,
including any leading space, and on where the pre-tokenizer chose to cut. The correct sentence
is roughly:

> "the tokenization of a word depends on the whole pre-token it sits in — including its leading
> space — not just on the letters you care about."

As written the claim would imply that `" the"` might tokenize differently in two different
sentences, which it does not.

## Imprecision

- > "Nothing is ever unrepresentable."

  Only true with a **byte-level** fallback, which is not introduced until the Under-the-hood
  panel. The chapter's own demo is character-level and, as the figure text admits, an unseen
  word "shatters into individual characters" — which works only if those characters were in the
  training corpus. Feed it 漢 and there is nothing to shatter into. The sentence should either
  wait for the byte-level paragraph or carry the condition.

- > "Within eight steps it has built low, new, and st</w> — the shared stems, and the ending
  > that slowest and newest have in common."

  I ran the cell. The merges are, in order:
  `l+o → lo`, `lo+w → low`, `low+e → lowe`, `r+</w> → r</w>`, `s+t → st`, `st+</w> → st</w>`,
  `n+e → ne`, `ne+w → new`. So `low`, `new`, `st</w>` do all exist as tokens — the sentence is
  **true**. But the very next printed line is

      'lowest' is now: ['lowe', 'st</w>']

  i.e. the word is *not* segmented as `low` + `est` or even `low` + `st</w>` — merge 3 glued the
  `e` onto `low` first, so the stem the tokenizer actually uses is `lowe`. The code comment
  then says "Nobody wrote down 'low' or the '-est' ending. The counting found them." It did not
  find `-est`; it found `-st`, and it did not use `low` for `lowest`. The prose oversells what
  is on screen, and the reader who reads the output carefully will notice. This is a good
  teaching moment being thrown away: BPE's greediness produces linguistically *wrong* stems
  routinely, and this run is a clean example of it.

- > "The same paragraph costs several times as much to process, and fills the context window
  > several times faster."

  Fine, but "2–5× more tokens" is doing a lot of work without a source. The commonly cited
  figures (Petrov et al., 2023, *Language Model Tokenizers Introduce Unfairness Between
  Languages*) run considerably higher than 5× at the tail — up to ~15× for some languages
  against GPT-family tokenizers. Understated, and uncited.

- > "the output softmax is often the single most expensive layer"

  True for small models; false for the ones the course is about. A 7B model with V = 32k and
  d = 4096 has a 131M-parameter output projection — under 2% of parameters, and a similar
  fraction of forward FLOPs at long context. The claim was true in the 2016 NMT era (where it
  motivated hierarchical softmax and sampled softmax) and has been false for a while. Flag:
  **out of date**.

- > "Exercise 3: A tokenizer averages about 4 characters per token … (Assume ~5 characters plus
  > a space per word.)"

  2000 words × 6 chars ÷ 4 = **3000 tokens**. But the chapter's own headline figure —
  "roughly 0.75 words per token" — gives 2000 ÷ 0.75 = **2667**. The two rules of thumb in the
  same chapter disagree by 12%, and the exercise does not say which one it wants. Pick one.

- > "Modern tokenizers mostly fix this by forcing digits into fixed groups."

  "Mostly fix" overstates it. Llama splits digits **individually**; GPT-4 groups up to three;
  these are different choices with different failure modes, and neither eliminates the problem
  — it becomes a right-to-left vs left-to-right grouping issue on long numbers. "Reduce"
  rather than "fix".

- The arithmetic cell's `examples` dict is labelled "Older tokenizers chopped numbers in
  inconsistent places" and then presents **invented** splits. They are plausible, but they are
  not measured, and the chapter elsewhere is scrupulous about running real code. One sentence
  saying "illustrative, not from a real tokenizer" would keep the standard.

## Overclaiming

- > "The single most famous LLM failure, explained in four lines."

  The strawberry explanation is *a* contributing cause and the chapter's version of it is one
  of the better ones I have read. But it is not the whole story, and the chapter says
  "That's the whole phenomenon." Counter-evidence the chapter should acknowledge: models can
  usually spell a word correctly when asked, letter by letter, and *still* miscount its letters
  in the same conversation — which means the spelling information is present and the failure is
  in using it, not only in the tokenizer having discarded it. "Tokenization makes it a memory
  task rather than a looking task" (the chapter's own, better formulation two paragraphs later)
  is defensible; "that's the whole phenomenon" is not.

- > "These aren't reasoning failures. They are failures to see something that was thrown away
  > before the model ever ran."

  Same objection, stated more strongly. For rhyming and syllable counting in particular I would
  want evidence before asserting the cause.

- > "This is the real algorithm."

  The cell is Sennrich et al.'s original word-level BPE with an end-of-word marker. It is a real
  algorithm, and the Under-the-hood correctly says production tokenizers are byte-level. But
  "the real algorithm" in the main text, contradicted in the panel, is the kind of thing that
  makes a reader distrust the main text.

## Derivation gaps

- Nothing needs deriving here, but one thing is asserted and is worth showing: **why** the
  greedy merge order produces a deterministic encoder. The training loop is shown; the
  *encoding* procedure (apply learned merges in learned order, repeatedly, until none apply) is
  never shown, and it is where the "trailing space" effect actually lives. The chapter explains
  the consequence without ever showing the mechanism, which is unusual for this course.
- The relationship between vocabulary size and sequence length is asserted as "a direct trade"
  with no shape. It is roughly logarithmic (Zipf), which is why doubling the vocabulary buys
  far less than half the tokens — and that is the reason the 32k–256k range exists.

## Citation check

| Citation | Verdict |
|---|---|
| Sennrich, Haddow & Birch 2016, *Neural Machine Translation of Rare Words with Subword Units* — "BPE brought to NLP" | **Correct**, and the characterisation is exactly right: BPE is Gage (1994), a compression algorithm; this paper brought it to NLP. Nice precision in the gloss. |
| Kudo & Richardson 2018, *SentencePiece* — "where the ▁ convention comes from" | Correct paper. The ▁ (U+2581) meta-symbol is SentencePiece's, so the gloss is fair. Note SentencePiece's headline contribution is *language-independent, whitespace-agnostic* subwording (and the unigram LM model, from Kudo 2018), of which ▁ is a detail — the gloss picks the smallest thing in the paper. |
| Radford et al. 2019 (GPT-2) — "introduced byte-level BPE" | **Correct.** This is the right attribution and it is often got wrong. |
| "The SolidGoldMagikarp family of tokens in GPT-2/3 came from Reddit usernames" | Matches my recollection of Rumbelow & Watkins (2023) — anomalous tokens traced largely to r/counting usernames and similar strings present in tokenizer training but scrubbed from the LM corpus. **Uncited**, and it is a blog post rather than a paper, which the chapter should say. Flag: **needs checking** on the specific mechanism ("filtered out" vs "underrepresented"), which as far as I know was inferred rather than confirmed by OpenAI. |

## What was genuinely well done

- **"The tokenizer is frozen before training starts."** Correct, important, and almost never
  stated. It is the fact that makes every other quirk in the chapter permanent, and the chapter
  puts it in exactly the right place.
- The leading-space point is correct, verifiable, actionable, and is the single most useful
  practical thing in the chapter. Making it an exercise as well as prose is right.
- The framing of the character/word dichotomy as two failure modes with subwords in between —
  and specifically pinning the character option's cost to attention's O(n²) — is honest about
  *why* the compromise exists rather than presenting it as an arbitrary design.
- The BPE cell **runs and reproduces**. I checked every merge and count.
- Byte-level BPE explained as a guarantee ("any input at all … without ever emitting an unknown
  token") with the cost stated ("rare characters taking several tokens each") — both halves,
  correctly.

## Terminology

- "token" is used for (a) a vocabulary entry, (b) an integer id, and (c) a substring of the
  input, sometimes in the same paragraph. Papers do the same, so this is arguably faithful, but
  a course could name the three once.
- The demo uses `</w>` (Sennrich's end-of-word marker) while the Under-the-hood mentions ▁
  (SentencePiece's *start*-of-word marker) and the figure caption uses ␣. Three conventions for
  the same idea, in one chapter, with no note that they are alternatives — and `</w>` marks the
  end while ▁ marks the beginning, which is the opposite convention.
- "vocabulary" is used both for the set of merge results and for the final id table. In
  byte-level BPE these differ by the 256 base bytes.
