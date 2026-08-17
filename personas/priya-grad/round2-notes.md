# Priya — round 2 review notes

**Reviewer:** PhD candidate, computational neuroscience. Reading `personas/_course/01-orientation.md`
through `16-sampling.md` in full, including every "Under the hood" panel, as a referee would read
a textbook draft: for correctness, precision, and citation accuracy, not for pedagogy or prose.

**Scope note:** chapter numbering in this pass follows the current export (`01-orientation.md`
… `16-sampling.md`). A round-1 report exists in this same directory (`report.md`) against an
earlier numbering (its "ch 4" and "ch 5" correspond to today's ch 5 `network.md` and ch 6
`gradient-descent.md`) — the course has been re-sequenced since then, and at least one of its
findings (the `lr = 1.1` "loss goes to infinity" claim) has visibly been rewritten, though not
correctly: see finding 2 below. I did not attempt to reconcile every round-1 item against the new
numbering; this is a fresh read.

**Method:** every runnable code cell whose printed numbers I could recompute by hand or in a
Python sandbox, I recomputed. Every dated attribution was checked against what I know of the
primary sources; where I was not confident, I say so rather than assert it.

---

## Overall impression

This is a genuinely careful course. The "Under the hood" panels routinely make distinctions I
would insist on in a seminar — permutation-equivariance vs. invariance (ch. 11), the difference
between the unit-variance claim as an ensemble average vs. a per-head guarantee (ch. 11), the
tokenizer-dependence of perplexity (ch. 10), the honest caveat on analogy arithmetic excluding
its own inputs (ch. 9), the Werbos/Linnainmaa/Parker/LeCun prehistory of backprop (ch. 7). Several
of these are more rigorous than what a working ML engineer would produce.

Against that, there is a recognisable failure mode: numbers and cross-references that were true
under an earlier draft and were not re-verified after later edits. Two of my top findings (2 and
3 below) are exactly this — a sentence citing a specific number or chapter that is either
arithmetically wrong or points at the wrong place, sitting right next to code or other prose that
would have caught it if run/checked. This is a correctable, mechanical problem, not a conceptual
one, which is worth saying plainly: fix these and the course's rigor is close to what its best
sections already promise.

---

## Findings, in the order given below

Ranked: outright errors → overclaims → omissions → polish.

### 1. Ch 6 (`gradient-descent.md`) — self-reference points at the wrong chapter

> "Which leaves exactly one question: how do you get the slope for a billion weights without
> nudging each one separately? **That is chapter 6**, and the answer is what made all of this
> possible."

This sentence is *inside* chapter 6. The question it poses — computing a gradient for a billion
parameters without one forward pass per parameter — is answered by backpropagation, which is
chapter 7, whose opening section is built entirely around this exact question ("Doing that the
obvious way is hopeless…"). "That is chapter 6" should read "chapter 7." As written, the text
promises the reader an answer in the chapter they are currently reading and does not deliver one
there.

**Correction:** "That is chapter 7, and the answer is what made all of this possible."

### 2. Ch 6 — the `lr = 1.1` divergence numbers don't match the code three lines above them

> "Run it, then set lr = 1.1 and run it again. Every step now multiplies the loss by 1.44: about
> 1,400× larger after twenty steps, **1.5 million× after forty**, and growing without bound."

I ran the cell's own code (`w = -2.5`, `lr = 1.1`, `loss(w) = (w-1.5)**2 + 0.4`, 40 steps,
`history.append(loss(w))` *before* each update). Recomputing:

- ratio after 20 real updates: **≈ 1,434×** — matches "about 1,400×."
- ratio after 40 real updates: **≈ 2,107,540×** (≈ 2.1 million), not 1.5 million.

The "1.5 million" figure (I get 1,463,569×) is the ratio at 39 updates, not 40 — because
`history` is appended *before* the update inside the loop, so `history[-1]` after `range(40)`
reflects only 39 completed updates; the 40th update's resulting loss is computed but never
recorded. The "twenty steps" figure happens to line up because of how the off-by-one lands, but
the "forty steps" figure is quietly one step short and about 30% low as a result. This is exactly
the kind of "ran it once, then edited the prose independently" numeric drift round 1 flagged in
this same cell under different specific text — the underlying editorial risk hasn't gone away,
only the symptom has moved.

**Correction:** either recompute against the actual loop (≈ 2.1 million× after 40 completed
updates) or state the number that the code as written actually produces (≈ 1.46 million after the
39 updates reflected in `history[-1]`), and say which.

### 3. Ch 7 (`backprop.md`) — "a single sixteen-year gap" contradicts the course's own chapter 4

> "Rumelhart, Hinton and Williams in 1986 who made the field pay attention. So the usual story of
> **a single sixteen-year gap** is too tidy…"

1986 − 1969 = 17, not 16. This isn't a nitpick about which popular retelling is being debunked —
it contradicts the course's *own* chapter 4, which states the timeline correctly: "It took
**seventeen** years to answer them — and the answer is chapter 7," and titles chapter 4 itself
"The four-point puzzle that stopped the field for **seventeen** years." Two chapters, same claim,
two different numbers, only one of them arithmetically possible.

**Correction:** "the usual story of a single seventeen-year gap is too tidy" (and the surrounding
point — that Linnainmaa 1970, Werbos 1974, and Parker/LeCun c. 1985 all preceded 1986 — is good
history and doesn't need the wrong number to make its case).

### 4. Ch 3/6/7/14 — the vanishing-gradient problem is discussed at length and never once attributed to Hochreiter

The course returns to vanishing/exploding gradients repeatedly and with real technical content:
ch. 3's under-the-hood gives the 0.25^L sigmoid-derivative argument and calls it "the single
biggest reason deep networks didn't work before roughly 2011"; ch. 6 raises it again for the
narrow-valley/condition-number discussion; ch. 7 states "this is the vanishing and exploding
gradient problem, and it is why deep networks were considered untrainable for so long"; ch. 14
invokes it again to motivate residual connections. At no point is **Hochreiter (1991)** cited —
the diploma thesis (Sepp Hochreiter, in German, supervised by Schmidhuber) that first
characterised the problem rigorously, nor its standard English-language successor, **Bengio,
Simard & Frasconi (1994)**, "Learning long-term dependencies with gradient descent is difficult,"
which is the paper most ML courses cite for exactly the 0.25^L-style argument the course makes.
For a course this careful about crediting Linnainmaa/Werbos/Rumelhart correctly (ch. 7), omitting
the canonical citation for a phenomenon invoked four separate times is a real gap, not a stylistic
one — a referee would ask for it by name.

**Correction:** add Hochreiter (1991) and/or Bengio, Simard & Frasconi (1994) to the "Papers
linked" list of whichever chapter first raises the vanishing-gradient argument in full (ch. 3),
and a one-line cross-reference from ch. 6/7/14.

### 5. Ch 3 & 14 — GELU is used in running code and named explicitly, but is never cited anywhere in the course

Chapter 3 tells the reader GELU is "a smooth approximation... used in most transformers,
**including the one you'll train in chapter 14**." Chapter 14's `block()` demo then implements
and uses it (the tanh approximation, correctly). Nowhere — not chapter 3's prose, not chapter 14's
"Papers linked" list, which otherwise cites He et al. 2016, Ba/Kiros/Hinton 2016, Zhang & Sennrich
2019, Xiong et al. 2020 and Geva et al. 2021 for every other named technique in the same
paragraph — is Hendrycks & Gimpel, "Gaussian Error Linear Units (GELUs)" (2016), cited. This is
the kind of omission that stands out precisely because the surrounding citation hygiene is
otherwise good: dropout, layer norm, RMSNorm, residual connections and Adam are all correctly
sourced elsewhere in the course, and GELU is on the same tier of "canonical thing you cite when
you name it."

**Correction:** add Hendrycks & Gimpel (2016) to chapter 14's "Papers linked."

### 6. Ch 11 — "attention, invented" is credited to Bahdanau et al. 2014 without qualification

> **Papers linked:** "2014 — Neural Machine Translation by Jointly Learning to Align and
> Translate — Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio — **attention, invented**"

Bahdanau et al. 2014 is the correct, standard citation for introducing content-based attention
into neural machine translation, and I would not want it removed. But "invented" as an unqualified
verdict overstates the case: Graves' "Generating Sequences With Recurrent Neural Networks" (2013)
used a closely related content-based alignment mechanism (a mixture of Gaussians attending over an
input sequence) for handwriting synthesis roughly a year earlier, and is usually credited in
careful treatments as prior or parallel art. This doesn't demand removing Bahdanau — it is still
the paper that made the mechanism central to NLP and the one the field actually built on — but
"attention, invented" is a stronger and less careful claim than the rest of this course's
historical writing (which elsewhere, e.g. on Minsky & Papert, is unusually careful to avoid tidy
just-so narratives).

**Correction:** either soften to "attention, brought to NLP" or add a clause noting Graves (2013)
as earlier related work, consistent with the course's own standard elsewhere (cf. ch. 7's
treatment of backprop's multiple independent discoveries).

### 7. Ch 3 — the universal approximation theorem is attributed solely to Cybenko (1989), which is narrower than the claim made

> "A network with one hidden layer and enough units can approximate any continuous function on a
> bounded domain to any accuracy — the universal approximation theorem (Cybenko, 1989)."

Cybenko's 1989 result is specifically for **sigmoidal** squashing functions. The course's own
networks — in this same chapter, and everywhere thereafter — are built on ReLU. The version of
universal approximation that actually covers the activation function this course uses is a later
result (Leshno, Lin, Pinkus & Schocken, 1993, showing the property holds for essentially any
non-polynomial activation; Hornik, Stinchcombe & White, 1989, is the other standard citation for
the general multilayer-feedforward version). As written, the citation is accurate for what
Cybenko actually proved but is attached to a broader claim than that paper supports, in a chapter
whose running example is exactly the activation function Cybenko's proof doesn't cover.

**Correction:** either narrow the claim ("for sigmoid units — Cybenko, 1989") or broaden the
citation (add Leshno et al., 1993, for the ReLU-covering version).

### 8. Ch 12 — a forward reference to "chapter 18" that cannot currently be checked and does not match the course's own roadmap

> "At inference the keys and values for every past token are cached **(chapter 18)**…"

The course's own README lists what comes after chapter 16: *scaling, alignment, inference,
protocol, agent-loop, papers* — six titles, meaning the content this footnote describes (KV-cache
at inference) would land on the third of those, i.e. chapter 19 by the stated ordering, not 18.
Since none of chapter 17 onward exists yet, this can't be verified either way, but the number as
given is inconsistent with the only roadmap the course itself publishes. Low stakes, but the kind
of dangling reference that will read as an error to any reader who counts.

**Correction:** either drop the specific chapter number until the later chapters are written and
the numbering is fixed, or update it to match the published roadmap.

### 9. Ch 3 and Ch 5 have no "Papers linked" section at all, despite naming citable results in prose

Every other chapter (4, 6–16) ends with a "Papers linked" list. Chapters 3 and 5 do not, despite
naming specific attributable results in their Under-the-hood panels: ch. 3 names "the universal
approximation theorem (Cybenko, 1989)" in running prose with no corresponding entry anywhere; ch.
5 names "Montúfar et al., 2014" (region-counting) and describes He initialisation without citing
He, Zhang, Ren & Sun (2015), "Delving Deep into Rectifiers." This is inconsistent citation
practice across an otherwise citation-conscious course, not a factual error, but a referee would
ask for both lists to exist.

**Correction:** add "Papers linked" sections to chapters 3 and 5 with the four citations above.

### 10. Ch 3/14/15 — an unflagged inconsistency between "the model you'll train in ch. 14" (GELU) and the model actually trained in ch. 15 (ReLU)

Chapter 3 promises GELU "in the one you'll train in chapter 14." Chapter 14's illustrative
`block()` does use GELU. But chapter 15, "Train one yourself" — the chapter where the reader
actually trains a model in-browser — uses plain ReLU in both the forward pass (`h = np.maximum(0,
hpre)`) and explicitly in the backward pass (`# ReLU gate`). This isn't wrong on its own terms —
ReLU is a defensible simplification for a hand-differentiated NumPy model, and simpler to verify
against finite differences — but chapter 3's specific promise ("the one you'll train") is not
what chapter 15 delivers, and nothing in chapter 15 flags the substitution. A reader who took
chapter 3's forward reference literally and went looking for `gelu()` in the model they're about
to train and check gradients on would be confused about which chapter's code is authoritative.

**Correction:** either change ch. 3's forward reference to say "chapter 14's block" specifically
(not "the one you'll train"), or add one line in ch. 15 noting the ReLU-for-simplicity swap.

### 11. Ch 9 — "dropout" appears on no chapter's citation list, and is never mentioned in the course at all

Not an error, but worth flagging given how central it is to the standard transformer training
recipe: dropout (Srivastava et al., 2014) is never named, defined, or cited anywhere in chapters
1–16, including chapter 14 (the block) and chapter 15 (the only chapter that actually trains a
model). This is defensible for a toy character-level demo trained on a ~2,000-character corpus
repeated twelve times, where overfitting-via-memorisation is arguably the point rather than a
failure mode — but a reader coming from a real training recipe will notice its total absence and
the course doesn't explain why it's been left out.

**Correction:** a single sentence in ch. 14 or 15 noting dropout's role and why the toy model
omits it would close this gap cheaply.

### 12. Ch 9 — the word2vec citation names the wrong paper in the pair for what's being claimed

> "Levy and Goldberg showed in 2014 that **word2vec's skip-gram with negative sampling** is
> implicitly factorising a shifted PMI matrix." — cited alongside "2013 — Efficient Estimation of
> Word Representations in Vector Space — Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean."

The paper cited (Mikolov et al., ICLR workshop 2013) introduces CBOW and skip-gram trained with
hierarchical softmax; negative sampling — the specific mechanism Levy & Goldberg's result is
about — was introduced in the companion paper, Mikolov, Sutskever, Chen, Corrado & Dean,
"Distributed Representations of Words and Phrases and their Compositionality" (NeurIPS 2013).
Both papers are usually cited together for exactly this reason. As it stands, the "Papers linked"
list points the reader at the paper that doesn't contain the mechanism the adjacent claim is
about.

**Correction:** add the second 2013 Mikolov et al. paper alongside the first, or retitle the
existing entry's description to match what it actually contains.

---

## Smaller items noted but not ranked above

- Ch. 4's "Papers linked" list (Rosenblatt 1958, Novikoff 1962, Minsky & Papert 1969, Rumelhart/
  Hinton/Williams 1986) omits Werbos (1974) even though the surrounding prose frames 1986 as "the
  seventeen-years-later answer." Chapter 7 corrects this well when read on its own, but a reader
  who stops at chapter 4 (or only skims "Papers linked" boxes) is left with the tidy-but-incomplete
  version the course elsewhere goes out of its way to debunk.
- Ch. 11's claim that RNN training "cannot be parallelised" is true only across the time
  dimension of a single sequence (parallelism across the batch dimension is unaffected); the
  surrounding sentence makes this clear from context but the bare clause, read in isolation, could
  be over-read.
- Ch. 6's "Cauchy 1847... the first description of gradient descent" is the standard attribution
  but is itself mildly contested among historians of optimisation (Lemaréchal, 2012, "Cauchy and
  the Gradient Method," argues Cauchy's method isn't quite modern gradient descent as usually
  understood); not worth a rewrite, but a stronger course might hedge "the first description" to
  "the earliest widely-cited description."
- Rosenblatt's death date (11 July 1971, on his 43rd birthday) checks out arithmetically against
  his birth date (11 July 1928) and is correctly stated.

---

## What I would keep exactly as written

- Ch. 11's equivariance/invariance distinction for attention, stated with the correct formal
  definitions of both and an explicit note on which one is false here. This is the single most
  precise paragraph in the course on a point most treatments get sloppy about.
- Ch. 11's caveat that the √d_k scaling is "a good average-case correction, not a per-head
  guarantee" — a genuinely subtle point, correctly derived (I checked the √(2/d_k) claim; it's
  right).
- Ch. 7's backprop-prehistory paragraph (Linnainmaa 1970 → Werbos 1974 → Parker/LeCun ~1985 →
  Rumelhart et al. 1986) — the most historically careful section in the course, undercut only by
  the arithmetic slip in finding 3.
- Ch. 15's insistence on checking the hand-derived backward pass against finite differences before
  trusting it, with a worked example of what breaks (dropping the √d_k term) and how the check
  catches it silently otherwise. This is good scientific practice, stated as such.
