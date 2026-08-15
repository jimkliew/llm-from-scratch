# 08 — Embeddings

Contains the course's most honest paragraph (the analogy caveat) and, forty lines above it, a
demonstration that is rigged in exactly the way the caveat warns about — without saying so.
One certain error in a code comment.

## Errors

### E1 — the analogy in the code comment is stated backwards. **CERTAIN.**

> ```python
> # "king is to man as queen is to ___"
> target = vecs["king"] - vecs["man"] + vecs["woman"]
> ```
> `print("closest word:", best[0], ...)`  →  prints **queen**

The analogy `a : b :: c : ?` is solved by `b − a + c`. The code computes
`king − man + woman`, which is `a = man, b = king, c = woman` — i.e.
**"man is to king as woman is to ___"**, answer *queen*. Verified: the code prints
`queen (1.000)`, with `princess` 0.816 and `prince` 0.500.

The comment as written, "king is to man as queen is to ___", is `a = king, b = man, c = queen`,
whose answer would be **woman**, and which corresponds to the vector `man − king + queen`. The
comment and the code disagree, and the comment is the wrong one.

The chapter's own figure caption gets it right ("Computes b − a + c"), which makes this a
straightforward slip — but it is in the one place a reader will look to understand what the
arithmetic means.

### E2 — the demonstration does not demonstrate what the prose says it does. **CERTAIN (about the arithmetic); a design defect rather than a false sentence.**

> `"man": np.array([0.0, 0.0, 0.0])`
> …
> `# The subtraction isolates "royalty" as a DIRECTION.`

`man` is the **zero vector**. Therefore `king − man + woman` is *identically* `king + woman`:
nothing is subtracted, and the claim that "the subtraction isolates royalty as a direction" is
not exercised by a single arithmetic operation in the cell. Whatever the reader concludes from
watching this run, they have not seen the parallelogram property.

Two further consequences of choosing `man = 0` that the chapter does not mention:
- `cos(target, man)` is `0/0`. The `+ 1e-9` in the denominator silently returns 0.0 instead of
  raising, so `man` is ranked last rather than flagged as undefined. Cosine similarity is
  simply not defined against the zero vector, and the cell quietly pretends otherwise.
- the three "dimensions" are labelled royal/female/young and the words are placed on the
  vertices of a cube by hand, so the parallelogram holds **by construction**. Nothing is
  discovered. The cell is a check that vector addition works, presented as evidence about
  meaning.

The fix is trivial and would make the cell honest: give `man` a non-zero vector (say
`[0, 0, 0.3]` for "not royal, not female, adult") so that the subtraction does something, and
say plainly that these vectors are constructed to satisfy the property being illustrated.

## Imprecision

- > "Rare words end up with larger-norm, less reliable vectors, and very frequent words drift
  > toward the centroid of everything."

  I believe the first half is **backwards**, and I want to flag it rather than assert it.
  In word2vec and GloVe, a rare word receives few gradient updates and its vector stays near
  its small random initialisation, giving it a *small* norm; Schakel & Wilson (2015) report
  vector norm **increasing** with term frequency (jointly with context consistency). The
  well-documented rare-word pathology is that rare embeddings **cluster together** in a narrow
  region and are unreliable (Gong et al., 2018, *FRAGE*), which is a different geometric fact
  from "larger norm". The second half — frequent words drifting toward the centroid — I also
  find doubtful; the usual finding is the reverse (frequent words sit far from the rare-word
  cluster). Flag: **needs checking; I suspect it is reversed.** The *conclusion* — that cosine
  is untrustworthy across frequency bands — is right regardless.

- > "the Johnson–Lindenstrauss lemma says you can pack exponentially many near-orthogonal
  > directions into d dimensions"

  This is not the statement of JL. JL says: for any n points in any dimension and any ε, there
  is a map into k = O(ε⁻² log n) dimensions preserving all pairwise distances to within (1 ± ε).
  The near-orthogonal packing fact — that exp(Ω(ε²d)) unit vectors with pairwise |cos| ≤ ε exist
  in R^d — is a *related* concentration result (and is usually proved by the same Gaussian
  argument), but attributing it to JL will confuse a reader who then goes and reads JL. Say
  "a Gaussian concentration argument (of the kind behind Johnson–Lindenstrauss)".

- > "GloVe made the connection explicit by fitting log co-occurrence counts directly."

  The sentence sits immediately after Levy & Goldberg and reads as though GloVe followed them
  and formalised their result. Both are 2014 and independent — GloVe (EMNLP, Oct 2014) and
  Levy & Goldberg (NIPS, Dec 2014). GloVe was proposed as its own model with a weighted
  least-squares objective on log co-occurrences, not as an explication of word2vec. Reorder or
  rephrase.

- > "Each row is one word's profile of company — a vector, already. It just needs cleaning up."

  "Cleaning up" undersells what PPMI + PCA does. PPMI is a specific reweighting with known
  properties (it is the pointwise mutual information, positive-clipped); truncated SVD/PCA on
  it is a specific factorisation — and Levy & Goldberg's result, cited two pages later, is
  precisely that this is *the same object* SGNS approximates. The chapter has the ingredients
  for a sharp statement and settles for "cleaning up".

- > "A vocabulary of 100,000 tokens and 4,096 dimensions is a 410-million-entry matrix"

  Correct (409,600,000). Worth adding that in most modern models this matrix is **tied** with
  the output projection, which is exactly why chapter 7's "the output softmax is expensive"
  claim and this one are about the same parameters.

- The co-occurrence cell counts a symmetric window by adding to both `C[i,j]` and `C[j,i]`.
  If a word co-occurs with **itself** inside the window the diagonal gets +2 for one event.
  Harmless here, but the cell is presented as "the raw material".

- The window is "within 3 positions" **of the raw token stream**, but stopwords were removed
  from `vocab`, not from `tokens`. So "the cat sat" and "cat the sat" would give different
  windows. Fine, but the comment says "within 3 positions of each other" as if the filtered
  vocabulary were the sequence.

## Overclaiming

- > "Here is the part that genuinely surprised people in 2013."

  Fair, but the linked paper (Mikolov, Chen, Corrado & Dean, *Efficient Estimation*) is not
  where the linguistic-regularity result was made; that is Mikolov, Yih & Zweig, *Linguistic
  Regularities in Continuous Space Word Representations*, NAACL 2013, and the offset property
  was observed earlier still in Mikolov's RNNLM work. *Efficient Estimation* does report the
  analogy task, so the citation is not wrong — but if the chapter wants the paper where
  "directions carry meaning" was established, it is a different one.

- > "so by the upper layers 'bank' in a sentence about rivers and 'bank' in a sentence about
  > loans have moved far apart."

  This is the standard story and there is real evidence for it (Peters et al. 2018; Ethayarajh
  2019 measured contextual self-similarity across layers). But "far apart" is stated without
  qualification, and Ethayarajh's actual finding is more interesting and less tidy:
  representations in upper layers become *anisotropic*, occupying a narrow cone, so raw cosine
  distances there are compressed and hard to interpret. Uncited, and the confident version is
  the less accurate one.

## Derivation gaps

- **The parallelogram is asserted, and the chapter has everything needed to derive the one
  condition under which it is exact.** If `v_king − v_man = v_queen − v_woman = r` exactly, then
  `argmax_w cos(v_w, v_king − v_man + v_woman)` is `queen` with cosine 1 — trivially. The
  interesting statement is what happens when the offsets only *approximately* agree, and how the
  cosine objective (which is what is actually maximised — Levy & Goldberg's 3COSADD) interacts
  with vector norms. That is a page the reader of this chapter could follow and would learn from.
- PPMI is introduced with `expected = row * col / total` and no statement that this is
  `p(x)p(y)·N`, so the log ratio is `log p(x,y)/(p(x)p(y))` — the definition of PMI. The code
  computes it correctly; the chapter never writes the definition down.
- "clip negatives: unreliable on small data" is the right reason but is one clause. The full
  reason (negative PMI requires reliably estimating the *absence* of co-occurrence, which needs
  far more data than estimating presence) is two sentences and is the standard justification.

## Citation check

| Citation | Verdict |
|---|---|
| Mikolov et al. 2013, *Efficient Estimation of Word Representations in Vector Space* | Correct paper; see Overclaiming — arguably the wrong one for the specific claim it is attached to. |
| Pennington, Socher & Manning 2014, *GloVe* | Correct. The **characterisation** ("made the connection explicit") is not what the paper did. |
| Levy & Goldberg 2014, *Neural Word Embedding as Implicit Matrix Factorization* — "why counting and predicting converge" | **Correct and correctly characterised.** SGNS implicitly factorises the PMI matrix shifted by log k. This is the best citation in the chapter and the gloss is accurate. |
| Bolukbasi et al. 2016, *Man is to Computer Programmer as Woman is to Homemaker?* | Correct. One tension worth noting: the chapter's own "Honest caveat" observes that the original analogy demonstrations excluded the input words — and Nissim, van Noord & van der Goot (2020) argued that this same exclusion is what manufactures some of Bolukbasi's headline analogies. The chapter states the methodological objection and then cites, without it, a paper the objection applies to. Flag: **worth reconciling**. |
| "You shall know a word by the company it keeps" — Firth | **Correctly hedged** ("usually quoted in J.R. Firth's phrasing"). Firth 1957, *A synopsis of linguistic theory*. Good. |

## What was genuinely well done

- **The "Honest caveat" paragraph is the best thing in the course so far.** It states that
  analogy arithmetic is oversold, gives the condition under which it works, and — the part
  nobody ever admits — discloses that the original demonstrations excluded the input words,
  and that without the exclusion the nearest vector is usually an input. That is a genuine
  methodological disclosure and it is correct. It should be the model for the rest of the
  course. (Which makes E2, forty lines above it, all the more frustrating.)
- Motivating embeddings by showing one-hot's failure *numerically* — every pair scores exactly
  zero — is much better than asserting that ids "carry no meaning".
- The static-vs-contextual box is correct, is placed exactly where the reader will otherwise
  form the wrong model, and correctly identifies the embedding table as *only the input*.
- The high-dimensional geometry paragraph is right on the facts (near-orthogonality of random
  vectors, volume near the surface) and, importantly, closes with the honest consequence: the
  2-D plot the reader has been looking at is a heavy projection and adjacency in it may be an
  artefact. Undermining your own figure is the correct thing to do here.
- Naming the frequency bias of cosine at all. Most treatments do not.

## Terminology

- "embedding" is used for (a) the static count-based vectors of this chapter, (b) the learned
  input table E, and (c) implicitly, the contextual vectors at layer k. The chapter's own
  static-vs-contextual box shows the author is aware; the word is still doing three jobs.
- "PPMI" is used before it is expanded. The code comment defines it operationally
  ("do these two co-occur MORE than chance predicts") but the acronym is never unpacked
  (positive pointwise mutual information), and "PMI" appears only as a variable name.
- "PCA" and "the first two principal components" appear with no definition; this is the one
  chapter where a reader without linear algebra is left behind entirely, which is a departure
  from the course's stated standard ("Nothing. Not linear algebra").
- E ∈ R^{V×d} with `x_t = E[token_t]` — good, standard, matches papers. Keep.
