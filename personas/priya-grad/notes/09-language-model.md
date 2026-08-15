# 09 — Predicting the next token

Strong chapter. One certain citation error (a well-known experiment attributed to the wrong
paper and the wrong year), and one overclaim about maximum likelihood.

## Errors

### E1 — Shannon's letter-guessing experiment is attributed to 1948. **CERTAIN.**

> "Shannon got here first. In 1948 Claude Shannon estimated the entropy of written English at
> roughly 1 bit per character, by having people guess successive letters."

Wrong paper and wrong year. The guessing experiment — showing subjects a prefix and asking them
to guess the next letter, then deriving upper and lower bounds on the entropy from the guess
statistics — is **Shannon (1951), *Prediction and Entropy of Printed English*, Bell System
Technical Journal 30(1):50–64**. The 1948 paper, *A Mathematical Theory of Communication*, is
where entropy is defined and contains the famous *n*-gram approximations to English
(the "XFOML RXKHRJFFJUJ…" progression), but it contains no human-prediction experiment and no
1-bit-per-character estimate; the order-of-magnitude figures there are considerably higher
(around 2.3 bits/character for the word-level approximation, and Shannon's letter-level
estimates from letter frequencies alone are ~4.1 bits/character).

Two further precision issues in the same sentence:

- The 1951 result is a **range**, not a number: Shannon's bounds are roughly 0.6–1.3 bits per
  character for 100-character contexts. "Roughly 1 bit" is a fair summary of the mid-range but
  should be given as a range, since the width of that range is the point of the paper.
- > "That number is a floor on how well any model can do"

  Not quite. The true entropy rate of English (if it exists) is a floor on achievable average
  cross-entropy — that part is right. But Shannon's *estimate* is not that floor; the
  human-guessing procedure yields an estimate that is, if anything, an **upper** bound on the
  entropy (human predictors are not optimal predictors), which is why Cover & King (1978)
  revisited it with a gambling procedure and got 1.3 bits. So the sentence attributes to a
  1951 estimate the status of a proven bound. The honest version: "the entropy rate is a floor;
  Shannon's experiment gives our best handle on where that floor sits."

  This matters concretely for a modern reader: character-level models have been reported below
  1 bit/character on some corpora, and the chapter as written implies that is impossible.

The correction is small — change "In 1948" to "In 1951", add the paper to the linked list, and
give a range — but as it stands the chapter links the 1948 paper directly under a claim about
an experiment in a different paper.

## Imprecision

- > "the number of possible contexts grows as V^n — with a 50,000-token vocabulary, there are
  > 1.25 × 10¹⁴ possible trigrams."

  Two different quantities in one sentence. For an *n*-gram model the number of **contexts** is
  V^(n−1) — for trigrams, 50,000² = 2.5 × 10⁹. The number of **trigrams** is V³ = 1.25 × 10¹⁴
  (correct arithmetic, verified). Both numbers make the point; conflating "contexts" with
  "n-grams" in a sentence whose entire job is to be precise about counting is careless.

- > "A perplexity equal to the vocabulary size means the model learned nothing."

  Means the model is **uniform** over the vocabulary. A model can have learned a great deal
  (say, unigram frequencies) and still have perplexity below V; and a model can be *worse* than
  uniform, with perplexity above V, which is worth saying because it is what a diverging
  training run looks like.

- > "Good models on English are in the low tens."

  Needs the qualification the chapter itself supplies one sentence later — perplexity is
  tokenizer-dependent, so a bare number is meaningless without also saying *which* tokenizer and
  *which* corpus. Word-level perplexity on WikiText-103 and subword perplexity on a web corpus
  are different scales. Say the corpus.

- > "Assign a probability approaching zero to something that then happens and the loss
  > approaches infinity — which is exactly the pressure you want."

  It is exactly the pressure you want *and* it is the reason training runs die on a single
  mislabelled example, the reason logits are clamped in practice, and the reason label smoothing
  exists. The chapter presents an unbounded loss as purely a virtue.

- > "That asymmetry is what teaches calibration."

  Loose. The precise statement is available and is not harder: **log loss is a strictly proper
  scoring rule**, so its expected value is uniquely minimised by reporting the true conditional
  distribution. That is a one-line, checkable claim; "teaches calibration" is a vibe. It is also
  worth noting that the property holds for the *population* minimiser, and that instruction-
  tuned models are empirically **less** calibrated than their base models (OpenAI reported
  exactly this for GPT-4 pre- and post-RLHF), so the reader should not carry away that
  cross-entropy training guarantees a calibrated deployed model.

- > "Softmax does two jobs: every output is positive, and they add to 1."

  Three jobs. The third — that it is invariant to adding a constant to all logits, which is why
  the `x - x.max()` trick is exact rather than approximate — is stated in the exercise hint but
  never in the text, and it is the interesting one.

## Overclaiming

- > "It also happens to be exactly the negative log-likelihood, so minimising it is maximum
  > likelihood estimation, with all the statistical guarantees that brings."

  The first two clauses are correct. "**All the statistical guarantees that brings**" is not.
  MLE's asymptotic guarantees — consistency, asymptotic normality, efficiency (the Cramér–Rao
  bound) — require: correct specification (the true distribution is in the model class),
  identifiability, i.i.d. sampling, a compact/regular parameter space, and interior optima.
  For a neural language model on natural text, **none** of these hold: the model is misspecified,
  the parameterisation is massively non-identifiable (permutation and scaling symmetries), the
  data are not i.i.d., and the optimiser does not find the global maximum. What survives
  misspecification is convergence to the KL-projection of the truth onto the model class
  (White, 1982, quasi-MLE) — which is a real and useful statement, and is the one to make.

  This is the kind of sentence I was told this course avoids, and it is in the Under-the-hood
  panel written for readers who would notice.

- > "it is the single economic fact that made large language models happen."

  About self-supervision. It is *a* necessary condition. Transformer parallelism and GPU
  economics are two more, and the chapter argues for the first of those itself in chapter 10.

- > "That is the whole of what a language model does."

  Consistent with chapter 1, and carries the same caveat: true of the pretraining objective,
  not of an RLHF'd model's actual optimisation target.

## Derivation gaps

- **Perplexity is defined but never connected to its interpretation.** The chapter says PPL
  answers "how many options was the model effectively choosing between?" — the justification is
  one line: if the model puts probability 1/k on the realised token at every step, the average
  log-loss is log k and PPL = k exactly. Without that the exponential looks arbitrary.
- **The link between cross-entropy and Shannon entropy is never drawn**, despite both appearing
  in the same panel. H(p, q) = H(p) + D_KL(p‖q) ≥ H(p), with equality iff q = p, is the sentence
  that makes "1 bit per character is a floor" *true* rather than asserted — and it is also the
  proper-scoring-rule statement, and the maximum-likelihood statement. One identity closes
  three of the gaps in this chapter.
- The "why cross-entropy and not accuracy" argument is good but stops one step short: accuracy
  is not merely flat, it is **piecewise constant**, so its gradient is zero wherever it exists
  and undefined on a measure-zero set. That precision is free and is what "cannot train
  anything" actually means.

## Citation check

| Citation | Verdict |
|---|---|
| Shannon 1948, *A Mathematical Theory of Communication* — "entropy, and language modelling as compression" | Paper is real and correctly titled. **The claim attached to it belongs to Shannon 1951.** See E1. |
| Bengio et al. 2003, *A Neural Probabilistic Language Model* — "learned embeddings to beat the sparsity problem" | **Correct**, and an accurate one-line summary of the paper's actual contribution. (JMLR 3:1137–1155; NIPS 2000 for the earlier version.) |
| Chen & Goodman 1999, *An Empirical Study of Smoothing Techniques for Language Modeling* — "the state of the art before neural models" | **Correct.** Computer Speech & Language 13(4), 1999; the ACL-96 version is the shorter one. Fair characterisation. |
| "Kneser–Ney, which is still a strong baseline" | Fair — modified Kneser–Ney remains the reference n-gram baseline, and Chen & Goodman is the paper that established it as such. Consistent with the cited source, which is good practice. |
| **Missing: Shannon 1951**, and **missing: Cover & King 1978** if the 1-bit figure is going to be given as a number. |

## What was genuinely well done

- > "Note that perplexity is only comparable between models sharing a tokenizer — a different
  > tokenizer changes what a 'step' is."

  Correct, essential, and omitted from most published comparisons. This one sentence would
  save a reader from misreading half the tables in the literature.
- **"Why cross-entropy and not accuracy."** The right question, asked explicitly, answered
  correctly. Nobody asks it and everybody wonders.
- The progression counting → bigram generation → "locally fine, globally nonsense" → *why* →
  attention is well constructed, and the diagnosis ("counting cannot generalise; it can only
  look things up") is exactly right and is stated as the crisp version rather than a vague one.
- Splitting the failure into **two** named problems (generalisation, and long selective context)
  and assigning each to a chapter is good structure and, importantly, is an accurate division —
  embeddings really do address the first and attention really does address the second.
- Numeric claims all check out: −ln(0.01) = 4.605 ("the loss is 4.6"), 50,000³ = 1.25 × 10¹⁴,
  −ln(0.5) = 0.69 for exercise 3.
- The temperature parameter is introduced in the softmax formula and explicitly deferred, rather
  than silently appearing. Good discipline.

## Terminology

- "logit" is introduced correctly as the raw score. Worth noting for a statistics-literate
  reader that this is a *different* usage from the logit **function** log(p/(1−p)) — the two
  coincide only up to an additive constant, in the binary case. I spent a moment confused.
- "probability for every token in the vocabulary being the next one" — good, precise, and the
  chapter sticks to it.
- P(x_t | x_1, …, x_{t−1}) is written correctly and consistently. Chapter 10's Under-the-hood
  then writes x_{<i} in the perplexity formula without introducing the notation. Minor.
- "n-gram" is used for both the model order and the string length (a "trigram model" conditions
  on two tokens, but a "trigram" is three tokens). This is the field's own ambiguity, but it is
  exactly what produces the V^n / V^(n−1) slip above.
