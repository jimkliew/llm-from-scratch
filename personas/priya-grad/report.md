# Priya — overall assessment

**Reviewer:** PhD candidate, computational neuroscience. Strong on analysis, probability and
linear algebra; no prior deep-learning-framework experience. Reading for correctness.

**Scope:** README plus chapters 01–10 as exported to `personas/_course/`. Every numeric claim
I could check, I ran. Where I checked against the site's source, I read
`src/viz/losslandscape.js`, `src/viz/network.js` and `src/viz/attention.js`.

---

## Verdict

This is a **good** course with a **specific, correctable defect**: the prose is written to a
higher standard of confidence than the demonstrations underneath it can support. Three times
the text tells the reader to run a cell and watch something happen, and the cell does not do it
(ch. 5 lr = 1.1; ch. 10 √d_k; ch. 7 the BPE morphology). Once the text describes its own
figure's code and describes it wrongly (ch. 4 He initialisation). This is the failure mode of a
course written by someone who knows the material well enough that they no longer read their own
output — which is exactly the failure mode a persona review should catch.

Against that: the "Under the hood" panels are, on the whole, **more rigorous than I expected**
and considerably more rigorous than the standard for this genre. The forward-vs-reverse-mode
section (ch. 6), the condition-number treatment (ch. 5), the analogy caveat (ch. 8), the
tokenizer-dependence of perplexity (ch. 9), and the "attention has no parameters" framing
(ch. 10) are all things I would defend in a seminar. The law-of-cosines derivation in chapter 2
is the model the rest should follow: *shown*, not asserted, by the shortest honest route.

**Counts.** 12 issues I would call **certain** (reproducible, or wrong on a matter of record);
roughly 30 further items of imprecision, missing hypotheses, or overclaiming; 8 citations whose
characterisation I would push back on, of which 2 are wrong and 1 is missing entirely.

### The three patterns worth fixing systematically

1. **Demonstrations that do not demonstrate.** Fix by running every cell and reading the output
   against the paragraph next to it. Four of the twelve certain errors are this.
2. **Missing hypotheses on probabilistic statements.** "Variance 1" without "mean zero"
   (ch. 2), "converges for η < 2/L" without "quadratic" (ch. 5), "unbiased minibatch" without
   "with replacement" (ch. 5), "maximum likelihood, with all the guarantees" without any of the
   regularity conditions (ch. 9). Each is one clause.
3. **Historical superlatives.** Three chapters give three different single-biggest reasons deep
   networks failed before 2011; the backprop history is wrong by twelve years; the Minsky &
   Papert story is the popular myth rather than the book. The mathematics is held to a much
   higher standard than the history, and the history is the part a reader cannot check.

### What I would keep exactly as it is

- Chapter 2's derivation standard.
- Chapter 6's engine — I ran it verbatim and it is correct, including the `L = e*e`
  aliasing case that its own `+=` paragraph is about. That example was chosen carefully.
- Chapter 8's "Honest caveat" on analogy arithmetic. It is the most intellectually honest
  paragraph in the course and it discloses a methodological thumb on the scale that most
  published treatments hide.
- Chapter 9's "Why cross-entropy and not accuracy", and the perplexity/tokenizer warning.
- Chapter 10's figure arithmetic. I reproduced 44.8% / 41.2% / 90.4% from the published
  vectors; every number in that paragraph is right.
- Chapter 5's Under-the-hood numbers, which match the actual surface in
  `src/viz/losslandscape.js` exactly (curvatures 0.12 and 4.4, ratio 37; stability threshold
  precisely 1). Somebody checked those, and it shows.

---

## Errors and corrections, worst first

Ordered by how much damage they do to a reader who trusts the text. **Confidence** is
*certain* (I reproduced it, or it is wrong on a matter of public record), *likely* (I am
confident but have not verified directly), or *needs checking* (I suspect it and could not
confirm without sources I do not have).

---

### 1. Ch 4 — He initialisation described with 3× the actual variance — **certain**

> "The randomise button uses He initialisation: weights drawn with variance 2/n_{\text{in}}."

**What's wrong.** The code (`src/viz/network.js:55–59`) is
`row.push((rnd() * 2 - 1) * Math.sqrt(2 / fanIn))`. `rnd()*2 − 1` is uniform on (−1,1), whose
variance is 1/3, so the actual weight variance is **2/(3·n_in)** — one third of the stated
value and one third of He's prescription. Verified: empirical variance 0.08335 against a
claimed 0.25 at n_in = 8; ratio 2.9993 over 2 × 10⁶ draws.

**Why it matters beyond the number.** The paragraph's argument is that without the correction
"activations shrink geometrically with depth". Being 3× low in variance *is* geometric
shrinkage — the figure is exhibiting the pathology the text says it has avoided.

**Correction.** Either change the prose to "uniform, variance 2/(3 n_in)", or — better —
change the code to `Math.sqrt(6 / fanIn)`, since U(−a,a) has variance a²/3 and a = √(6/n_in)
gives exactly 2/n_in. Then the sentence becomes true.

---

### 2. Ch 5 — "The loss goes to infinity in about twenty steps" — **certain**

> "Run it, then set lr = 1.1 and run it again. The loss goes to infinity in about twenty steps."

**What's wrong.** It does not. With L(w) = (w−1.5)² + 0.4, grad = 2(w−1.5), w₀ = −2.5 and 40
steps, the error grows by exactly 1.2× per step. Verified: loss at step 20 is **2.352 × 10⁴**,
at step 39 is **2.400 × 10⁷**, and `np.any(np.isinf(history))` is **False**. Float64 overflow
needs **1887 steps**; the loop runs 40.

**Why it matters.** The reader is explicitly instructed to run it and observe. They observe
something else. This is the single most damaging kind of error in an interactive course,
because it teaches the reader that the text is not describing the artefact.

**Correction.** "the loss grows by 44% every step — ten-thousandfold in twenty, and without
bound"; or raise the loop to ~2000 steps if `inf` is wanted on screen.

---

### 3. Ch 10 — "Attention is permutation-invariant" — **certain**

> "Attention is permutation-invariant. Shuffle the input tokens and the output rows shuffle
> identically"

**What's wrong.** The second sentence correctly describes permutation **equivariance**:
Attn(PX) = P·Attn(X). *Invariance* would mean Attn(PX) = Attn(X). Verified on the chapter's own
4-token matrix with P = [2,0,3,1]: `Attn(PX) == P·Attn(X)` → **True**;
`Attn(PX) == Attn(X)` → **False**.

**Why it matters.** Equivariance vs invariance is the organising vocabulary of an entire
literature, and every transformer paper discussing positional encoding says *equivariant*. A
reader taught the wrong word will misread the first paper they open. This is the most
consequential terminology error in the course.

**Correction.** One word: "permutation-equivariant".

---

### 4. Ch 10 — the √d_k demonstration prints numbers that contradict its own paragraph — **certain**

> "Watch what happens to the variance without it." … "Dividing by √d_k restores unit variance."

**What's wrong.** The cell uses one query and **six** keys. Verified output (seed 0, verbatim):

| d_k | printed raw spread | text's claim (√d_k) | printed scaled | text's claim |
|---|---|---|---|---|
| 4 | **0.64** | 2.00 | **0.32** | 1 |
| 64 | 7.30 | 8.00 | 0.91 | 1 |
| 1024 | 46.28 | 32.00 | 1.45 | 1 |

Two causes. (a) The sample standard deviation of six draws has ~32% relative standard error —
six samples cannot exhibit a variance law. (b) More interestingly: conditional on a *fixed* q,
scores are N(0, ‖q‖²), and ‖q‖²/d_k has standard deviation √(2/d_k) — 70% at d_k = 4. Unit
variance after scaling is a statement about the *marginal* over q and k; inside a real head the
query is fixed.

**Correction.** Use ~2000 keys, or average over many random q. And say the second thing — it is
a genuinely good caveat the chapter has stumbled onto without noticing.

---

### 5. Ch 9 — Shannon's letter-guessing experiment attributed to the 1948 paper — **certain**

> "In 1948 Claude Shannon estimated the entropy of written English at roughly 1 bit per
> character, by having people guess successive letters."

**What's wrong.** That is **Shannon (1951), *Prediction and Entropy of Printed English*, BSTJ
30(1):50–64**. The 1948 *A Mathematical Theory of Communication* — which is the paper the
chapter links — defines entropy and gives *n*-gram approximations to English, but contains no
human-prediction experiment and no 1-bit figure. Two secondary problems in the same sentence:
the 1951 result is a **range** (~0.6–1.3 bits/char), and it is an **estimate** derived from
human predictors, so it behaves as an upper bound on the entropy, not the proven floor the text
calls it. Cover & King (1978) revisited it and got 1.3.

**Why it matters.** The chapter says the number "is a floor on how well any model can do".
Character-level models have been reported below 1 bit/char, so as written the chapter tells the
reader something impossible has happened.

**Correction.** "In 1951"; link Shannon 1951; give the range; say "the entropy rate is a floor,
and this experiment is our best estimate of where it sits".

---

### 6. Ch 6 — "the gap … was sixteen years" — **certain**

> "Reverse-mode AD was published by Seppo Linnainmaa in 1970 … Rumelhart, Hinton and Williams
> popularised it for networks in 1986. The gap between 'the technique exists' and 'anyone
> realised what it was for' was sixteen years."

**What's wrong.** Paul Werbos's 1974 Harvard PhD thesis, *Beyond Regression*, explicitly applies
reverse-mode differentiation to multilayer networks; he restated it for the ML audience in 1982,
and Parker (1985) and LeCun (1985) rediscovered it independently before RHW. Somebody realised
what it was for in **1974** — four years, not sixteen.

**Why it matters.** The chapter's own verb ("popularised") shows the author knows RHW were not
first; the concluding sentence then contradicts it. And the corrected story is *better*: the
technique existed in 1970, was applied to networks in 1974, and was **ignored for twelve years**.

**Correction.** Add Werbos (1974) to the linked papers and rewrite the gap sentence.

---

### 7. Ch 6 — the motivating cost estimate uses the wrong scaling law — **certain**

> `print(f"a 1-billion-weight model would take {elapsed * 2_000_000 / 3600:.0f} hours")`

**What's wrong.** 2 × 10⁶ is the ratio of parameter counts, applied as though a forward pass
cost the same regardless of model size. Finite-difference gradients cost *n* forward passes each
of cost Θ(n) — the total is **Θ(n²)**. Measured here: 500 weights → 7.0 ms, so the cell prints
**"4 hours"**, whereas the honest figure is 7.0 ms × (2 × 10⁶)² ≈ **890 years per step**.

**Why it matters.** The very next line says "Not 'faster'. A different complexity class." The
number printed above it was computed assuming the wrong complexity class, and it understates the
argument by six orders of magnitude.

**Correction.** Square the ratio, and say why: "one forward pass per weight, and each forward
pass is itself proportional to the number of weights".

---

### 8. Ch 5 — the XOR backward pass is half the gradient of the stated loss — **certain**

> `losses.append(float(np.mean((pred - Y) ** 2)))`
> `d_pred = (pred - Y) * pred * (1 - pred) / len(X)   # backward (chapter 6 derives every one of these lines)`

**What's wrong.** For L = (1/n)Σ(p−y)², ∂L/∂p = **2**(p−y)/n. The 2 is missing. Verified against
central differences on the untrained network — the ratio is exactly 2.0000 for all four entries
of `d_W2`.

**Why it matters.** Behaviour is fine (the factor folds into η, halving the effective learning
rate to 0.25; the cell converges to loss 8.1 × 10⁻⁴). The *claim* is not: the comment promises
that chapter 6 derives every line, and chapter 6 derives `de = dL * (2 * e)` — with the 2. A
reader who does the derivation and compares cannot tell whether they are wrong or the course is.

**Correction.** Insert the 2, or state "the factor of 2 is folded into the learning rate" — which
is worth knowing and would be an honest use of the moment.

---

### 9. Ch 8 — the analogy comment is stated backwards — **certain**

> ```python
> # "king is to man as queen is to ___"
> target = vecs["king"] - vecs["man"] + vecs["woman"]
> ```

**What's wrong.** `a : b :: c : ?` is solved by `b − a + c`. The code is
`king − man + woman`, i.e. a = man, b = king, c = woman — "**man is to king as woman is to
___**", answer *queen*, which is what it prints (verified: queen 1.000, princess 0.816,
prince 0.500). The comment's phrasing has answer *woman* and corresponds to a different vector.
The figure caption elsewhere gets it right ("Computes b − a + c").

**Correction.** "man is to king as woman is to ___".

---

### 10. Ch 8 — the analogy demo cannot demonstrate what the prose claims — **certain (about the arithmetic)**

> `"man": np.array([0.0, 0.0, 0.0])` … `# The subtraction isolates "royalty" as a DIRECTION.`

**What's wrong.** `man` is the **zero vector**, so `king − man + woman` is identically
`king + woman`. Nothing is subtracted. The parallelogram property — the entire subject of the
section — is not exercised by a single operation in the cell. Two knock-ons: `cos(target, man)`
is 0/0, silently returned as 0.0 by the `+ 1e-9` guard (cosine is undefined against the zero
vector); and the six vectors are placed on cube vertices by hand, so the property holds *by
construction* and nothing is discovered.

**Why it matters.** Forty lines below sits the chapter's excellent "Honest caveat" about analogy
arithmetic being oversold — a paragraph whose credibility this cell undercuts.

**Correction.** Give `man` a non-zero vector, and state plainly that these vectors are
constructed to exhibit the property being illustrated.

---

### 11. Ch 7 — "the tokenization of a string depends on its full context" — **likely wrong**

> "Because merges are applied greedily in training order, the tokenization of a string depends
> on its full context."

**What's wrong.** Production BPE **pre-tokenizes** first (GPT-2's regex; SentencePiece's
whitespace rules) and merges never cross pre-token boundaries. A word's tokenization therefore
does *not* depend on the rest of the sentence. What is true — and is exactly what the chapter's
own excellent leading-space example shows — is that it depends on the whole **pre-token**,
including its leading space.

**Correction.** "the tokenization of a word depends on the whole pre-token it sits in —
including its leading space".

---

### 12. Ch 9 — "maximum likelihood estimation, with all the statistical guarantees that brings" — **certain (as an overclaim)**

> "It also happens to be exactly the negative log-likelihood, so minimising it is maximum
> likelihood estimation, with all the statistical guarantees that brings."

**What's wrong.** The first two clauses are right. MLE's guarantees — consistency, asymptotic
normality, efficiency — require correct specification, identifiability, i.i.d. sampling,
regularity of the parameter space, and attainment of the global optimum. A neural LM on natural
text satisfies **none** of them. What survives misspecification is convergence to the
KL-projection of the truth onto the model class (White, 1982, quasi-MLE), which is a real and
teachable statement.

**Correction.** Replace "all the statistical guarantees that brings" with the quasi-MLE
statement, or simply drop the clause. This appears in an Under-the-hood panel written for
readers who will notice.

---

## Secondary corrections (imprecision and overclaiming, by chapter)

Full detail in the per-chapter notes; the shortlist:

| Ch | Issue | Confidence |
|---|---|---|
| 2 | "components drawn independently with variance 1" — needs **mean zero**, else E[q·k] grows like d, not √d | certain |
| 2 | "cosine is pinned between −1 and +1" — undefined for the zero vector, which the chapter's own exercise admits | certain |
| 3 | "Cybenko, 1989 … any continuous function on a **bounded** domain" — should be **compact**; and Cybenko covers **sigmoidal**, not ReLU (that is Leshno et al. 1993 / Hornik 1991) | certain |
| 3 | "GELU … exists to keep a trickle of gradient flowing through the negative half" — GELU's derivative also → 0 as z → −∞; and most current models use SwiGLU, not GELU | likely |
| 3 | "published in 1969, largely stalled the field for a decade" — the XOR limitation was not Minsky & Papert's contribution, they discuss multilayer machines, and the causal claim is contested historiography | likely |
| 3 | "the single biggest reason deep networks didn't work before roughly 2011" — contradicted by chapters 4 and 6, which each name a different single biggest reason | certain (as an internal inconsistency) |
| 4 | "this exact operation — multiply a big matrix by a **vector** — is what graphics hardware was built to do" — matrix–vector is bandwidth-bound and is the *bad* case; GPU throughput comes from batched matrix–matrix | certain |
| 4 | "The boundary gains corners — one per hidden ReLU unit" — contradicted by the chapter's own (correct) quadratic region bound | certain |
| 4 | Exercise 1's answer says the 0-hidden-unit network "squashes" its output; the chapter's `forward` has no output activation and the panel explains why not | certain |
| 4 | Montúfar bound presented without noting it is a **lower bound on the maximum**, not a property of trained networks | likely |
| 5 | "fastest near η = 1/L" — true for isotropic quadratics; for L-smooth μ-strongly-convex the optimum is 2/(L+μ), which on the chapter's own valley is 0.442 vs 0.227 | certain |
| 5 | "diverge geometrically" beyond 2/L — guaranteed for quadratics, not general convex | likely |
| 5 | "unbiased estimate of the true gradient" — requires sampling with replacement; shuffle-and-partition is not | certain |
| 5 | "shakes the optimiser out of the sharp, narrow minima that generalise badly" — a contested hypothesis (Dinh et al. 2017), stated as settled | likely |
| 5 | "In high dimensions these vastly outnumber genuine local minima" — Dauphin et al. 2014, uncited, stated as fact | likely |
| 5 | Adam "divides by a running estimate of gradient **magnitude**" — it is the RMS of the squared gradient, and bias correction is omitted | certain |
| 6 | "roughly the same cost as one forward pass" — the cheap-gradient bound is a small constant (~2–4×), and the *independence from parameter count* is the actual point | certain |
| 6 | "multiply a hundred slightly above 1 and you get an **overflow**" — 1.1¹⁰⁰ = 1.38 × 10⁴; 0.9¹⁰⁰ = 2.66 × 10⁻⁵. Neither over- nor underflows | certain |
| 6 | "PyTorch is this idea with fast kernels bolted on" — omits tensor vjps, broadcasting, higher-order derivatives; none are performance issues | certain |
| 6 | "why neural networks did not work for thirty years" — nobody was training nets by finite differences; backprop was available from 1974 | certain |
| 7 | "Nothing is ever unrepresentable" — true only with the byte-level fallback introduced two sections later | certain |
| 7 | "the counting found [low and the -est ending]" — the run actually segments *lowest* as `lowe` + `st</w>`, printed two lines below | certain |
| 7 | "the output softmax is often the single most expensive layer" — true circa 2016; a 7B model's output projection is ~2% of parameters | likely |
| 7 | Exercise 3 (4 chars/token → 3000) contradicts the chapter's own 0.75 words/token → 2667 | certain |
| 7 | "the single most famous LLM failure … That's the whole phenomenon" — models can spell a word and still miscount it, which is evidence against the pure-tokenization account | needs checking |
| 8 | "Rare words end up with **larger**-norm vectors" — I believe this is reversed (Schakel & Wilson 2015 find norm increasing with frequency) | needs checking |
| 8 | "the Johnson–Lindenstrauss lemma says you can pack exponentially many near-orthogonal directions" — JL is a distance-preserving projection result; the packing bound is a related concentration argument | certain |
| 8 | "GloVe made the connection explicit" — GloVe and Levy & Goldberg are contemporaneous and independent | likely |
| 8 | "by the upper layers 'bank' … have moved far apart" — upper layers are strongly anisotropic, so raw cosine there is compressed (Ethayarajh 2019) | needs checking |
| 9 | "the number of possible **contexts** grows as V^n … 1.25 × 10¹⁴ possible **trigrams**" — contexts are V^(n−1) = 2.5 × 10⁹; the arithmetic given is for trigrams | certain |
| 9 | "perplexity equal to the vocabulary size means the model learned nothing" — means *uniform*; a model can also be worse than uniform | certain |
| 9 | "That asymmetry is what teaches calibration" — the precise claim is that log loss is a **strictly proper scoring rule**; and RLHF'd models are empirically less calibrated | certain |
| 10 | "a weight of zero means a gradient of zero — those connections stop learning **entirely**" — softmax weights are exponentially small, never zero; conflates this with dead ReLU | certain |
| 10 | FlashAttention grouped with sliding-window and linear attention as "attacks on this term" — FlashAttention is **exact** and leaves compute at O(n²); the paper's title says so | certain |
| 10 | "Doubling the context quadruples the work" — quadruples the *attention* term; the linear term still dominates at moderate n | certain |
| 10 | "the interpretable heads … emerge from next-token prediction alone" — uncited and unhedged, in a course that cites carefully | likely |

---

## Citation audit summary

**Wrong:**
- Ch 9 — the letter-guessing entropy estimate attributed to Shannon **1948**; it is Shannon **1951**.
- Ch 3 — Cybenko (1989) cited for universal approximation with **ReLU** and on a **bounded**
  domain; the theorem is for sigmoidal activations on a **compact** set.

**Missing, and the omission causes an error:**
- Ch 6 — **Werbos (1974)**. Its absence produces the "sixteen years" claim.

**Characterisation I would push back on:**
- Ch 5 — Robbins & Monro (1951) glossed as "why a noisy gradient still converges". It is a
  root-finding procedure; it gives the step-size conditions, not SGD convergence.
- Ch 8 — GloVe glossed as making Levy & Goldberg's connection explicit. Contemporaneous and
  independent.
- Ch 8 — the analogy result attributed to *Efficient Estimation*; the regularity result is
  Mikolov, Yih & Zweig (NAACL 2013).
- Ch 10 — Bahdanau et al. glossed as "attention, invented" beneath a chapter teaching **scaled
  dot-product** attention. Bahdanau's is additive; multiplicative is Luong et al. (2015); the
  scaling is Vaswani et al. (2017).
- Ch 8 — Bolukbasi et al. cited without the exclusion-of-inputs objection that the chapter
  itself raises two paragraphs earlier, and which Nissim et al. (2020) applied to that paper.
- Ch 7 — SolidGoldMagikarp mechanism ("filtered out of the training data") stated as fact; as
  far as I know it was inferred from a blog investigation, not confirmed. **Needs checking.**

**Correctly cited and correctly characterised** (worth recording, because it is most of them):
Sennrich et al. 2016; Radford et al. 2019 (byte-level BPE — an attribution often got wrong);
Levy & Goldberg 2014 (shifted PMI — the best gloss in the course); Bengio et al. 2003;
Chen & Goodman 1999; Montúfar et al. 2014; Linnainmaa 1970; Baydin et al. 2015;
Kingma & Ba 2014; Vaswani et al. 2017; Dao et al. 2022; Firth (correctly hedged as "usually
quoted in his phrasing"); Cauchy 1847.

---

## Derivation gaps worth closing (all cheap)

1. **Ch 6 — ∂L/∂z_i = p_i − y_i.** Asserted with "almost everything cancels". Four lines, and
   it is the most-used identity in the course. Also state that y is a probability vector.
2. **Ch 5 — the η < 2/L threshold.** For L(w) = a(w−c)², the update gives
   (w−c) ← (1 − 2ηa)(w−c), so convergence iff |1 − 2ηa| < 1 iff η < 1/a = 2/L. Both halves are
   already on the page; they are never multiplied together.
3. **Ch 10 — why W_Q ≠ W_K.** If they were tied, the score matrix XWWᵀXᵀ is **symmetric**, so
   i attends to j exactly as much as j attends to i. Three lines of the chapter's own code, and
   it turns an assertion into a demonstration. The cheapest high-value addition I can suggest.
4. **Ch 10 — softmax saturation.** ∂p_i/∂z_j = p_i(δ_ij − p_j), so as one p → 1 the whole
   Jacobian → 0. Asserted twice, shown never, in the chapter about softmax.
5. **Ch 2 — Var(q·k) = d.** Var(q_i k_i) = E[q_i²]E[k_i²] − 0 = 1 under independence and mean
   zero; sum d independent terms. Two lines, and it is where the missing hypothesis lives.
6. **Ch 9 — H(p,q) = H(p) + D_KL(p‖q) ≥ H(p).** One identity closes three gaps in that chapter:
   why 1 bit/char is a floor, why log loss is proper, and why minimising cross-entropy is MLE.
7. **Ch 3 — XOR non-separability.** Four inequalities and a contradiction. Currently asserted.
8. **Ch 9 — why perplexity is an exponential.** If the model puts 1/k on the realised token at
   every step, PPL = k exactly. Without it the exponential looks arbitrary.

---

## Terminology (would confuse a reader moving to papers)

1. **"permutation-invariant" for equivariance** (ch. 10). Most consequential. See error 3.
2. **Silent convention change.** Ch. 4 uses `W @ x` with W of shape (out, in); ch. 5's training
   cell and ch. 10 use `X @ W` with W of shape (in, out). Never mentioned. This is the single
   most common source of shape bugs for anyone writing their own implementation, and the course
   switches between consecutive chapters.
3. **`L` means three things**: the loss (ch. 6), the Lipschitz/smoothness constant (ch. 5), and
   network depth (ch. 3, and again in ch. 6's "√L memory").
4. **"Squash"** for ReLU (ch. 1, 3). The chapter's own text says ReLU "isn't bounded". The
   standard words are *activation function* and *non-linearity*.
5. **"Fire"** for a ReLU/sigmoid unit (ch. 3). Borrowed from spiking neurons, where it means
   something specific. As a computational neuroscientist I would like this retired; it is a
   large source of confusion in my field's reading of this literature.
6. **`d` vs `d_k`** used for the same quantity in a single paragraph (ch. 2 panel).
7. **Three word-boundary conventions in one chapter** (ch. 7): `</w>` (end marker), ▁ (start
   marker), ␣ (figure). Opposite conventions, no note that they are alternatives.
8. **"logit"** (ch. 9) is the raw score, which is a different object from the logit *function*
   log(p/(1−p)). Worth one parenthetical for a statistics-literate reader.
9. **"harness"** (ch. 1) is the course's own coinage; papers say scaffold / framework /
   orchestration layer.
10. **"embedding"** (ch. 8) does three jobs: count-based static vectors, the learned table E,
    and contextual vectors. The chapter shows awareness of this and could name it once.

---

## What I would tell the author in one paragraph

Run every cell and read its output against the sentence beside it — that alone fixes a third of
what I found, including the three worst. Then take one pass adding hypotheses to the
probabilistic statements ("mean zero", "for a quadratic", "with replacement", "up to
misspecification"); each is a clause and the panels are written for people who notice their
absence. Then hold the history to the same standard as the mathematics: right now the
mathematics is checkable and mostly checks out, while the history is unverifiable by the reader
and is wrong in three places. Do not soften the Under-the-hood panels — they are the reason I
would recommend this course to a colleague. Chapter 8's "Honest caveat" and chapter 9's
perplexity warning are better than what is in most textbooks, and the course should be measured
against them, not against the genre.
