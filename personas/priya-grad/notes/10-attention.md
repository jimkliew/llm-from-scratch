# 10 — Attention

The chapter's own worked numbers are exactly right — I reproduced all of them. The chapter's
*demonstration* of the √d_k scaling prints output that contradicts the paragraph it sits in,
and there is a terminology error that will actively mislead anyone reading transformer papers.

## Errors

### E1 — "Attention is permutation-invariant." **CERTAIN — the property described is equivariance.**

> "**Attention is permutation-invariant.** Shuffle the input tokens and the output rows shuffle
> identically — the computation contains no notion of order at all."

The sentence's second clause is a correct and precise statement of **permutation
equivariance**: for a permutation matrix P, Attn(PX) = P·Attn(X). *Invariance* means
Attn(PX) = Attn(X) — the output does **not** move. Attention is not permutation-invariant;
if it were, the model could not distinguish token positions even in principle, and the
"dog bites man" example in the next sentence would be describing invariance of the *set* of
output vectors, not of the function.

Verified on the chapter's own 4-token demo matrix with P = [2,0,3,1]:

    Attn(PX) == P·Attn(X)  ->  True     (equivariance)
    Attn(PX) == Attn(X)    ->  False    (invariance)

This is not pedantry. Equivariance vs invariance is the organising vocabulary of a whole
literature (group-equivariant networks, geometric deep learning), and every transformer paper
that discusses positional encoding says *equivariant*. A reader who learns the wrong word here
will misread the first paper they open. One-word fix.

### E2 — the √d_k demonstration cell contradicts the text it illustrates. **CERTAIN.**

> "Why divide by sqrt(d_k)? Watch what happens to the variance without it."
> …
> "The raw dot product of two random d-dimensional vectors has variance d, so its typical
> magnitude grows like √d. … Dividing by √d_k restores unit variance."

The cell draws **one** query and **six** keys per d_k and prints `raw.std()`. Verified output
(seed 0, as written):

| d_k | printed raw spread | claimed (√d_k) | printed scaled | claimed (1) |
|---|---|---|---|---|
| 4 | **0.64** | 2.00 | **0.32** | 1 |
| 64 | 7.30 | 8.00 | 0.91 | 1 |
| 1024 | 46.28 | 32.00 | 1.45 | 1 |

The d_k = 4 row shows the raw spread **three times smaller** than the text says it should be,
and the d_k = 1024 row shows it **45% larger**. The "scaled" column, which the text says
should be 1, prints 0.32 and 1.45 at the two ends. A reader who does what the chapter always
tells them to do — read the output — sees no √d growth and no restoration of unit variance.

Two independent causes, both worth fixing and one worth explaining:

1. **n = 6.** The sample standard deviation of 6 draws has a relative standard error of about
   1/√(2·5) ≈ 32%. Six samples cannot demonstrate a variance law. Raising it to 2000 keys (or
   averaging over many random q) fixes the display immediately.
2. **Conditioning on a single q.** Given a fixed q, the scores k_i·q are N(0, ‖q‖²), so the
   *conditional* score standard deviation is ‖q‖, and ‖q‖²/d_k has standard deviation √(2/d_k).
   At d_k = 4 that is 70% — so even with infinitely many keys, this cell's "scaled" column
   would not be near 1. The unit-variance claim is a statement about the *marginal* over q and
   k, and inside a real attention head the query is fixed. That is a genuinely interesting
   caveat and the chapter has stumbled onto it without noticing.

## Imprecision

- > "A weight of ~0 means a gradient of ~0, so the model stops learning."
  > "And a weight of zero means a gradient of zero — those connections stop learning entirely."

  Softmax weights are never exactly zero (except where masked to −∞). They are exponentially
  small, so the gradients are exponentially small — which is a vanishing-gradient problem, not
  a zero-gradient one, and it is recoverable if the logits move. "Stop learning entirely" is the
  dead-ReLU situation from chapter 3, which is genuinely permanent; conflating the two loses the
  distinction the course spent chapter 3 building. Also note the printed illustration —
  `softmax([12,8,6,4]) = [0.9793, 0.0179, 0.0024, 0.0003]` — is 98%/1.8%, which the text calls
  "essentially everything" and "~0". 1.8% is not ~0, and the gradient through it is not ~0.

- > "Dividing by √d_k restores unit variance."

  See E2(2): in expectation over q and k, yes; conditional on a query, only asymptotically.

- > "FlashAttention (never storing the full matrix, recomputing tiles in fast memory),
  > sliding-window attention, and various linear-attention approximations all exist to attack
  > this term."

  Three different things lumped together. FlashAttention is **exact** and reduces memory from
  O(n²) to O(n) while leaving compute at O(n²) (it makes it faster by a constant factor via
  IO-awareness, which is the paper's whole point). Sliding-window and linear attention change
  the **asymptotics of compute** at the cost of exactness. Presenting them as three attacks on
  the same term erases the exact/approximate distinction, which is the thing a practitioner
  most needs. The linked paper's own title — "**Exact** Attention with IO-Awareness" — says so.

- > "Doubling the context quadruples the work."

  Quadruples the *attention* work. Total forward FLOPs for a transformer are
  ~O(n·d² + n²·d), and for most deployed configurations the linear term still dominates at
  moderate n (the crossover for d = 4096 is around n ≈ 4096). So doubling from 1k to 2k tokens
  does not come close to quadrupling total compute. The quadratic term dominates *eventually*,
  which is the correct and still-alarming statement.

- > "the path from token 1 to token 500 passes through 499 multiplications, so gradients vanish"

  True of a vanilla RNN. LSTMs and GRUs exist precisely to give a near-multiplication-free path
  (the constant error carousel), and they were the actual state of the art in 2017, not vanilla
  RNNs. The paragraph's *second* argument — no parallelism across time — is the one that is
  unambiguously true of LSTMs too, and the chapter correctly says it is the one that mattered.
  So the first argument is both weaker and unnecessary.

- > "one pass yields hundreds of training signals rather than one"

  Correct, and the best under-appreciated point in the chapter. "Hundreds" should be "one per
  position", i.e. thousands at modern context lengths.

- > "Every position is forced to −∞ before the softmax, which makes its weight exactly zero."

  In IEEE arithmetic `exp(-inf) = 0.0` exactly, so this is true — but it is true *because* the
  code subtracts the row max first, and if an entire row were masked the result would be
  0/0 = NaN. Real implementations use a large negative finite value for exactly this reason.
  The chapter's code is safe (row 0 always has one unmasked entry); a reader copying the pattern
  into a setting with fully-masked rows will get NaNs and no warning.

## Overclaiming

- > "the interpretable heads people find in trained models — one tracking syntax, another
  > matching quotation marks — emerge from next-token prediction alone."

  I believe this, and there is real work behind it (Clark et al. 2019 on BERT's syntactic heads;
  Olsson et al. 2022 on induction heads; Wang et al. 2022 on the IOI circuit). But it is stated
  with no citation, in a course that cites carefully elsewhere, and the interpretability
  literature's own position is considerably more hedged about how much of a head's behaviour a
  single label captures. Flag: **needs a citation and a hedge.**

- > "Trained models exploit this with 'attention sinks' … Some architectures now add an explicit
  > off-switch column so a head can abstain honestly."

  Correct and current (Xiao et al. 2023 for sinks; "softmax off-by-one" / register tokens for
  the off-switch), but again uncited, and "exploit" attributes intent to an optimisation process.

- > "That is chapter 1's preview, complete and running. Six lines."

  The `attention` function is six lines; it also depends on a `softmax` the reader has met.
  Fine.

- > "Attention solves the second [problem]."

  Attention gives *constant path length* and content-based selection. Whether it "solves" long
  selective context is exactly what the long-context literature is still arguing about
  (needle-in-a-haystack failures, the lost-in-the-middle effect). "Attacks" would be honest.

## Derivation gaps

- **The softmax saturation argument is asserted twice and never shown**, in the chapter whose
  whole point is the softmax. ∂p_i/∂z_j = p_i(δ_ij − p_j), so when one p → 1 and the rest → 0
  the entire Jacobian → 0. That is one line, the reader met the same object in chapter 6's
  Under-the-hood, and it converts "gradients vanish" from an assertion into a fact.
- **Why Q and K must be separate matrices is asserted, not argued.** The sharp version: if
  W_Q = W_K then the score matrix XW W^T X^T is **symmetric**, so token i attends to j exactly
  as much as j attends to i. Asymmetry of relevance is the reason for two matrices, and it is
  demonstrable in three lines of the chapter's own code. This is the single cheapest addition I
  can suggest to the chapter.
- The identity-projection demo says "attention can only find similar tokens", which is right —
  but the reason (Q = K = X makes the score matrix XX^T, which is symmetric positive
  semi-definite, so it is a Gram matrix and can only express similarity) is one clause away and
  connects straight back to chapter 2.
- The output dimension of `weights @ V` — that it is d_v, not d_k, and that d_v need not equal
  d_k — is never mentioned, and exercise 3 gives d_model = 768 and d_k = 64 without ever saying
  what happens to the difference (it is multi-head, chapter 11's material, but the reader is
  handed the numbers now and given no way to reconcile them).

## Citation check

| Citation | Verdict |
|---|---|
| Bahdanau, Cho & Bengio 2014, *Neural Machine Translation by Jointly Learning to Align and Translate* — "attention, invented" | Correct paper for the invention of attention. But the chapter teaches **scaled dot-product** attention throughout, and Bahdanau's is **additive** attention (a small feedforward net scoring encoder/decoder state pairs). The multiplicative form is Luong, Pham & Manning (2015); the √d_k scaling is Vaswani et al. (2017). Presenting the chapter's formula under Bahdanau's name elides two steps. Flag: **imprecise attribution.** |
| Vaswani et al. 2017, *Attention Is All You Need* — "the transformer" | Correct. Worth noting the chapter states the √d_k justification more confidently than the paper does — Vaswani et al. put it in a footnote beginning "We suspect that…". |
| Dao et al. 2022, *FlashAttention: Fast and Memory-Efficient **Exact** Attention with IO-Awareness* — "how the quadratic memory cost was tamed" | **Correct paper, correct gloss** (it is the *memory* cost). The Under-the-hood text then groups it with approximations — see Imprecision. |
| Montúfar / Zaslavsky / Werbos / Shannon-1951 style omissions | n/a here; this chapter's citation set is otherwise well chosen. |

## What was genuinely well done

- **The figure's stated numbers are exactly right.** I reconstructed the 8-dimensional hand-made
  vectors from the figure text and ran attention on "the cat chased the mouse" with ÷√8:

  | claim in text | computed |
  |---|---|
  | cat ~45% on itself | **44.8%** |
  | cat 41% on mouse | **41.2%** |
  | chased keeps 90% on itself | **90.4%** |
  | "the two thes find each other" | each *the* gives 39.3% to each *the*, 7.1% elsewhere |

  Every number in the paragraph is reproducible from the published vectors. That is a standard
  of care I did not expect and it should be said.

- **"Attention itself has none [no parameters] … Attention is a mechanism for routing
  information; the model learns what to route, not how to route."** This is correct, is the
  right mental model, and is almost always got wrong by people who describe attention as
  "learning what to attend to".

- **The Q/K vs V separation**, explained as "a token can be easy to find for one reason and
  contribute something else entirely", with the verb/tense example. Correct, and it is the part
  everyone skims.

- **The causal mask justified twice, on two independent grounds** — correctness (no copying the
  answer) *and* efficiency (n training signals per forward pass). The second reason is the one
  that explains why decoder-only models won, and it is rarely stated in an introduction.

- **The permutation observation itself** (wrong word aside) is the correct motivation for
  positional encoding, placed exactly where the reader would otherwise never wonder about it.

- The RNN comparison correctly identifies **parallelism, not accuracy**, as the property that
  mattered commercially, and says so plainly: "The architecture didn't just work better; it
  could consume hardware that already existed." That is the right history.

## Terminology

- **"permutation-invariant" for equivariance** — see E1. The most consequential terminology
  error in the course.
- `d_k` is used for the key/query dimension (correct), but the code's `attention` computes
  `d_k = K.shape[-1]` and then uses V of the same width without comment; papers distinguish
  d_k and d_v. The exercise's d_model = 768 / d_k = 64 makes the gap visible without resolving it.
- "scores", "weights", "attention pattern" and "attention matrix" all appear for the same or
  adjacent objects. The field is guilty of this too, but the chapter could pin *scores* =
  pre-softmax and *weights* = post-softmax once, which it nearly does.
- "soft dictionary lookup" is a good metaphor and is standard-adjacent; note that the actual
  dictionary/database framing in papers is usually "content-based addressing" (Graves et al.,
  Neural Turing Machines), which is worth a pointer.
- `Q = XW_Q` (row convention) — consistent with chapter 5's training cell, inconsistent with
  chapter 4's `W @ x`. Still unflagged. See the chapter 4 note.
