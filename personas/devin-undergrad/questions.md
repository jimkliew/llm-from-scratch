# Open questions — Devin

Things I still can't answer after reading chapters 1–10 and running all the
code. Roughly ordered within each chapter by how much they block me.

---

## Ch 1 — Orientation

1. The course promises the harness half is "the part almost nothing else on the
   internet teaches properly." Eleven of twenty-one chapters are `NOT YET
   WRITTEN`, including all of it. **Is the second half coming, and should the
   orientation say what currently exists?**
2. Everything runs in Pyodide in a browser tab. **How do I run any of this on my
   own machine?** No environment, no dependencies, no `requirements.txt`
   anywhere. "Build one" implies a repo, not a tab.
3. The teaser writes `scores = scores + causal_mask`; chapter 10 writes
   `np.where(mask, -np.inf, scores)`. **Which is the real one, and where does an
   additive mask come from?**

## Ch 2 — Vectors

4. `sim = np.array([[cosine(a,b) for b in vecs] for a in vecs])` is O(n²) Python
   loops. **What is the vectorised form, and why does the course show the slow
   one when its own punchline is that this grid is `Q @ K.T`?**
5. **What happens when you normalise a zero vector?** I hit `nan`. Chapter 8's
   `cos` has a `+ 1e-9` with no comment. Where should the epsilon live and what
   value is right?
6. Attention uses raw dot products, cosine similarity uses normalised ones. The
   panel says magnitude "carries useful signal about how strongly a token wants
   to be attended to." **Is that a real finding or a plausible story?**

## Ch 3 — The neuron

7. **How do I actually verify that one neuron can't do XOR?** The chapter
   asserts it. Is there a short constructive argument or a brute-force check I
   should be able to write?
8. **Where do initial weights come from?** By the end of chapter 3 I still
   thought they might start at zero. He init appears only in chapter 4's
   collapsed panel.
9. The body says an activation "needs to not be straight" and that's "the whole
   requirement", but the panel's ReLU-vs-sigmoid argument is about *derivatives*.
   **What actually is the requirement?** Why is `z²` a bad activation?
10. The plot is labelled "the three activations you will actually meet" but the
    panel says transformers use GELU. **Which do I actually need?**

## Ch 4 — Networks

11. **Batching.** Chapter 4 computes `W @ x` for a single vector; chapter 5
    computes `X @ W1` for a batch, transposed the other way, with no comment.
    Which convention should I use and why do they differ?
12. **How does the bias broadcast** when `x` becomes a batch `(N, d)`?
13. The chapter says GPUs matter because they do "multiply a big matrix by a
    vector". **Isn't matrix–matrix the operation GPUs are actually built for,
    and doesn't that come from batching?**
14. **How do I choose the number of layers and units?** Nothing, not even a
    heuristic or a "nobody really knows".

## Ch 5 — Gradient descent

15. **What does a diverging run actually look like?** The text says the loss
    "goes to infinity in about twenty steps"; I measured 2.35e4 at step 20 and
    finite (3.5e7) at step 40, with real overflow around step 1,900. So what
    symptom should I watch for?
16. **How often does training just fail?** The XOR cell hardcodes seed 0. Four
    of ten seeds don't learn. Is that normal, and what do practitioners do about
    it — restart, change init, change lr?
17. **Given `Z = X @ W + b`, what is `dW`?** The XOR cell uses
    `d_W2 = h.T @ d_pred` and `d_b = d_pred.sum(0)`, deferred to chapter 6,
    which never covers it. This is the single question most blocking me.
18. **Why does the XOR cell put a sigmoid on the output** when chapter 4 said no
    activation on the last layer, and use MSE when chapter 9 says cross-entropy?
19. **Minibatches, epochs, when to stop.** How is a real training loop
    structured?
20. **Learning-rate schedules and warmup** — mentioned nowhere; I'm told they're
    mandatory for transformers.

## Ch 6 — Backprop

21. **Where is `zero_grad`?** The engine accumulates with `+=` forever. Calling
    `backward()` twice doubles the gradients (verified). Chapter 5 ran 4,000
    steps. How do those two facts coexist?
22. **What are the backward rules for matrix ops?** `Value` is scalar-only. The
    chapter says "PyTorch is this idea with fast kernels bolted on", but the
    difference is shapes, not speed.
23. The engine has no `__sub__`, `__pow__`, `__truediv__`, `__radd__`,
    `__rmul__` (verified — all raise `TypeError`). **Is there a canonical
    minimal set I should implement?**
24. **Why is backward "roughly the same cost as one forward pass"?** Asserted
    twice, never argued.
25. **How do I gradient-check my own code in practice?** What tolerance, what
    scale of `h`, what do I do when it disagrees at the 4th decimal?
26. The panel says residual connections are chapter 13. **Chapter 13 doesn't
    exist — what is the third fix for vanishing gradients?**

## Ch 7 — Tokenization

27. **Where is `encode()`?** The chapter trains a merge list and never applies it
    to new text. The two headline claims (unseen words shatter; leading spaces
    change everything) are both about encoding and neither is runnable.
28. **Where is `decode()`**, and how is `</w>` handled on the way back?
29. The cell counts pairs unweighted; exercise 4 says unweighted counting is
    "the classic bug". **Which is the real algorithm, and why does the reference
    cell implement the one the exercise fails you for?**
30. The panel says real BPE is byte-level over 256 bytes, not characters. **How
    much of the chapter's algorithm survives that change?**
31. **Where do token *ids* come from?** No cell ever produces an integer, in the
    chapter whose thesis is "text becomes integers".
32. **Special tokens** — BOS/EOS/pad/chat templates. Not mentioned; can't build a
    pipeline without them.
33. "Modern tokenizers mostly fix [number splitting] by forcing digits into fixed
    groups." **Which tokenizers, which groups?**

## Ch 8 — Embeddings

34. **What is the gradient of an embedding lookup?** `E[token_t]` is indexing,
    not a matmul. This is the one derivation I need to implement an embedding
    layer and it isn't anywhere.
35. **Where is the PCA code?** "Reduce" is one third of the stated pipeline and
    exists only as a sentence. Centre or not? SVD or eigendecomposition? Scale by
    singular values?
36. Why is the PPMI cell run on a hand-written 3×3 instead of the co-occurrence
    matrix computed in the cell above it? **Does the pipeline actually chain?**
37. **Is `weight tying`** (sharing the embedding matrix with the output
    projection) standard? Never mentioned.
38. **How are embeddings evaluated**, given the chapter admits analogies are
    oversold?
39. The co-occurrence window crosses sentence boundaries (verified: `cat`
    co-occurs with `rugs`). **Should a real implementation window within
    sentences?**
40. **How many dimensions**, and how would I decide?

## Ch 9 — Language model

41. **How does a hidden state become `vocab_size` logits?** "Real models compute
    a raw score for every token" is asserted with no mechanism. This is the
    largest matrix in most models and it's never described.
42. **Where is the neural language model?** The subtitle says "From counting
    n-grams to a neural language model" and there isn't one. Every ingredient
    exists by chapter 9 — embedding table, forward pass, backprop, softmax,
    cross-entropy. What's missing?
43. **How is training data built** from a corpus? The input/target-shifted-by-one
    windowing is two lines and it's the thing that makes "self-supervised"
    concrete.
44. **What does temperature do?** Introduced as a parameter, deferred to chapter
    15, which doesn't exist. `temperature=0` returns `nan` (verified).
45. **Sampling strategies** — greedy, top-k, nucleus. Only `random.choices`
    appears.
46. Chapter 6's panel gives `∂L/∂zᵢ = pᵢ − yᵢ` and says "you'll meet this in
    chapter 14". **Where do I meet it?**
47. **How do I compute perplexity in code**, and what's a good value on a toy
    corpus?

## Ch 10 — Attention

48. **How do I write attention that batches?** `Q @ K.T` breaks on `(B, n, d)`
    (verified: `ValueError`). Is `K.swapaxes(-1,-2)` the right fix, and why isn't
    it written that way from the start?
49. **What is multi-head attention?** The word "head" appears once, undefined,
    in a panel. Single-head attention isn't a thing anyone builds.
50. **Where does `W_O` go?** The panel lists it as one of the four parameter
    matrices; it's in no formula, no diagram, and no code.
51. **How does position get in?** The panel correctly says attention is
    permutation-invariant and "dog bites man" == "man bites dog". It points at
    chapter 12. There is no chapter 12.
52. **How do gradients flow through `softmax(QKᵀ/√d)V`?** I have a scalar
    autodiff engine and a matrix operation.
53. **What happens if an entire row is masked?** I expect `nan`; padding masks
    make this real.
54. **KV caching** — needed to run a model at all, never mentioned.
55. Why does the `√d_k` cell use six key vectors, when six samples can't
    demonstrate a variance claim (verified: scaled stds are 0.32 / 0.91 / 1.45,
    not ~1)?

---

## The one that spans everything

56. **What is the actual sequence of steps from "I finished chapter 10" to "I
    have trained a small transformer"?** The course's stated promise is that I
    will have done this. Given that chapters 11–21 don't exist, I would like to
    know what the intended path is, even as a list of topics — because right now
    I understand attention and cannot build anything that uses it.
