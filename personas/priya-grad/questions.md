# Open technical questions

Things the course left me genuinely unsure about, by chapter. These are not complaints about
the errors (those are in `report.md`); they are places where I could not tell what the right
answer is from what is written, and where I would ask a supervisor.

---

## Ch 1 — Orientation

1. The inner loop is described as having "no memory, no state". Where does the **KV cache** sit
   in the two-loop picture? It is state, it lives inside the model boundary, and it is
   semantically redundant (a pure function of the prefix) but operationally load-bearing.
   Is it inner loop, outer loop, or a third thing?
2. The promise is "given some text, guess what comes next". After instruction tuning, is the
   model still a conditional density estimator over token sequences in any useful sense, or has
   the objective moved far enough that "guess what comes next" is only a description of
   pretraining? I want to know whether the course will retract this claim later or defend it.

## Ch 2 — Vectors

3. The √d_k justification requires q and k to be **independent, mean-zero, unit-variance**.
   None of those are true of learned queries and keys after training — they are correlated by
   construction (that is the point) and neither is centred. Does the scaling still do the right
   thing empirically, and if so why? Is there any measurement of post-training score variance
   against d_k?
4. If magnitude "carries useful signal about how strongly a token wants to be attended to",
   what stops the model from driving ‖q‖ up without bound to sharpen a head? Is that what QK
   layer-norm (used in several recent models) is preventing, and if so, does that undercut the
   claim that magnitude is useful signal?

## Ch 3 — The neuron

5. The chapter's expressivity requirement is "it needs to not be straight". A quadratic
   activation is not straight, yet a network of them computes only polynomials of degree 2^L —
   a strict subset of continuous functions. What is the actual necessary and sufficient
   condition, and is Leshno et al. (1993)'s "non-polynomial" the whole story for the ReLU case?
6. If ReLU's advantage is a local slope of exactly 1, why do GELU and SwiGLU — whose slopes are
   not 1 and which reintroduce a decaying negative half — beat it consistently in transformers?
   The chapter's stated mechanism predicts the opposite result.
7. Is there any real measurement of how many units in a trained network are *actually* dead
   (negative on the entire training set), as opposed to merely inactive on most inputs? The
   chapter treats it as an important failure mode without quantifying it.

## Ch 4 — Networks

8. The region-counting bound is a bound on the **maximum**. Do trained networks come anywhere
   near it? My recollection is that they do not (Hanin & Rolnick found region counts growing
   roughly linearly in depth in practice). If so, is "depth beats width" actually explained by
   region counting at all, or is that argument a just-so story?
9. Given the initialisation code draws uniform rather than normal weights (see report E2),
   does the *shape* of the initialisation distribution matter, or only its variance? For the
   forward-variance argument only the variance enters — is that the whole story at
   initialisation, and does it stop being the whole story after a few steps?
10. The chapter says the final non-linearity "belongs to the loss function instead". Is that
    purely a numerical-stability and gradient-simplicity argument, or is there a modelling
    reason too?

## Ch 5 — Gradient descent

11. Every convergence statement in the panel assumes convexity. Deep networks are not convex.
    What, precisely, is guaranteed in the non-convex smooth case — convergence of the gradient
    norm to zero at O(1/√k), and nothing about the quality of the point reached? The chapter
    quotes convex theory and then applies the intuition to a non-convex problem without saying
    that is what it is doing.
12. If minibatch noise helps by escaping sharp minima, and sharpness is not
    reparameterisation-invariant (Dinh et al.), what *is* the invariant quantity that
    correlates with generalisation? Is there one?
13. Adam is presented as coping with "wildly different gradient scales in a transformer".
    Is that the actual reason it beats SGD there, or is the real reason something else
    (e.g. the heavy-tailed noise found in language modelling gradients)? The chapter states a
    mechanism; I would like to know if it is the established one.
14. The 2/L threshold assumes a fixed L. Transformers are trained with warmup and cosine decay,
    at learning rates that are demonstrably above the stability threshold early on
    ("edge of stability"). How does the picture in this chapter survive that?

## Ch 6 — Backprop

15. The chapter says the backward pass costs "roughly the same as one forward pass". What is the
    right constant for a transformer, and where does it come from — is the conventional 2×
    (one vjp for the input, one for the weights) exact?
16. Gradient checkpointing is described as "roughly √L memory for 30% time". Is the √L optimal,
    and under what cost model? Chen et al. derive it for a chain; a transformer with residual
    connections is a chain of blocks, so does the result transfer exactly?
17. Reverse mode needs every intermediate activation. Which activations does a transformer
    *actually* have to keep, given that some ops (e.g. ReLU) can recompute their local slope
    from the output rather than the input? Is that where the memory savings in real
    implementations come from?

## Ch 7 — Tokenization

18. Is there measured evidence that the strawberry-class failures are **caused** by
    tokenization, rather than merely correlated with it? A model that can spell a word
    correctly and still miscount its letters seems like evidence against the pure-tokenization
    story. What is the actual experiment?
19. The chapter says vocabulary size is "a direct trade". What is the empirical shape of the
    curve — tokens-per-document against vocabulary size? I would expect roughly logarithmic
    from Zipf, which would mean the returns to a bigger vocabulary are much worse than "direct
    trade" implies.
20. BPE's greedy merge order produced `lowe` + `st</w>` for *lowest* rather than `low` + `est`.
    How much does the greedy order actually cost, measured? Is that what the unigram-LM
    tokenizer (Kudo 2018) fixes, and does it measurably help downstream?
21. If the tokenizer is frozen before training and its quirks are permanent, why has nobody
    trained the tokenizer jointly? Is it purely that the objective is non-differentiable, or is
    there a deeper obstruction?

## Ch 8 — Embeddings

22. Is the norm/frequency relationship in word2vec-style embeddings the one the chapter states
    (rare → large norm) or the reverse? I could not settle this from memory and I think the
    chapter has it backwards. What does the measurement actually show?
23. The chapter says contextual vectors for the two senses of "bank" "move far apart". Given
    that upper-layer representations are strongly anisotropic, is cosine distance in that space
    measuring what we think it is? What is the right way to compare contextual vectors?
24. Levy & Goldberg show SGNS factorises shifted PMI. Does an analogous statement exist for the
    input embedding matrix of a *transformer*, or does the contextual objective break the
    correspondence entirely?
25. The analogy caveat says the exclusion of input words is "a thumb on the scale". If the
    exclusion is removed, what fraction of the standard analogy benchmark survives? I would
    like the number, because the chapter implies it is large.

## Ch 9 — Language model

26. Modern character-level models have been reported below 1 bit/character on some corpora,
    yet the chapter calls ~1 bit/char a floor. Is the resolution (a) Shannon's estimate is an
    upper bound on the true entropy rather than the entropy itself, (b) corpus differences, or
    (c) both? I think both, but I would like it stated.
27. If cross-entropy is a strictly proper scoring rule, why are RLHF'd models measurably less
    calibrated than their base models? Which part of the argument does RLHF break — the
    objective, or the fact that we only ever reach a local optimum of a misspecified model?
28. What actually happens to n-gram models as n grows *with* modern smoothing and modern data
    volumes? The chapter's "almost every context has been seen zero times" argument is a
    counting argument; Kneser–Ney is a principled answer to it. Is the neural advantage
    generalisation, or is it just capacity?
29. Perplexity is tokenizer-dependent. Is there a tokenizer-independent alternative in use
    (bits per byte / bits per character), and is it what the scaling-law literature actually
    reports?

## Ch 10 — Attention

30. The √d_k argument is about the *marginal* variance over random q and k. Inside a trained
    head the query is fixed and keys are learned. Has anyone measured the actual score
    distribution in a trained model, and is it near unit variance? If not, what is the scaling
    factor really doing?
31. If Q and K were tied (W_Q = W_K), the score matrix would be symmetric. How much does that
    cost in practice? It seems like a cheap ablation and I would like to know the answer — it
    would turn the chapter's asserted justification into a measured one.
32. Attention is O(n²). Given that FlashAttention is exact and only changes constants, and that
    approximate methods have repeatedly failed to displace exact attention at scale, is the
    quadratic cost actually the binding constraint, or is it memory bandwidth on the KV cache?
    The chapter says the former; my impression from the systems literature is the latter.
33. Attention sinks: is the "excess weight has to go somewhere" explanation established, or is
    it a plausible story? If it is right, does the off-by-one softmax fix measurably improve
    anything, or only make the attention maps prettier?
34. Interpretable heads "emerge from next-token prediction alone" — how stable are these across
    random seeds and across scale? A head that appears in one training run and not another is a
    different kind of object from a mechanism.

---

## Cross-cutting

35. **The course changes matrix convention between chapters 4 and 5** (`W @ x` with W of shape
    (out, in), then `X @ W` with W of shape (in, out)) and never says so. Which is the course's
    convention? I would like the answer before chapter 14 asks me to write a transformer.
36. Three different chapters give three different answers to "why didn't deep networks work
    before ~2011": numerical differentiation (ch. 6), vanishing gradients (ch. 3), and
    initialisation (ch. 4), each with a superlative attached. What is the course's actual
    position?
