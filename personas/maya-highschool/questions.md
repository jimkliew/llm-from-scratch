# Every question I still have

Maya, 16. Algebra II, a few weeks of Python. Grouped by the chapter that raised
them. Ones marked **★** are the ones that blocked me rather than just made me
curious.

---

## Chapter 1 — Orientation

1. ★ What is a matrix? Is it just a grid of numbers? Is a "matrix multiply"
   different from normal multiplying?
2. What's a token? Is it a word, a letter, or something in between?
3. If the model "has no memory, no state", how does ChatGPT remember what I said
   three messages ago? Does the harness re-send the whole conversation every
   single time?
4. "Guess what comes next" — based on *what*? Where does the knowledge come from?
5. Is `@` standard Python or a numpy thing?
6. What's the missing bit between a trained model and ChatGPT? (The route
   promises this and the chapter doesn't exist.)
7. Chapters 11–21 are listed as "NOT YET WRITTEN" but chapter 1 promises I'll
   train a transformer and watch an agent edit a codebase. Is that promise for a
   course that exists?

## Chapter 2 — Vectors

8. What does a vector with 1,000 dimensions *look* like? Should I stop trying to
   picture it, and if so what do I do instead?
9. ★ Where do the numbers in a word's vector come from? "Learned from data" —
   how?
10. Why three numbers per word in the example? Does the number of dimensions
    mean something?
11. Cosine similarity ignores length, but the panel says attention "deliberately
    uses the unnormalised dot product". Which do models actually use, and why the
    inconsistency?
12. Can the raw dot product be bigger than 1? Is there any limit at all?
13. What's the difference between a vector and a plain Python list? Why bother
    with `np.array`?
14. ★ What is Σ, and what does a subscript like `q_i` mean? What are the double
    bars in ‖q‖?
15. ★ How can cosine be negative? I was taught it as adjacent-over-hypotenuse in
    a right triangle, where it's always positive.

## Chapter 3 — The neuron

16. ★ Where *is* the "straight line" a neuron cuts with? Is it in a graph of x0
    against x1? Can I write its equation? (I think for AND it's x1 = −x0 + 1.5.)
17. ★ What is a gradient? It's mentioned in chapters 3, 4 and 5 before chapter 6
    defines it, and exercise 2 tests me on it.
18. Why doesn't ReLU's flat half throw away information? Half of every input is
    deleted.
19. If a neuron can be "dead", how would you ever find out?
20. Where do weights come from in a real network? The AND gate was wired by hand.
21. Is there one activation function per neuron, per layer, or per network?
22. What does `tanh` stand for and what's it for?
23. If sigmoid is bad because of the gradient thing, why does it still exist?
24. What does `lambda` mean in Python, and why does this chapter use `lambda` for
    one function and `def` for another?

## Chapter 4 — Networks

25. ★ Is `W @ x` just "one dot product per row of W"? Everything downstream
    depends on my guess here.
26. ★ Does the order matter — is `W @ x` different from `x @ W`? Chapters 2 and 3
    put the input on the left; chapter 4 puts it on the right; chapter 5 puts it
    back on the left.
27. Why does `x.shape` print `(2,)` with a dangling comma?
28. Why is there no bend on the last layer? (And why does chapter 5's XOR cell
    then put a sigmoid on the last layer?)
29. What is a "parameter"? Does a 100-billion-parameter model have 100 billion
    numbers in its Ws and bs?
30. Why is the middle layer called "hidden"? Hidden from whom?
31. In the decision-boundary figure, where do the dot colours come from? Who
    decides the right answer?
32. Can a network have layers of different sizes?
33. What does ŷ (y with a hat) mean?

## Chapter 5 — Gradient descent

34. ★ What does ∂ mean? How is `∂L/∂w` different from a normal fraction? And why
    is it sometimes a straight `d`?
35. ★ Where does `2 * (w - 1.5)` come from as the slope of `(w - 1.5)**2 + 0.4`?
    Is there a rule I can learn, or is this the calculus wall?
36. Why did the `+ 0.4` disappear from the slope?
37. If `slope_numerically` works and is so simple, why not use it for everything?
    Is backprop *only* a speed optimisation, not a new idea?
38. How do you pick a learning rate in real life? Just try numbers until it
    doesn't explode?
39. On a bumpy surface, how do you know whether the minimum you landed in is a
    good one?
40. What are momentum and Adam? They're named in the main text as if I know them.
41. Did the XOR network get the right *answers*, or just a low loss? Are those
    the same?
42. Why is it fine for all the biases to start at exactly zero when the weights
    have to be random?
43. XOR took 4,000 steps for a network of ~17 numbers. Real models have billions.
    How is that not impossible?
44. What does `←` mean instead of `=`?

## Chapter 6 — Backpropagation

45. ★ Why is the local slope of squaring `2e`? That's the first step of the whole
    backward pass and it's the one number I can't derive.
46. Why do we compute a gradient for `y`, the *target*? We can't change the right
    answer.
47. Is `dL = 1.0` a fact, or just a convention to start the multiplying? ("The
    loss changes one-for-one with itself" reads circular to me.)
48. In a real network a value feeds many things — how does the code know to wait
    until all the paths have reported before using a node's gradient?
49. Does backprop give *exactly* the same answer as nudging, or approximately?
    (The numbers matched to six places, which makes me think nudging is the
    approximate one — that's the opposite of what I assumed.)
50. If backprop costs about one forward pass, why does training take so much
    longer than using a model?
51. Why does the forward pass have to remember its intermediate values?
52. ★ What is a `class`? What is `self`? How does `x * w` know to call `__mul__`?
    How can a function defined inside another function see variables from around
    it?
53. Why is it `y * Value(-1.0)` instead of `- y`?

## Chapter 7 — Tokenization

54. ★ Where do the token *ids* come from? BPE produces strings like `"low"` —
    when does that become the integer 3419? The chapter is titled "Text becomes
    integers" and this half-step is missing.
55. How many merges do real tokenizers do? Is that the same as vocabulary size?
56. Does every model have a different tokenizer? Would one model's ids be
    gibberish to another?
57. `</w>` marks a word *ending*, but the figure says spaces attach to the
    *front* of the following word. Which convention do real tokenizers use?
58. If tokenization causes the strawberry problem, why not just feed models
    letters? Is character-level still "ruinous", or is that just tradition now?
59. Is tokenizing new text a *process* (applying merges in order) or a lookup?
    The panel says "greedily in training order", the main text implies a lookup.
60. What is a "context window"? It's used twice as if I know.
61. Could you deliberately hunt for glitch tokens in a model you had access to?
62. What are `zip`, slicing (`w[1:]`), and dictionaries? I've had to
    reverse-engineer all three from example code.

## Chapter 8 — Embeddings

63. ★ **What is PCA?** It gets one sentence, no code, no expansion of the
    acronym, and the chapter's headline figure is entirely made of it.
64. ★ Is PCA part of how embeddings *work*, or only a way to draw them flat?
65. What does PPMI stand for?
66. Why is there a logarithm in PMI? `C / expected` already answers "more than
    chance?".
67. Modern models learn embeddings "by gradient descent" — but gradient descent
    needs a loss. What is the model being wrong *about* while it learns word
    positions?
68. Why 4,096 dimensions? Who picks that and what changes at 1,000 or 40,000?
69. The panel says the 2-D picture is "a heavy projection" and adjacent-looking
    words may be far apart. So how much should I trust the clustering picture
    that the chapter's main evidence rests on?
70. If embeddings inherit biases from text, and you can't change the text, can
    anything be done at all?
71. In the one-hot demo everything scores 0 — what does a word score with itself?
72. ★ How do you sort a list by a computed score in Python? This blocked me in
    chapter 2's exercise 3 and again in chapter 8's exercise 3.

## Chapter 9 — Predicting the next token

73. ★ Is `np.log` a different log from the one on my calculator? What base, and
    why? (This made me get exercise 3 wrong: I'd answer 0.30, the intended answer
    is 0.69.)
74. What is `e`, and why is softmax built on `e` rather than 2 or 10?
75. What does the `|` mean in `P(x_t | x_1, …, x_{t−1})`?
76. What is temperature? (Deferred to chapter 15, which doesn't exist, but
    there's a slider for it in the figure.)
77. Why is it called "cross-entropy"? Neither word is explained.
78. The model outputs a hundred thousand numbers — who picks which token? Always
    the biggest, or random-but-weighted like the bigram demo?
79. What happens if the model gives a token *exactly* zero probability and that
    token occurs? Does the loss actually become infinite and break training?
80. How much context does a real model have? Thousands of words?
81. ★ The task is "predict the next token" — so how does a model ever *answer a
    question*? The jump from autocomplete to assistant is the thing I most want
    explained, and that chapter isn't written.
82. What does the `*` do in `zip(*options.items())`?

## Chapter 10 — Attention

83. ★ **What does `.T` do?** Ten chapters, four appearances, never once defined —
    and it's in the single most important line in the course.
84. ★ What does `@` do when both sides are grids? It has meant three different
    things across the course.
85. ★ What exactly is `d_k`? It appears in chapter 1's teaser, chapter 2's
    preview, chapter 10's formula and chapter 10's exercise 3, and its only
    definition is `K.shape[-1]` in code.
86. Why does the projection make the vectors *smaller* (d_model 8 → d_k 4)? Is
    that deliberate compression?
87. Why does −∞ become a weight of exactly zero? (I assume e to a big negative
    power, but nobody says.)
88. What is variance, and what does "the dot product has variance d" mean?
89. If attention has no notion of word order, how is that fixed? (Chapter 12,
    unwritten.)
90. What's an attention "head"? Used in the main text; the multi-head chapter is
    unwritten.
91. Attention can't say "nothing is relevant" and dumps spare weight on the first
    token ("attention sinks"). Is that a design flaw? Did anyone plan for it?
92. Attention outputs a new vector per token — then what? Another attention
    layer? How many? The course ends here.
93. Is chapter 2's "projection" (a shadow onto an arrow) the same idea as chapter
    10's "projection" (multiplying by W)? Same word, two meanings, one course.

---

## The questions I'd most want answered, if I could only pick five

1. What does `.T` do, and what does `@` do between two grids? (#83, #84)
2. What is PCA? (#63)
3. What base is `np.log`? (#73)
4. What is ∂, and where does `2*(w−1.5)` come from? (#34, #35)
5. How do you sort a list by a score in Python? (#72)

Every one of these is small. None of them is a hard idea. All five blocked me
for real, and four of them are notation or syntax rather than concepts — which
is what makes them so frustrating: I understood the ideas and got stopped by the
spelling.
