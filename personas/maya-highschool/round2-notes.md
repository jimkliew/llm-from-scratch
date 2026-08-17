# Maya Chen — Round 2 Beta Read Notes

Who I am for this read: 16, junior year, Algebra II (so: functions, exponents, systems of equations, some sequences/sigma notation, basic unit-circle trig but shaky), no calculus, no linear algebra, no programming of any kind — I have never opened a code editor before today. I read all 16 chapters in order, start to finish, no skimming.

Format below: per chapter — where I got lost (verbatim quote + what confused me), symbols/jargon used before being explained, places that assumed knowledge I don't have, what genuinely clicked, and whether I could actually do the exercises.

---

## 01 — Orientation

**Where I got lost:** Nowhere, really. This chapter is a trailer, not a lesson.

**Unexplained symbols/jargon:** The preview code block has `Q @ K.T / np.sqrt(d_k)`, `causal_mask`, `softmax` — but it explicitly says "a preview — no need to understand it yet" and "You will understand every symbol of this by chapter 10." That's the right move. I didn't feel bad not understanding it because I was told not to yet.

**Assumed knowledge:** None that I could find.

**What clicked:** The "two loops" framing (inner loop = model, outer loop = harness) is genuinely great. I've used ChatGPT and never once thought about it as two separate systems. This gave me a mental hook I kept using for the rest of the course.

**Exercises:** None in this chapter.

---

## 02 — Vectors

**Where I got lost:** This line, in the third code cell:

> `sim = np.array([[cosine(a, b) for b in vecs] for a in vecs])`

Nobody has told me what `for x in y` inside square brackets does — a "list comprehension" — let alone a *nested* one, two levels deep, building a grid. I could kind of guess from the output (it's a table) but I could not have written this myself or explained why there are two `for`s. This is a Python-syntax problem, not a math problem, and it's never addressed anywhere in the whole course.

**Unexplained symbols/jargon:** `@` for dot product is explained great (side-by-side with the loop version — genuinely one of the best explanations in the whole course). `np.linalg.norm` appears with no gloss on what "norm" means as a word, though the code above it computes length by hand first, so I could infer it. The `\sum_i` notation in "the name" callout is defined in the same sentence it appears ("Multiply each pair of matching numbers; add up the results") — good, no complaint there.

**Assumed knowledge:** The "Under the hood" panel derives the algebraic/geometric dot-product equivalence using the law of cosines and `cos θ`. I don't really know the law of cosines. It's collapsed by default though, so I didn't feel forced to read it, and I skipped it without guilt.

**What clicked:** The drag-two-arrows widget. Watching the number flip sign as I rotated one arrow past 90° made "dot product measures agreement" feel obvious in a way the formula alone never would have. The heatmap of cat/kitten/dog/car/truck cosine similarities, with "nobody programmed that block structure, it fell out of the numbers" — that's the sentence that made me actually excited about the rest of the course.

**Exercises:** 1 and 2 were fine (multiple choice, and one hand computation). Exercise 3 — write `most_similar` — was not doable for me without help. I've never written a Python function before this point (the chapter never showed me `def`, `return`, or how to loop over a list and track the best one). I could describe in English what it should do, but I could not have produced working code.

---

## 03 — The neuron

**Where I got lost:**

> `relu = lambda z: np.maximum(0, z)`

This is the first time I've seen the word `lambda` in my life, and it's never explained — not here, not later. I eventually figured out from context it's just "a tiny function," but the word itself is scary and unexplained jargon dropped into a code comment with zero fanfare.

**Unexplained symbols/jargon:** "activation function," "bias," "squash" are all explained well in prose before the formula appears — genuinely good sequencing. `lambda` (Python), as above, is not.

**Assumed knowledge:** The "Under the hood" collapse proof uses `W_1 x + b_1`, `W_2 W_1`, i.e., matrix notation and matrix multiplication — but chapter 3 has only ever shown a single neuron with vector-vector dot products. Matrices as a concept aren't formally introduced until chapter 5, two chapters later. It's collapsed/optional, so low-stakes, but if a curious reader (me, on the first read) opens it early, it's opaque.

**What clicked:** The slider widget — pushing a weight to zero and watching the edge visually disappear, pushing the bias very negative with ReLU and watching the neuron "die." The AND-gate-by-hand code, and the challenge "now make it OR by changing ONE number" — that's a great, concrete, doable moment where I felt like I was steering the model, not just reading about it.

**Exercises:** 1 and 2 fine (conceptual multiple choice). Exercise 3 (flip the bias to make OR) was genuinely doable — it's a one-number change on code I'd just watched run, and the hint told me exactly what threshold to think about. This is exercise design done right.

---

## 04 — XOR

**Where I got lost:** This one, quietly, in the code rather than the prose:

> `h = relu(W1 @ x + b1)` where `W1 = np.array([[1.0, 1.0], [1.0, 1.0]])`

`W1` is a 2×2 grid of numbers multiplying a vector with `@`. Chapter 2 only ever taught me `@` between two flat lists producing one number. Here suddenly `@` takes a grid and a list and produces a *list*. Nothing in this chapter explains that a matrix (a grid) times a vector means "dot each row separately." I could follow the comments enough to trust the arithmetic worked, but I did not understand the *operation* — that explanation doesn't arrive until chapter 5's "Notation: @ just grew a second meaning" box, a full chapter later. So for all of chapter 4, `@` on a grid is unexplained magic.

**Unexplained symbols/jargon:** "QED" appears with no gloss — I happen to know it from geometry class, but it's a fair bet a lot of 16-year-olds wouldn't. The inequality proof (chapter's "Why you can't" section) is genuinely followable with Algebra II — I could do that algebra myself.

**Assumed knowledge:** As above, matrix-vector multiply is used a full chapter before it's taught.

**What clicked:** This was my favorite chapter so far. The history (Rosenblatt, the Navy's absurd 1958 prediction, the "AI winter," Minsky dying in a boating accident) made it feel like a story, not a lecture. The drag-the-line widget where I personally tried and failed to separate XOR with a straight line — that's the single best pedagogical moment in the course to this point, because I *proved the impossibility to myself with my hands* before being shown the proof. And "watch the fold" — seeing the two orange points slide on top of each other after the hidden layer — made "the hidden layer redraws the map" click instantly and permanently.

**Exercises:** 1–3 fine. Exercise 4 (build your own XOR network by filling in W1, b1, W2, b2) — I could copy the chapter's own solution, but if asked to derive it fresh I'd have struggled, since I still don't consciously understand what `W1 @ x` computes (see above).

---

## 05 — Networks and the forward pass

**Where I got lost:** Nowhere new — and this is notable, because this chapter is where the `@`-on-a-matrix and `.T` notation from chapter 4 finally gets explained:

> "Notation: @ just grew a second meaning... W @ x is the same as [ W[0] @ x, W[1] @ x, W[2] @ x ]"

This is exactly the explanation I needed in chapter 4. It's clear, it's got the worked-out expansion, and it explicitly calls back to chapter 2. My one complaint: it should come *before* chapter 4 uses it, not after.

**Unexplained symbols/jargon:** None new that I noticed. "He initialisation" is named in the Under the Hood panel but not explained beyond "variance 2/n_in" — fine, it's optional depth.

**Assumed knowledge:** None beyond what's now been given.

**What clicked:** "Multiply. Bend. Multiply. Bend. A hundred-billion-parameter model is this, with bigger matrices and more of them." That one sentence made the entire scale of modern AI feel demystified rather than intimidating — it's the same three lines of code, just bigger. The "what architecture buys you" widget (0 hidden neurons = always a straight line, no matter how many times you randomize) was a great, hands-on confirmation of chapter 4's lesson.

**Exercises:** 1 and 2 fine. Exercise 3 (general `forward(x, layers)` for any depth) — doable by pattern-matching the chapter's two-layer example into a loop, though I'd need to already know how to write a `for` loop in Python, which still hasn't been taught anywhere in the course text itself (I'm inferring Python syntax entirely from reading other people's code, not from being taught it).

---

## 06 — Loss and gradient descent

**Where I got lost:** Nowhere seriously — this might be the best-written chapter in the course for someone at my level. My one nitpick:

> `w \leftarrow w - \eta \, \frac{\partial L}{\partial w}`

The `∂` symbol appears here for the first time with no text explaining "this is called a partial derivative, and it just means the slope, exactly like the number you computed by hand two paragraphs ago." The chapter had already built "slope" as an intuitive numerical concept (the finite-difference `slope_numerically` function) before showing this formula, so I could match ∂L/∂w to "the slope thing we just did," but a one-line aside ("this symbol, ∂, just means slope — you already computed one above") would have removed all doubt instead of leaving me to infer it.

**Unexplained symbols/jargon:** η (eta) for learning rate is named in prose right next to the formula — fine. "Convex," "L-Lipschitz," "condition number" appear in the Under the Hood panel, well beyond me, but again optional and clearly walled off.

**Assumed knowledge:** None in the main text.

**What clicked:** Genuinely everything. The step-by-step "which way is downhill" printout, watching lr=1.1 explode ("about 1,400× larger after twenty steps... 1.5 million× after forty") — that made divergence visceral instead of abstract. The narrow-valley/bumpy/saddle widget was excellent: "where you begin decides which minimum you fall into" is a sentence I'll remember. This chapter made we genuinely understand *why* training can fail, not just that it can.

**Exercises:** 1 and 2 fine. Exercise 3 (`descend(grad, start, lr, steps)`) — doable, following the pattern from the shown loop, though again requires basic Python loop syntax I've never been formally taught, only inferred.

---

## 07 — Backpropagation

**Where I got lost, hard, for the first time in the whole course:**

> `class Value:`
> `    def __init__(self, data, parents=(), op=""):`

This is where the course lost me. Not the *idea* of backprop — the chain rule explanation ("effects along a path multiply") is honestly wonderful, and the step-through computation-graph widget is clear. I followed the hand-computed example (`x, w, b, y = 2.0, -1.0, 1.0, 3.0`) just fine.

But then the "~60 line autodiff engine" arrives, and it uses: `class`, `self`, `__init__`, operator overloading (`__add__`, `__mul__` — the idea that writing `a + b` secretly calls a function I never see called), a `set()`, a closure (`_backward` is a function defined *inside* another function that remembers variables from outside itself, which is never explained and is genuinely one of the more confusing things in programming even for people who do know Python), and recursion (the `build()` function calling itself). None of these ideas — class, object, method, operator overloading, closure, recursion — have been introduced anywhere in the course before this point, and they are never explained here either. The text moves straight from "here is a complete automatic differentiation engine" to the code, with prose only covering the *math* concept (gradients accumulate, `+=` not `=`), never the *Python* concept (what is `self`, why does `out._backward = _backward` matter, why do I never call `_backward()` directly).

I could read the surrounding prose and nod along to "backprop is the chain rule, applied automatically, in one backward sweep, in roughly the cost of one forward pass" — that idea is clear. But I could not read this code. I skimmed past it and trusted the words around it. If I'd been asked to predict what `L.backward()` does line-by-line, I couldn't have.

**Unexplained symbols/jargon:** `class`, `self`, `__init__`, `__add__`/`__mul__` (dunder methods), closures, `set()`, recursion — all unexplained, all first appearing here, none explained anywhere else in the course either.

**Assumed knowledge:** Object-oriented programming, at minimum "what is a class and an instance," which is usually itself a multi-week unit in an intro CS course. This chapter assumes it in passing.

**What clicked (genuinely, despite the above):** The opening timing demo — "more than seven months of compute for a SINGLE step of training... this is not slow, it is impossible" — was viscerally effective at explaining *why* backprop had to be invented, before showing what it is. And the chain-rule-with-no-calculus explanation ("a nudge in x moves y by 3x as much... then a nudge in x moves L by 6x as much: 3*2=6") is the clearest explanation of the chain rule I have ever read, calculus class included. I wish the whole chapter had stayed at that level and left the class-based engine as an optional "under the hood," the way chapter 4 walled off its hardest proof.

**Exercises:** 1 and 2 (conceptual) were doable from the prose alone, without needing to understand the code. Exercise 3 (numeric, `z = x*w`, find dL/dw) was fine — pure chain-rule arithmetic. Exercise 4 (write the `_backward` body for `__add__` inside the `Value` class) — I could not do this. I don't know what `self.grad += out.grad` even means as a statement, because I don't know what `self` refers to.

---

## 08 — Tokenization

**Where I got lost:** Nowhere major. One small snag:

> `words = [tuple(w) + ("</w>",) for w in corpus.split()]`

Another list comprehension, plus `tuple(...)`, plus tuple concatenation with `+`. By this point I'd seen list comprehensions enough times (chapters 2, 4, 5) that I could pattern-match what it probably does, but it's still never been taught, only repeatedly used.

**Unexplained symbols/jargon:** None serious. `Counter` from `collections` is used with no explanation of what it is, but its behavior (`.most_common(1)`) is self-explanatory from the printed output.

**Assumed knowledge:** None beyond ambient Python-by-osmosis.

**What clicked:** This whole chapter is fantastic and needed zero math background. Running the BPE loop myself and watching it discover "low," "new," and "-est" without anyone telling it about English morphology — that's a real "oh, THAT'S how it knows subwords" moment. The "strawberry" and inconsistent-number-splitting examples finally explained two things I'd personally seen ChatGPT get wrong and never understood why. This chapter, more than any other so far, connected directly to my own lived experience using these tools.

**Exercises:** 1–3 fine (conceptual/arithmetic). Exercise 4 (`most_common_pair`, weighted counting) is a reasonable step up from the shown code — doable by close imitation, less so from scratch.

---

## 09 — Embeddings

**Where I got lost:**

> "Then squash those long, sparse rows down to a handful of dimensions with PCA, keeping the directions along which words differ most."

PCA (Principal Component Analysis) is just named and used — it's the thing that actually produces the 2D word-map widget I'm about to play with — but never explained even at a hand-wavy level beyond that one clause. I don't know what "squash down" mechanically means or why it preserves the directions words differ most. The widget caption repeats "principal components" with no more explanation ("They have no names — meaning lives in relative positions, not in the axes themselves" is a nice sentence but doesn't tell me how the axes were chosen). This is a bigger gap than it looks, because the entire visual the chapter is built around depends on a technique that's just asserted, not shown, unlike literally everything else in the course so far (dot product, gradient descent, backprop, BPE — all built from scratch in front of me). PCA is the first "trust me" moment in the course.

**Unexplained symbols/jargon:** "PPMI" is actually explained reasonably well with the worked code example (expected-vs-actual co-occurrence). PCA is not, as above.

**Assumed knowledge:** Some notion of "dimensions" and "reducing" them, which if you don't already have an intuition for (I sort of do, from the 2D scatter plot itself) would be rough.

**What clicked:** The king − man + woman ≈ queen arithmetic. I'd heard this fact quoted in pop-science articles for years without ever understanding it was literal vector subtraction you could run in six lines of code. Genuinely delightful. The "honest caveat" box — admitting the demo excludes the three input words from candidate answers, and that without that trick you'd usually just get one of the inputs back — is exactly the kind of intellectual honesty that makes me trust the rest of the course more.

**Exercises:** 1 and 2 fine. Exercise 3 (`top_k`) — doable by adapting the `cosine`/sorting pattern already shown a couple of times now.

---

## 10 — Predicting the next token

**Where I got lost:** Nowhere. This might be the single clearest chapter in the course.

**Unexplained symbols/jargon:** "Logit" is formally and clearly defined here ("a raw score for every token... which can be any number at all") — this is the chapter that pays off chapter 1's "you'll understand this by chapter 10" promise, and it does. The natural-log callout —

> "Which logarithm?: The natural log... If you punch log into a calculator you will usually get base 10 instead, and every number below will look wrong."

— is the single most useful sentence in the entire course for someone my age, because I absolutely would have grabbed my calculator's `log` button and gotten confused. This is real, specific, anticipatory teaching.

**Assumed knowledge:** None that tripped me up.

**What clicked:** "Being confidently wrong is punished enormously — the log of a tiny number is a large negative." The three-way comparison (confident+right vs unsure vs confident+wrong) made cross-entropy loss feel like common sense instead of a formula. The bigram-model widget generating locally-sane, globally-nonsense sentences, followed immediately by the V^n combinatorial explosion argument for why you can't just use bigger n-grams — that's a complete, self-contained, convincing argument, and it set up attention perfectly.

**Exercises:** 1–3 fine. Exercise 4 (numerically stable softmax) — the hint fully explains the trick (subtract the max, it cancels out), so this is genuinely doable, one of the better-scoped coding exercises in the course.

---

## 11 — Attention

**Where I got lost:** Nowhere conceptually — this chapter earns its reputation as the "big payoff" chapter and it delivers. The Query/Key/Value-as-a-soft-dictionary framing is excellent, and by this point `@`, `.T`, softmax, and √d_k have all actually been taught, so the six-line `attention()` function was the first piece of "real" model code in the whole course I could read top to bottom and understand every line of *without* needing to know Python internals — because every operation in it (matrix multiply, elementwise where/mask, softmax, matrix multiply) had already been individually explained in earlier chapters.

**Unexplained symbols/jargon:** None new and unexplained. `-np.inf` is used without comment but is self-explanatory in context ("never at the future").

**Assumed knowledge:** None beyond what's built.

**What clicked:** Watching "cat" put 45% attention on itself and 41% on "mouse" ("the other animal") — concrete, small, real numbers, not an abstract diagram — made attention feel like arithmetic instead of magic. The √d_k explanation calling back to chapter 2's "Under the hood" panel (which I'd skipped at the time!) closed a loop I didn't know was open — I actually went back and reread that chapter 2 box after finishing this section, which I think is exactly what the authors wanted. The "why the mask is not optional" explanation (if position 3 could see position 4, it would just copy the answer and learn nothing) is a clean, memorable argument.

**Exercises:** 1–3 fine. Exercise 4 (implement `attention(Q, K, V, causal=False)`) — very doable, since the chapter's own worked example is nearly the literal answer with the causal branch removed.

---

## 12 — Multi-head attention and masking

**Where I got lost, badly, for the second time in the course:**

> `Q = (X @ W_q).reshape(seq, n_heads, d_k).transpose(1, 0, 2)   # (heads, seq, d_k)`

`.reshape` and `.transpose(1, 0, 2)` are used here for the first time in the entire course, on a 3-dimensional array, and neither is ever explained — not what "reshape" does to the underlying numbers, not what the axis-order tuple `(1, 0, 2)` means, not even a sentence like "this just relabels which axis is which without moving any numbers." I had, by this chapter, built up a real mental model of vectors (lists) and matrices (grids) from chapters 2 and 5. A 3D array indexed by (heads, seq, d_k), and *permuting its axes*, is a genuinely new spatial idea, and it's dropped into a single dense code cell with only an inline shape comment. The chapter itself seems to know this is hard — Exercise 4 literally warns "Getting the axis order wrong here is the classic transformer bug, and it silently produces plausible-looking garbage" — but that warning comes *after* asking me to implement `split_heads` myself, with no worked explanation of what reshape/transpose actually do, anywhere in the course, before or after.

I want to be precise about what I did and didn't understand: I understood *why* multi-head attention exists (one weighted average can't track subject + clause + verb simultaneously — good motivating example) and *what it buys you conceptually* ("heads split the width rather than duplicating it" — the parameter-count demo made that concrete and convincing). What I did not understand is the actual mechanics of how a matrix becomes "8 separate matrices" via reshape/transpose. That's a real gap, and it's the second time in the course (after chapter 7's `class`) that the code is meaningfully harder than the prose around it.

**Unexplained symbols/jargon:** `reshape`, `transpose(...)` with axis-order argument, as above.

**Assumed knowledge:** Comfort with multi-dimensional array indexing — which is a real, nontrivial skill even people who know some Python have to build deliberately (it's usually its own unit in a numpy tutorial).

**What clicked:** The four-heads-on-one-sentence widget (entities head links cat/mouse, verbs head finds only "chased," determiners head links the two "the"s) is a fantastic, concrete demonstration that different heads really do ask different questions — genuinely convincing without needing the reshape mechanics to appreciate it. "Those flat rows are not a bug" (explaining attention sinks) was a nice unexpected connection to a real, weird behavior of real models. The mask-before-vs-after-softmax demo, with the "63% of its attention budget" number, made a subtle correctness bug feel concrete and important rather than pedantic.

**Exercises:** 1–3 fine (conceptual/arithmetic, don't require writing reshape code). Exercise 4 (`split_heads`) — not doable for me without external help; I don't have the mental model of reshape/transpose this needs.

---

## 13 — Position

**Where I got lost:** Partially, here:

> `angle = pos / (base ** (i / d))` ... `out[i] = x[i] * c - x[i+1] * s`

This is a 2D rotation formula (`x' = x cos θ − y sin θ`, `y' = x sin θ + y cos θ`). I have done the unit circle in precalc-adjacent Algebra II, so sin/cos themselves aren't alien, but *rotating a pair of coordinates by an angle* as an operation on data (not a geometry-class picture of a literal point on a circle) took me a re-read to connect. The widget (two arrows rotating, angle between them preserved when both shift together) genuinely helped bridge this — more than the code did — so I'd call this "assumed knowledge I mostly have but that isn't freshly taught," rather than a full blocker.

**Unexplained symbols/jargon:** None seriously new — sin/cos are used but not redefined, which is fine given they're standard math-class vocabulary, just not guaranteed-fresh for everyone at my level.

**Assumed knowledge:** Comfort with sin/cos and with "rotating a point by an angle" as an abstract operation, not just a static picture.

**What clicked:** The order-blindness proof ("dog bites man" and "man bites dog" producing identical, just-reordered output) was a great, concrete demonstration of a limitation I'd never have guessed attention had. The "positional clock" heatmap (fast-cycling columns on the left, nearly-constant columns on the right) made sinusoidal encoding feel like a real physical metaphor (a clock with many hands at different speeds) rather than an arbitrary formula. And "move both sliders together, the dot product doesn't change; move only one, it does" for RoPE is a great, minimal, hands-on way to prove "relative position is what's preserved" without needing to trust the algebra.

**Exercises:** 1–3 fine. Exercise 4 (implement `rope`) — the hint gives the exact rotation formula, so it's mechanically doable even without deep trig comfort, just plug-and-chug.

---

## 14 — The transformer block

**Where I got lost:** Nowhere new conceptually. The GELU polynomial (`0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))`) has magic constants with zero explanation of where they come from, but the chapter doesn't lean on me understanding them — it's presented as "here's the approximation everyone uses," which is honest enough that I didn't feel cheated.

**Unexplained symbols/jargon:** "RMSNorm" is explained functionally (rescale each token's vector to a consistent magnitude) — enough to follow, though the actual formula (`root-mean-square`) assumes I know what "root mean square" means as a named concept, which Algebra II doesn't really cover by that name (I know "average" and I know "square root," but the term "RMS" itself was new).

**Assumed knowledge:** Minor: "root mean square" as a named quantity.

**What clicked:** The residual-stream-as-highway metaphor is the best metaphor in the whole course. "A layer with nothing useful to say can output near-zero and cost nothing" made the whole architecture feel elegant rather than arbitrary. The 40-layer signal-magnitude demo (plain stack decaying to ~0, residual version staying healthy) made "why residual connections matter" a visible fact on a chart, not a claim I had to take on faith. "Attention gets all the attention... two-thirds of the parameters are in the boring two-layer MLP" was a genuinely surprising, well-earned twist — I'd never have guessed that from all the attention-focused hype I've absorbed from the internet.

**Exercises:** 1–3 fine. Exercise 4 (`block(x, attn, ffn, norm)`) — doable, it's a direct pattern-match onto the two-line formula given right above it.

---

## 15 — Train one yourself

**Where I got lost, for the third and worst time in the course:**

> `dxhat = dy * g` `dx = (dxhat - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / r`

...and the whole `backward()` function around it. This chapter's forward pass (`forward()`) I could actually follow, because by chapter 14 I understood residuals, RMSNorm-as-a-concept, attention, and feed-forward as ideas, and the comments explicitly cite the chapter each line came from — genuinely well done, and I felt proud reading it.

But the `backward()` function is a wall. It's the manual backpropagation derivative of RMSNorm, softmax, and every matrix multiply in the whole block, chained together, with variable names like `dhpre`, `dao`, `dp`, `ds`, `dq`, `dk` that I could not hold in my head simultaneously, and operations like:

> `np.add.at(G["tok"], c["idx"].reshape(-1), dx.reshape(-1, D))`

which is a "scatter-add" — accumulate values into specific rows of an array by index — that is never explained anywhere, is genuinely one of the more obscure numpy functions that exists, and appears here for the only time in the entire course with zero comment. Chapter 7 taught me the *idea* of backprop (local gradients, chain rule, `+=` because paths merge) using a tiny four-node graph I could trace by hand. This chapter is that same idea scaled up to real production code with none of the hand-holding chapter 7 had — no step-through widget, no small worked numeric example first, just the finished 40-line function. The surrounding prose ("This is the part people get wrong, silently... a backward pass with a sign error still runs, still produces plausible-looking numbers") is honest and well-written, but it's explaining *why gradient checking matters*, not *what any given line of this code does*. I trusted it worked because the chapter told me it checks out against finite differences (which I did understand, from chapter 7) — but I could not read `backward()` myself.

**Unexplained symbols/jargon:** `np.add.at` (scatter-add), as above. Adam's `m`, `v`, bias-correction terms (`1 - 0.9**step`) are used with a one-line pointer back to chapter 6's optional "under the hood" box, which I hadn't fully absorbed either (see chapter 6 notes above — that box was over my head and optional).

**Assumed knowledge:** Real fluency in reading dense numpy code with many single/double-letter variable names and implicit shapes — this is graduate-level ML-engineering code, not "here's a symbol you learned three paragraphs ago."

**What clicked, despite the above:** The gradient-checking idea itself — "never trust a hand-written backward pass, check it against the slow-but-obviously-correct method" — landed, because chapter 7 had already built the slow method in my head, so I understood *why* the relative-error printout mattered even though I couldn't have produced the numbers being checked. "Try breaking it: delete `/ np.sqrt(D)`... only Wq and Wk go wrong" was a great, concrete illustration of how subtle these bugs are. And the final generate-text cell, watching my own trained model actually produce "the cat sat on..." with real words and spaces and periods it invented from raw characters — that was the single most rewarding moment of the entire course. I did not understand how `backward()` worked, but I unambiguously understood *that it worked*, and that felt like a genuine payoff for 14 chapters of buildup.

**Exercises:** 1 and 2 (conceptual/arithmetic about why gradient-checking matters, and interpreting the loss number) were fine and didn't require me to understand the backward-pass code. Exercise 3 (`top_k_sample`) was fine — self-contained, previewing chapter 16, doable from the description alone.

---

## 16 — Sampling and decoding

**Where I got lost:** Nowhere. After chapter 15's wall, this chapter was a relief — pure conceptual/statistical reasoning, no new hard code, no new math notation beyond softmax with temperature, which was already fully explained back in chapter 10.

**Unexplained symbols/jargon:** `np.argsort`, `np.cumsum`, `np.searchsorted` appear in the top-p code with no explanation of what each does individually, but there's a worked example directly above the exercise that uses them in a way I could imitate, and the *concept* (sort by probability, keep a running total, cut off once you cross a threshold) is explained clearly enough in prose that I didn't need to parse the numpy calls to understand the idea.

**Assumed knowledge:** None that tripped me up.

**What clicked:** "Human text is not the highest-probability text... good generation is not about finding the most likely output" was a genuinely surprising, well-argued idea — I'd never questioned why ChatGPT doesn't just always say the "best" word. The three-panel "push temperature to 0.1 → everything collapses to Paris... push it to 2.0 → xyzzy becomes a real possibility... temperature 2.0 + top-p 0.9 → varied but sane" walkthrough is the clearest explanation of a practical LLM setting I've ever encountered, and I will genuinely think about temperature differently next time I use an AI tool. Ending the whole course on "for anything with a right answer, set temperature to 0" felt like a satisfying, practical, real-world close.

**Exercises:** 1–3 fine. Exercise 4 (`top_p`) — doable, direct pattern match on the worked example two sections above it.

---

## Overall shape of where I got lost

There's a very clear pattern across all 16 chapters: **every math concept in this course is taught from scratch, patiently, and it works.** I never once got lost on dot products, gradients, softmax, attention, or RoPE as *ideas* — the widgets and the "watch it happen" framing consistently did their job. Nobody assumed I knew calculus or linear algebra, and it showed, in a good way — chapter 6 in particular could be handed to any Algebra II student with confidence.

But there's an entirely separate axis the course does *not* treat with the same care: **Python-the-language**, as opposed to Python-as-a-vehicle-for-math. `@` and `.T` are taught explicitly and well. List comprehensions, `lambda`, `class`/`self`/dunder methods/closures, and `.reshape`/`.transpose` axis manipulation are never taught at all — they just appear, get used increasingly heavily (a little in ch. 2, a lot by ch. 7, and overwhelmingly by ch. 12 and 15), and the course's confidence that "you need zero prerequisites, not even Python" stops being true right around chapter 7, and becomes flatly false by chapter 15's `backward()` function. The three places I "got lost" hardest — ch. 7's `class Value`, ch. 12's `reshape`/`transpose`, ch. 15's `backward()` — are all instances of the same underlying gap: real Python fluency, silently assumed, in a course that promises none is needed.
