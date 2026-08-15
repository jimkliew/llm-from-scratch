# Maya's report — "LLMs from Scratch", chapters 1–10

**Who I am:** 16, high school junior. Algebra II — I know variables, graphs,
parabolas, Pythagoras, logs (base 10), and basic right-triangle trig. I have
never seen calculus, matrices, vectors, Σ, or ∂. I've done a bit of Scratch and
a few weeks of Python at school: for-loops, `if`, `def`, lists, `print`. I had
never heard of numpy.

**How far I got:** all ten written chapters, in order, reading every code cell
and attempting every exercise. I did not skip anything, including the Under the
hood panels (I opened them all and closed most of them fast).

---

## The honest overall verdict

**I finished, and I understand more about AI than I did a week ago by a large
margin.** That is not faint praise. I have bounced off several YouTube
explanations and one library book. This is the first thing that got me to the end
with actual, transferable understanding. I can now explain, unprompted:

- that a language model outputs a probability for every token, not text
- why "strawberry has three r's" is hard, and that it's not a reasoning failure
- what a neuron is (a thing that checks whether a weighted total clears a bar)
- why one layer isn't enough, using XOR, which I verified with a pencil
- what gradient descent is (the slope points uphill, so walk the other way)
- what the chain rule is (effects along a path multiply)
- what attention is (a dictionary lookup where nothing has to match exactly)

That's a lot. The course's core teaching instinct — **show the picture, then the
concrete example, then the formula; make the reader break it on purpose; never
say "magic happens"** — is right, and when it's followed properly the chapters
are outstanding. Chapter 7 (tokenization) is close to perfect for someone like
me. Chapter 5's `slope_numerically` cell, chapter 6's chain-rule comment block,
chapter 4's XOR table, chapter 10's dictionary analogy and chapter 8's honest
caveat about analogies are all genuinely excellent teaching that I'd point other
people to.

**What went wrong is almost never the ideas. It's the notation and the Python.**

That's the finding I'd most want the author to hear. Not once did I hit a concept
I couldn't grasp when it was explained in English. I hit *sixteen* pieces of
notation and syntax that were used before — or entirely without — being defined.
The course is careful and generous about ideas and careless about symbols, and
because I have no other source for the symbols, they are the thing that stops me.

There are two specific patterns:

**Pattern A: the course has a brilliant habit and forgets to use it.** In chapter
2, the dot product is shown as an explicit for-loop *next to* the `@` version.
That single move taught me an operator permanently. The same move is never used
again — not for matrix multiply, not for list comprehensions, not for `zip`, not
for the causal mask, not for the autodiff engine. Every one of those is where I
got stuck. The cure for my worst problems is a technique the course already
invented in chapter 2.

**Pattern B: the best beginner content is hidden inside the expert panels.** The
glitch tokens (ch7), the embedding-bias explanation (ch8), self-supervision
"the text is the label" (ch9), and "'dog bites man' and 'man bites dog' are the
same set of vectors" (ch10) are four of the most interesting and most
*accessible* things in the whole course. All four are in Under the hood panels,
sandwiched between Jacobians and Lipschitz constants, where a reader like me is
trained not to look. I only found them because I got into the habit of opening
each panel and scanning for English sentences.

**A structural worry:** chapters 11–21 are listed as "NOT YET WRITTEN", but the
written chapters point forward to 12, 13, 14 and 15 as if they exist — including
for things introduced and then deferred (temperature has a slider in chapter 9's
figure and its explanation is in an unwritten chapter). Chapter 1's promises
("you will have trained a real transformer... watched an agent edit a codebase")
are for a course that isn't there yet. And the biggest question the course
creates — how does "predict the next token" become an assistant that answers
questions? — is exactly the one it can't yet answer.

**Did I want to keep going?** After every chapter, yes. Chapter by chapter: 1 —
yes, a lot. 2 — yes, because of the heatmap. 3 — yes, the AND gate made me feel
clever. 4 — yes, but I felt like I was faking it. 5 — yes, badly. 6 — half; I was
dreading the next `class`. 7 — absolutely. 8 — yes. 9 — yes, but shaken. 10 —
yes, and there's nowhere to go.

---

## Top problems, worst first

### 1. `@` silently means three different things, and only the first is taught

- **Chapters:** 2, 4, 5, 10 (everywhere)
- **Quote (ch2, taught properly):** `print("numpy   :", q @ k)      # the @ operator does exactly the loop above`
- **Quote (ch4, not taught at all):** *"Stack those rows and you have a matrix — and computing the whole layer becomes a single matrix multiply."* / `z = W @ x + b`
- **Quote (ch10, still not taught):** `scores = Q @ K.T / np.sqrt(d_k)`
- **Why it broke me:** Chapter 2 gave me a precise, checkable definition of `@`
  ("multiply matching positions and add") which I trusted and could execute by
  hand. Chapter 4 then applies `@` to a 3×2 grid and a 2-long list, where there
  are no "matching positions" — six numbers against two. The definition I was
  given does not apply and no new one is offered. Chapter 10 applies it to two
  grids: a third distinct behaviour. From chapter 4 onward I was operating on a
  guess ("maybe it's one dot product per row?") that was never confirmed. Every
  formula in the second half of the course contains this operator. This is the
  single deepest crack in the course for me.
- **Fix:** In chapter 4, immediately after `z = W @ x + b`, add the explicit-loop
  twin exactly as chapter 2 does:
  ```python
  z = []
  for row in W:                 # one row per neuron
      z.append(row @ x)         # each row is a chapter-2 dot product
  z = np.array(z) + b
  print(z, "==", W @ x + b)
  ```
  and one sentence: **"A matrix multiply is one dot product per row. That's the
  whole thing — and note the input has moved to the right of the `@`, because
  now the order matters."** Then in chapter 10, one more line for grid-times-grid:
  "one dot product per (row of Q, column of K-transpose) pair."

### 2. `.T` is never defined, anywhere, in ten chapters

- **Chapters:** first appears 5, then 6, then 10
- **Quote (ch10):** `scores = Q @ K.T / np.sqrt(d_k)     # how much should each token look at each?`
- **Why it broke me:** This is *the* line of the course. Chapter 1 shows it and
  promises "You will understand every symbol of this by chapter 10." Chapter 2
  previews it. Chapter 10 delivers it. And `.T` — one of eight symbols in it — is
  never explained in prose, in a comment, or in a callout. I finished the course
  unable to compute the course's headline formula by hand, because of a two-
  character operation nobody ever mentioned. It's the cheapest possible fix and
  the most conspicuous omission.
- **Fix:** Four lines wherever `.T` first appears, ideally in chapter 4 alongside
  the matrix section:
  ```python
  M = np.array([[1, 2, 3],
                [4, 5, 6]])
  print(M.shape, "->", M.T.shape)   # (2,3) -> (3,2)
  print(M.T)                        # rows become columns
  ```
  plus one sentence in chapter 10 saying why the flip is needed there ("we want
  every query dotted with every key, so K has to be turned on its side").

### 3. `np.log` is natural log and nobody says so — I got an exercise wrong while reasoning correctly

- **Chapter:** 9
- **Quote:** *"Assign 100% to the right token and the loss is 0. Assign 1% and the loss is 4.6."*
- **Why it broke me:** In Algebra II, `log` means base 10. That's the button on my
  calculator. log(0.01) = −2, so the loss should be 2. I checked three times and
  concluded I'd misunderstood the whole section. Then **Exercise 3** asks for the
  loss when p = 0.5, and I would have confidently answered **0.30** — the right
  formula, the right arithmetic, the wrong base, marked wrong. Nothing is more
  destructive to a beginner than being told they're wrong when their reasoning is
  correct. I only rescued it by noticing 4.6/2 ≈ 2.3 and half-remembering `e`
  from the softmax formula, which is an unreasonable amount of detective work.
- **Fix:** One parenthesis at first use: *"(`log` here means natural log — base
  e, about 2.718 — which is what `np.log` computes. It's not the base-10 `log`
  on a calculator.)"* Consider printing `np.log(0.5)` in the cross-entropy cell
  so the number is visible before the exercise asks for it.

### 4. PCA is a whole pipeline stage compressed into one clause

- **Chapter:** 8
- **Quote:** *"Then squash those long, sparse rows down to a handful of dimensions with PCA, keeping the directions along which words differ most."*
- **Why it broke me:** The chapter names its own pipeline — "count, reweight,
  reduce". Count gets a code cell and a heatmap. Reweight gets a code cell and
  three paragraphs. **Reduce gets one sentence and an unexpanded acronym.** And
  reduce is the step that produces the chapter's headline figure, the scatter
  plot where animals cluster with animals. The caption then says "the first two
  principal components", a phrase that has never appeared. I finished the chapter
  not knowing what PCA does, and — worse — not knowing whether it's *part of
  embeddings* or just *a way to draw them*. That's a big difference and I can't
  tell which. This is the closest thing in the course to "and then magic
  happens", which chapter 1 explicitly promised there would be none of.
- **Fix:** Either (a) a short runnable cell showing PCA squeezing a wide table to
  two columns and the clusters surviving, with "PCA = principal component
  analysis: find the few directions along which things differ most, and throw the
  rest away"; or (b) an explicit black-box flag: **"We're using PCA purely to
  draw a 2-D picture of a high-dimensional space. It is not part of how
  embeddings work. Treat it as a camera."** Option (b) costs two sentences and
  removes the whole problem.

### 5. Calculus results appear as bare assertions, three chapters running

- **Chapters:** 5 and 6
- **Quote (ch5):** `def grad(w):  return 2 * (w - 1.5)`
- **Quote (ch6):** `de   = dL * (2 * e)     # d(e^2)/de = 2e`
- **Why it broke me:** Chapter 5 spends an excellent cell teaching me to get a
  slope by *nudging* — which is rise over run, which I can do. Then the very next
  cell throws that away and asserts an exact slope formula with no derivation, no
  comment, and no acknowledgement that a new kind of thing just happened. Where
  does the 2 come from? Where did `+ 0.4` go? Chapter 6 does it again with `2e`,
  which is the **first step of the entire backward pass** — so the one number I
  can't derive is the one the whole chain hangs off. The course's promise is
  "nothing is a black box"; these are small black boxes at load-bearing points,
  and the silence made me feel I'd missed a prerequisite everyone else had.
- **Fix:** One sentence at first occurrence: *"Getting an exact slope formula like
  this is calculus, which this course deliberately doesn't require. You could
  replace `grad(w)` with `slope_numerically(w)` from the cell above and get the
  same answer — just slower. That's all backprop is optimising."* Then *show*
  that substitution running in the same cell, so the reader sees the two agree.
  This turns a gap into a reassurance.

### 6. The autodiff engine is a Python cliff, not a maths one

- **Chapter:** 6
- **Quote:** *"This is a complete automatic differentiation engine. It is about sixty lines, and PyTorch is this idea with fast kernels bolted on."*
- **Why it broke me:** This one cell introduces `class`, `__init__`, `self`,
  `__add__`/`__mul__`/`__repr__` (operator overloading), closures (a `def` inside
  a `def` that captures surrounding variables), recursion, `set`, `isinstance`,
  and default arguments — **all at once, none explained**, to a reader whose
  entire Python experience is for-loops and functions. Up to this point the
  course has introduced roughly one new operator per chapter with a plain-loop
  twin. This is the moment I stopped reading and started skimming, and I never
  fully came back. Exercise 4 then asks me to write inside it. The framing "it is
  about sixty lines" implies smallness; for me it's a foreign language.
  Crucially, the *concept* (each node records how to push gradient to its
  parents, then replay in reverse) I understood completely from the prose.
- **Fix:** Mark the cell explicitly as optional-and-advanced ("if you haven't met
  Python classes, read the comments and skip the code — the by-hand version above
  is the real lesson"). Better: add a class-free version first, using a plain
  list of `(operation, inputs, output)` tuples and a loop over it in reverse.
  That's the same idea in Python I can read. And retarget exercise 4 at the
  by-hand backward pass (`dz = dpred * 1.0`), which is a level I can actually
  reach.

### 7. Code exercises need Python that was never taught — and the same one appears twice

- **Chapters:** 2 exercise 3, 8 exercise 3 (also 4, 7)
- **Quote (ch2):** *"Write a function most_similar(target, vecs, words) that returns the word whose vector has the highest cosine similarity to target — excluding target itself if it appears in the list."*
- **Quote (ch8):** *"Write top_k(target, vecs, words, k=3) returning the k words with the highest cosine similarity to target, best first"*
- **Why it broke me:** These are the same exercise, six chapters apart, and I
  failed both for identical reasons that nothing in between addressed: I don't
  know how to walk two lists together, I don't know how to compare two numpy
  arrays for equality (`==` clearly doesn't return True/False here), and I don't
  know how to sort or rank by a computed score. In chapter 2 I invented a hack
  (`if s < 0.999`) to "skip itself" — **and it fails on the chapter's own data**,
  because `cat` and `kitten` are deliberately at ~0.999. Noticing that my own
  workaround broke on the example I'd just been shown was the single most
  demoralising moment in the course. Failing the same task twice, six chapters
  apart, made me feel the course wasn't going to teach me the thing I kept
  needing.
- **Fix:** Add a two-minute "Python you'll need" aside somewhere in Part I
  covering `enumerate`/`zip`, and ranking by score (`max(..., key=...)` and
  `sorted(..., key=...)`) with plain-loop equivalents. Change chapter 2's
  exercise to skip by *index* rather than by value (`skip_index`), removing the
  array-equality trap. And if chapter 8's exercise is going to be the same task
  again, say so and make it explicitly a "you can do this now" callback.

### 8. Σ, ∂, the double-bar norm and P(·|·) are used without ever being taught

- **Chapters:** 2, 5, 6, 9
- **Quote (ch2):** *"Formally it is just: q · k = \sum_{i} q_i k_i"*
- **Quote (ch5):** *"w ← w − η ∂L/∂w. That is gradient descent, complete. The η is the learning rate: how far to step."*
- **Why it broke me:** Chapter 2's sentence contains three things I've never seen
  (Σ, the subscript, and the ·) and calls them "just". Chapter 5's formula
  contains three things (←, η, ∂L/∂w) and explains exactly one of them — η. The
  ∂ symbol is used across chapters 5, 6 and beyond and is *never once* defined;
  in chapter 6 it also silently alternates with a straight `d` and with variable
  names like `dw` that actually mean `dL/dw`, giving four spellings of one idea.
  I coped by ignoring every formula and reading the code first, which is a
  strategy that worked but means the formulas — a stated feature of the course —
  did nothing for me except cost time and confidence. The word **"just"** in
  front of unfamiliar notation is a specific, repeated sting: it tells me this is
  the easy version, so failing it must be my fault.
- **Fix:** A one-screen "notation" aside on first use of each, framed as
  translation to code: *"Σ means 'add up'. The i underneath is a loop counter.
  `Σ q_i k_i` is character-for-character the for-loop you just wrote."* And for
  ∂: *"∂L/∂w is a compact way of writing `grad(w)` — how much L moves per unit of
  w. The curly ∂ means we're nudging only this one weight and holding the rest
  still."* Also: drop "just" and "simply" in front of any notation the reader
  hasn't met.

### 9. Chapter 5 silently contradicts chapter 4 twice in one code cell

- **Chapters:** 4 → 5
- **Quote (ch4):** `return W2 @ h + b2                 # output layer  (no bend on the last one)`
- **Quote (ch5):** `pred = 1 / (1 + np.exp(-(h @ W2 + b2)))`
- **Why it broke me:** Two contradictions in one cell. (a) Chapter 4 states the
  rule "no bend on the last layer"; chapter 5's XOR trainer puts a sigmoid on the
  last layer with no mention, no name, and no reason. (b) Chapter 4 establishes
  `W @ x` with "one row per neuron"; chapter 5 writes `X @ W1` with `W1` of shape
  (2, 4) for a 4-neuron layer — the input has moved sides and neurons are now
  *columns*. I spent real time assuming I'd misremembered chapter 4, went back,
  and found I hadn't. For a beginner with no external reference, discovering the
  book has changed its mind is much worse than encountering something hard: it
  destroys the ability to trust my own notes.
- **Fix:** Either make the conventions consistent across chapters, or add one
  explicit line where they change: *"Note we've flipped to `X @ W` here, with one
  column per neuron — this is the convention you'll see in real code, and it's
  the same arithmetic."* And name the sigmoid on the output: *"we add a sigmoid
  here because XOR's targets are 0/1 and we want the output squeezed into that
  range — the 'no bend on the last layer' rule from chapter 4 applies when the
  output is an unbounded score."*

### 10. The chain-rule explainer uses "x" to mean "times" in an example whose variable is named x

- **Chapter:** 6
- **Quote:** `# Suppose:  a nudge in x moves y by 3x as much   (dy/dx = 3)`
- **Why it broke me:** This comment block is doing the most important job in the
  course — explaining the chain rule with no calculus notation — and it's a great
  idea. But "3x as much" means "three times as much", while `x` is *literally a
  variable in the same example*. I read this eight times trying to work out why
  the answer depended on the value of x, and how `3x` times `2x` could be 6.
  I lost about fifteen minutes on a typographic accident, right at the moment the
  course was handing me its best idea. (Honourable mentions in the same tier:
  chapter 10's figure alt text has a table flattened mid-sentence — *"but the
  arithmetic is identical.the 0.0 0.0 0.0 0.0 2.2..."* — which reads as
  corruption; chapter 7's exercise 3 gives an answer of 3,000 tokens by one of
  the chapter's own rules and 2,667 by the other; and chapter 3's prose gives away
  the answer to its own exercise 3 before asking it.)
- **Fix:** Write "3 times as much" and "2 times as much". Never use x, ×, or `*`
  as a multiplication word in an example whose variables are single letters. And
  give the alt-text table in chapter 10 a line break and a header.

---

## What I'd keep, exactly as it is

So this doesn't read as a list of complaints — these are the things that made the
course work, and I'd protect them from any rewrite:

- The dot-product-as-a-for-loop cell in chapter 2. It permanently taught me an
  operator. **This technique is the answer to half the problems above.**
- The AND gate in chapter 3, and "the bias sets the bar the sum has to clear".
- The XOR table in chapter 4, and the h1-wakes-up-and-gets-subtracted-twice
  moment. I traced every row by hand and it's the best "oh!" in the course.
- "Multiply. Bend. Multiply. Bend."
- `slope_numerically` in chapter 5. It let me compute a slope without calculus.
- Being told to set `lr = 1.1` and watch it explode. Breaking things on purpose
  taught me more than the working versions.
- "Effects along a path MULTIPLY. That is the entire idea." — followed
  immediately by checking it numerically "so it isn't just a claim". That habit
  is the best thing this course does.
- All of chapter 7. The strawberry explanation is the reason I told other people
  about this course.
- Chapter 8's honest caveat: *"It is a real effect with a thumb quietly resting
  on the scale."* Teaching me that the famous demo has a hidden rule taught me
  more than the demo. It's why I trust this course.
- Chapter 9's "Not a word. Not an answer. A hundred thousand numbers that sum
  to 1."
- Chapter 10's soft-dictionary analogy, and giving Q/K/V dialogue.
- "Nothing here is a black box." It's mostly true, and the places it isn't are
  all fixable in a paragraph each.
