# 06 — Backpropagation

The first third of this chapter is the best explanation of anything I have ever
read. The last third is completely, totally out of my reach. There is no gradual
slope between them — it's a cliff, and it happens at one specific line.

## Where I got lost

**1. "a nudge in x moves y by 3x as much"**

```python
# Suppose:  a nudge in x moves y by 3x as much   (dy/dx = 3)
#           a nudge in y moves L by 2x as much   (dL/dy = 2)
# Then a nudge in x moves L by 6x as much:  3 * 2 = 6.
```

I read this maybe eight times. **`x` is a variable in this very example.** So
"3x" reads as "three times x", and I spent a long time trying to work out why the
answer depended on the value of x, and whether "2x" meant "2 times x" too, and
how `3x * 2x` could be `6`.

It eventually clicked that the "x" here is being used as the *multiplication
sign* — "3× as much", meaning "three times as much". Using × as shorthand for
"times" in a sentence whose variables are literally named x, y and L is a
genuinely cruel accident. Write "3 times as much" and the problem disappears.

This matters more than a normal typo because it's in the comment block that is
doing the entire job of explaining the chain rule without notation — which is
otherwise a brilliant idea.

**2. Two different notations for the same thing, never reconciled.**

- The callout box says `\frac{\partial L}{\partial x}` (curly ∂).
- The code comments say `dy/dx = 3` and `dL/dy = 2` (straight d).
- The variable names say `dy_dx`, `dL_dy`, `dL_dx`.
- Then in the by-hand cell the variables are just `de`, `dpred`, `dz`, `dw`,
  `dx` — the "dL/" part has silently been dropped, so `dw` means `dL/dw`.

That's four spellings of one idea in two screens. I had to build myself a little
translation table before I could read the code cell, and I still tripped when
`dw` turned out to mean `dL/dw` rather than "the change in w".

Naming the variables `dL_dw`, `dL_db`, `dL_dx` throughout would cost nothing and
would have saved me real confusion — and the print statement at the bottom
already *calls* them `dL/dw`, so the code knows what it means.

**3. "starts from ∂L/∂L = 1 — the loss changes one-for-one with itself"**

I still don't fully get this and I've thought about it a lot.

The chapter says the backward pass begins by setting the loss's own gradient to
1. In the code, `dL = 1.0` with no comment at all.

My problem: everything else in this chapter is "how much does the loss move if I
nudge *this thing*". So ∂L/∂L would be "how much does the loss move if I nudge
the loss" — which sounds like a nonsense question. Of course it moves by the same
amount. It's a circular sentence.

I *think* I now see that it's not really a fact so much as a **starting value you
need to get the multiplication chain going** — you can't multiply your way
backwards from nothing, so you seed the chain with 1 because 1 is the number
that doesn't change anything. If that's what it is, saying *that* would be much
more honest and much more useful than "the loss changes one-for-one with itself",
which sounds profound but told me nothing.

I'd genuinely like it phrased as: "Start the chain at 1. The backward pass is a
running multiplication, and 1 is where you start a multiplication."

**4. `d(e^2)/de = 2e` and friends — calculus, dropped in as comments.**

```python
de   = dL * (2 * e)     # d(e^2)/de = 2e
...
dw   = dz * x           # d(x*w)/dw = x
dx   = dz * w           # d(x*w)/dx = w
```

Same problem as chapter 5's `grad(w) = 2 * (w - 1.5)`, and now it's three
separate facts instead of one. Where does `2e` come from? Why is `d(x*w)/dw`
equal to `x` and not to `w`?

The second one I can actually reconstruct, and it's satisfying: if z = x·w and
x is 5, then bumping w by a tiny bit bumps z by 5 times that bit — so the "how
much" factor is 5, which is x. That reasoning is available to me with only
Algebra II! And the chapter *does* state the rule in prose ("Multiplication
swaps: each input's gradient is the incoming gradient times the other input"),
which is great.

But `2e` for the square is never justified anywhere, in prose or in a comment,
and I can't derive it. So one of the three local slopes in the worked example is
a magic number. That's the one place I have to take something on faith in an
otherwise faith-free chapter, and it happens to be the first step of the whole
backward pass.

**5. The autodiff engine. This is where I stopped.**

> "This is a complete automatic differentiation engine. It is about sixty lines,
> and PyTorch is this idea with fast kernels bolted on."

I have never seen a `class` in my life. I've written functions and for-loops in a
Python class at school and that's the whole of my experience.

Here is what's in this cell, all of it new, all at once:

- `class Value:` — never seen the keyword
- `def __init__(self, ...)` — never seen
- `self` — appears about twenty times and is never explained
- `__add__`, `__mul__`, `__repr__` — double-underscore names that apparently
  make `+` and `*` do custom things. I could tell something magic was happening
  because `x * w + b` later works on `Value` objects, but I could not tell you
  how the machine knows to call `__mul__`.
- `parents=()`, `op=""` — default arguments (again)
- `self._backward = lambda: None` — a lambda with *no arguments* that returns
  None. What is that for? Why would you make a function that does nothing?
- `def _backward():` defined **inside** `__mul__`, then assigned to
  `out._backward` — a function defined inside a function, that remembers the
  variables from around it. I know this is a real thing because it's clearly
  necessary here, but it is so far past anything I've seen that I can't even
  form a question about it.
- `isinstance`
- `set(parents)` and `seen = set()`
- `def build(v)` calling **itself** — recursion. Never seen.
- `reversed(order)`
- `(out.data > 0) * out.grad` — comparison multiplied by a number again

Then this line:

```python
e = x * w + b + y * Value(-1.0)
```

Why `+ y * Value(-1.0)` instead of `- y`? The by-hand version two cells earlier
just wrote `e = pred - y`. I *think* it's because subtraction wasn't taught to
the `Value` class, so you have to fake it by multiplying by −1 — but that's my
guess, it's not said, and it looks like a mistake.

I want to be really clear that I'm not complaining that autodiff is hard. I'm
saying the *Python* is a cliff. The course has spent five chapters carefully
teaching me one new operator at a time, next to a plain for-loop version. Then it
hands me object-oriented programming, closures, recursion, operator overloading
and default arguments in one cell and says "yes, this is all of it".

The word **"just"** isn't there, but "It is about sixty lines" is doing the same
job — implying this is small, when for me it's a foreign language.

**6. Forward references to chapters that don't exist.**

> "residual connections (chapter 13) add a path where the local slope is exactly
> 1"

and, in the Under the hood, "You will meet this exact expression again in chapter
14". The contents list says everything after chapter 10 is "NOT YET WRITTEN". So
these are pointers to nothing. It makes the promise "nothing here is a black box"
feel shakier — some boxes are just deferred to a chapter that isn't there.

## Words I didn't know

- ∂ (still! six chapters in, first appeared in chapter 5, never defined)
- `dy/dx` (the straight-d version)
- "local slope" — used constantly; I inferred it means "how much this one little
  operation's output moves when its input moves", which is fine, but it's never
  stated
- computation graph / node / parents
- "a different complexity class"
- class, `self`, `__init__`, `__add__`, `__repr__`, `isinstance`, `set`
- closure (never named, heavily used)
- recursion (never named, used in `build`)
- automatic differentiation / autodiff
- PyTorch, "kernels"
- "residual connection" (chapter 13, doesn't exist)
- "overflow"
- Jacobian, forward mode, reverse mode, scalar, activation memory, gradient
  checkpointing, softmax, cross-entropy, logits, "numerically stable" (Under the
  hood — I read the first sentence, saw `f:\mathbb{R}^n \to \mathbb{R}^m`, and
  closed it)
- `np.zeros_like`, `.copy()`, `2_000_000` (underscores in a number?)

## Where I had to re-read

- The `3x` / `2x` comment block — eight passes. See above.
- The by-hand backward cell — three passes, mostly to build my notation
  translation table.
- The two rules ("addition passes through", "multiplication swaps") — twice, and
  then they were rock solid. Good rules.
- The timing cell's `elapsed * 2_000_000 / 3600`. I worked out that 2,000,000 is
  a billion divided by 500, so it's scaling from 500 weights to a billion, and
  3600 turns seconds into hours. That took a couple of minutes and it's a nice
  bit of arithmetic — I'd have enjoyed a comment confirming I'd got it right.
- `dy = de * -1.0` — I re-read this several times because I couldn't see why
  we'd want the gradient with respect to `y`, the *target*. y is the right
  answer; it's given to us; we can't change it. Working out gradients for it
  seems pointless. Is it just falling out of the machinery for free? Nobody says.

## What actually clicked

The chain rule section is, genuinely, the best piece of teaching in this course.

- **"Effects along a path MULTIPLY. That is the entire idea."** That's it. That's
  the chain rule, and I understand it. I have heard the words "chain rule" from
  older kids at school in a tone that suggested it was terrifying, and it turns
  out to be *this*. If a nudge here triples something, and that something doubles
  the next thing, then the nudge sextuples the last thing. I could explain that
  to my little brother.
- **Checking it numerically in the same cell.** "Now check it numerically, so it
  isn't just a claim". YES. This is the thing I want from every chapter. The
  claim is made, then verified with the nudging method I already trust from
  chapter 5, in eight lines, and the two numbers agree. I *believed* it rather
  than accepting it. This one habit is what makes this course different from
  every video I've watched.
- **The two local rules.**
  - "Addition passes the gradient through untouched."
  - "Multiplication swaps: each input's gradient is the incoming gradient times
    the other input."
  Both are concrete, both are checkable, and the second one comes with a
  *reason* — "a weight on a large input has more influence, so it gets a larger
  gradient". That reason made me nod out loud. Of course an input that barely
  matters shouldn't have its weight yanked around.
- **The opening timing cell.** Making me run the slow way and watch it print
  something absurd — "a 1-billion-weight model would take N hours ...for ONE
  step of training" — before showing the fix. "The number that prints is why
  neural networks did not work for thirty years." That's the best motivation in
  the course. I *felt* the problem, so I wanted the solution.
- **"each node only needs to know one very local thing... without any node
  knowing anything about the network it sits in."** This is a beautiful idea and
  I got it. Nobody's in charge. Each little operation only knows its own job and
  the whole gradient falls out. That's the first time this stuff has felt elegant
  rather than just complicated.
- **The `+=` callout.** "Using = instead of += silently keeps only the last path
  and produces wrong gradients that still look plausible. It is one of the
  classic bugs." Even though I can't read the code it's about, I understood the
  *idea* — if something has two ways of mattering, you have to count both. And
  "wrong but still look plausible" is a scary and memorable thing to be warned
  about.
- **The vanishing/exploding paragraph finally paid off chapter 3.** "Multiply a
  hundred numbers slightly below 1 and you get essentially zero." Three chapters
  ago I was told ReLU won for reasons involving gradients and I had to take it on
  trust. Now I actually understand why: ReLU's local slope is 1, and multiplying
  by 1 a hundred times doesn't shrink anything. That's a genuinely satisfying
  callback and it made the earlier chapter retroactively better.
- The Linnainmaa story in the Under the hood — sixteen years between inventing
  the technique and anyone realising what it was for. I read that bit even though
  I couldn't read the rest of the panel, and it's great.

## Questions I still have

1. What does ∂ mean, and why is it sometimes a straight d?
2. Why is the local slope of squaring `2e`? Is there a rule I could learn, or is
   this the calculus wall?
3. Why do we compute a gradient for `y`, the target? We can't change the right
   answer.
4. Is `dL = 1.0` a fact, or just a convention to start the multiplying? (I think
   the latter and I'd like to be told.)
5. In a real network the same value feeds lots of things — how does the code know
   it has to wait until *all* the paths have reported back before it uses a
   node's gradient? The `build`/`reversed` bit is clearly about ordering but I
   can't read it.
6. Does backprop give exactly the same answer as the nudging method, or only
   approximately? The cell says "They agree" and the numbers matched to 6 decimal
   places, which makes me think the *nudging* one is the approximate one. Is
   backprop the exact one? That inverts what I assumed.
7. If backprop is the same cost as a forward pass, why does training take so much
   longer than using a model?
8. Why does the forward pass have to "remember" its intermediate values? (The
   Under the hood mentions memory being the thing that makes models not fit on a
   GPU, which sounds important and interesting, and it's locked behind Jacobians.)

## The exercises

**Exercise 1** — what makes backprop cheap?
I'd pick **b** ("Intermediate results are shared: the gradient arriving at a node
is computed once and reused for every parameter feeding into it").
Moderately confident, arrived at partly by elimination. (a) is out because the
chapter's whole point is that the *numerical* method is the crude one and
backprop agrees with it exactly. (c) is out because the chapter says it's "not
'faster'. A different complexity class" — a GPU would just be faster. (d) is out
because it says it gets gradients for *every* parameter.
So I get to (b) confidently, but I want to admit that I couldn't have *generated*
(b) myself — I recognise it as consistent with "chain those local answers
together", not as something I understood independently.

**Exercise 2** — when does `+=` vs `=` matter?
**b**. Completely confident — the callout box states this almost word for word.
Honestly this exercise is a reading-comprehension check rather than a test of
understanding, since the answer is in bold two paragraphs up.

**Exercise 3** — z = x*w, x = 5, w = 2, gradient 3 arrives at z. What's dL/dw?
**15.** Confident, and this is my favourite exercise in the chapter.
Reasoning: "multiplication swaps — each input's gradient is the incoming gradient
times the *other* input". The other input to w is x = 5. So 3 × 5 = 15. The trap
is obviously to use w = 2 and answer 6, and I nearly did before re-reading the
word "other". That's a well-built question: it tests exactly one idea and it
punishes exactly the mistake the prose warned about.

**Exercise 4** — write the `_backward` body for `__add__`.
**No. Not a chance.** And I want to be precise, because the *concept* is easy —
the hint even gives it to me: "addition passes the incoming gradient through
unchanged — to both inputs — and gradients accumulate". I know what it should
do.

What I can't do is write it, because I don't know:
- what `self` refers to inside a function inside a method
- how `_b()` can see `out` and `other` when they're defined outside it
- what `out.grad` will hold at the time `_b` runs (nothing has been assigned to
  it at the point the code is written, which makes no sense to me)

Copying the pattern from `__mul__` I'd guess:

```python
def _b():
    self.grad  += out.grad
    other.grad += out.grad
```

...and I think that might actually be right, but purely by copying the shape of
`__add__` in the cell above, which is already fully written out four screens
earlier. So the exercise reduces to "copy these two lines", which means it either
tests nothing or tests something I definitely can't do. There's no middle
version of this exercise for someone like me, and I think there should be — the
chapter's own by-hand cell (`dz = dpred * 1.0`) is a much better level for this.

## Did I want to keep going?

Half. I want to keep going because the chain rule finally makes sense; I'm
dreading the next chapter that starts with `class`.
