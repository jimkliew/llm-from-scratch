# 01 — Orientation

## Where I got lost

Honestly, not badly lost yet, because this chapter is mostly promises. But there
were two places I stopped.

**1.** "This loop is pure mathematics — **matrix multiplies** and one squashing
function."

I don't know what a matrix is. I've never seen one. I know what multiplying is
and I know what a variable is, and that's about where I stop. So the sentence
that's supposed to reassure me ("it's simple, it's just X and Y") used two things
I don't have. It landed as "it's simple, it's just [thing you don't know] and
[other thing you don't know]", which is the opposite of reassuring.

Also "one squashing function" — squashing what? I pictured squishing a number to
make it smaller, which may or may not be right.

**2.** The six-line code block. I know I was told "no need to understand it yet",
and I do appreciate that. But I couldn't read *any* of it, not even roughly:

```python
scores  = Q @ K.T / np.sqrt(d_k)
```

- `Q` and `K` are capital letters, which in my Python class meant constants, so
  I don't know what they are.
- `@` — in Python I've only ever seen `+ - * / %`. Is `@` multiplication? A
  special operator? I genuinely don't know.
- `.T` — a method? An attribute? Transpose is a word I've heard in music.
- `np.sqrt` I can guess is square root. `d_k` I can't guess at all. It's a
  variable named with a subscript, which I've only seen in maths, not code.
- `softmax`, `causal_mask` — no idea, but the comments help a bit.

The comment "how much should each token look at each other token?" is a nice
sentence but I don't know what a token is yet either, and the figure already used
"tokens" twice before this.

**3.** "The whole machine" figure description. This is dense. In one paragraph
I got: tokens, vectors, attention, feed-forward layers, probability, vocabulary,
sampled, system prompt, tool definitions, harness. That's ten new nouns in about
four sentences. I read it three times and I still can't retell it. I *think* the
big picture is: text → chopped up → turned into numbers → numbers get mixed
together → out comes a guess for the next chunk → glue it on → repeat. If that's
right, I'd have liked *that* sentence first and the ten nouns after.

## Words I didn't know

- matrix / matrix multiply
- squashing function
- token
- vector (used in the figure before chapter 2 defines it)
- attention
- feed-forward layer
- vocabulary (in the model sense — "a probability for every token in its
  vocabulary")
- sampled (as a verb, "one token is sampled")
- system prompt
- tool definitions
- harness (this one *is* explained, and well)
- the chain rule ("why the chain rule is the whole game")
- decision boundary (in the route list / README)
- protocol frame ("one protocol frame at a time")
- CPython, WebAssembly
- linear algebra, calculus (named in "you don't need these", which is fine, but
  I don't know what they are so I can't tell if I'm being reassured or warned)

## Where I had to re-read

- The figure description, three times. See above.
- "Almost every confusing thing about these systems comes from mixing up two
  separate loops." I had to read the two bullets underneath twice before "the
  harness is ordinary software you write" clicked. The problem was that I read
  "loop" as the Python `for` loop I know, and I kept trying to see a `for` in it.
  It's actually more like "the thing that happens over and over". Once I decided
  that, both bullets made sense.

## What actually clicked

Genuinely a lot, and I want to be fair about this:

- **"given some text, guess what comes next. Not 'understand', not 'think' —
  guess the next chunk of text, over and over, very fast."** This is the best
  sentence I've read about AI. It's the first time anyone has told me what the
  thing *does* instead of what it *is*. I could explain this to my mum tonight.
- **The two loops.** Model = the guessing maths, no memory, doesn't know what a
  tool is. Harness = normal code you write, decides what to show the model and
  actually runs the tools. The line "It has no memory, no state, and no idea what
  a 'tool' is" surprised me — I assumed ChatGPT remembered things itself. That
  reframed the whole thing for me and it's the reason I want to keep reading.
- **"Nothing here is a black box. There is no chapter that says 'and then magic
  happens'."** I've bounced off three YouTube videos that did exactly that. This
  promise is why I'm still here.
- The idea that I can edit the code and press Run. "Breaking things is the point"
  is a good thing to tell a nervous person.

## Questions I still have

1. What is a matrix? Is it just a grid of numbers? Is a "matrix multiply"
   different from normal multiplying?
2. What's a token? Is it a word, or a letter, or something in between? The
   diagram says text is "split into tokens" but not how.
3. If the model "has no memory", how does ChatGPT remember what I said three
   messages ago? Is it that the harness just re-sends the whole conversation
   every single time? That feels wasteful but it's the only thing I can think of.
4. "guess what comes next" — guess based on *what*? Where does the knowledge come
   from? I assume the answer is "training" but the word training isn't used here.
5. Why is `@` used for something in Python? Is that standard Python or a numpy
   thing?
6. The route lists things like "why a trained model still isn't ChatGPT" — what
   *is* the missing bit? I'm curious enough that I'd read that chapter first if
   I were allowed.
7. The contents list says chapters after 10 are "NOT YET WRITTEN". Chapter 1
   promises "By the end you will have trained a real transformer on your own
   machine and watched an agent read, search and edit a codebase". So the promise
   is for a course that doesn't exist yet? That made me nervous about investing
   the time.

## The exercises

There aren't any in this chapter. That's fine — nothing to practise yet. Though
I'd honestly have liked one tiny thing to *do*, even just "run this cell", to
prove the Python actually works before I commit.

## Did I want to keep going?

Yes — a lot. This is the first explanation of AI I haven't bounced off, and the
"guess the next chunk" line alone made it worth it.
