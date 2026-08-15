# 01 — Orientation

Nothing here is wrong. It is a framing chapter and the framing is unusually honest.

## Errors
None found.

## Imprecision

- > "A large language model is a machine that does exactly one thing: given some text, guess what comes next."

  Fine as a description of the *pretraining objective*. It stops being literally true after
  instruction tuning / RLHF, where the model is optimised against a reward model rather than
  against next-token likelihood. The chapter promises an "Alignment" part later, so I will
  hold judgement — but the sentence is stated as a permanent definition, not a stage-one
  definition, and it will need a retraction later. Better: "…is trained to do exactly one
  thing", which is defensible throughout.

- > "This loop is pure mathematics — matrix multiplies and one squashing function. It has no
  > memory, no state, and no idea what a 'tool' is."

  "No state" is true of the *function*, and false of any actual implementation, which carries a
  KV cache. That is a state that is semantically redundant (it is a function of the prefix) but
  it is real, and it is where a lot of the inference chapter will have to live. Worth one clause.

- > "matrix multiplies and one squashing function"

  There is more than one non-linearity in a transformer: softmax, the MLP activation, and the
  normalisation layers (which are non-linear in the input, being a division by a norm). "One
  squashing function" is a rhetorical simplification that a reader will have to unlearn twice.

## Overclaiming

- > "That single trick, done well enough and wrapped in the right scaffolding, is what everyone
  > means when they say 'AI' in 2026."

  Rhetoric, and I do not object to rhetoric in an orientation chapter, but "everyone" is doing
  a lot of work — diffusion models, protein structure prediction, and everything in my own
  field are also called AI and are not next-token predictors.

- > "There is no chapter that says 'and then magic happens'."

  A promise, not a claim. I will check it.

## Derivation gaps
N/A.

## Citation check
No citations in this chapter.

## What was genuinely well done

- The **two-loop** framing (model / harness) is the single most useful thing I have read in an
  introduction to this material, and I have read several. Almost every confused conversation I
  have had with colleagues about "can the model remember X" collapses once you separate these.
- Stating up front that the teaser code will be understood symbol-by-symbol by chapter 10, and
  then actually delivering it in chapter 10, is a real structural commitment.
- "the code is not simplified for teaching — it is the actual computation." Mostly true, and
  where it is not (chapter 5's dropped factor of 2 — see that note) it is worth flagging.

## Terminology

- "harness" is the course's own coinage for what the field variously calls the *scaffold*,
  the *agent framework*, or the *orchestration layer*. It is a good word, but a reader going
  to papers will not find it. One parenthetical would fix this.
- "squashing function" — see below on chapter 3. The standard terms are *activation function*
  or *non-linearity*; "squash" is actively misleading for ReLU, which is unbounded above.
