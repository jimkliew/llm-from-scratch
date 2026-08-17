# Round 2 grader audit — code exercises

16 code exercises found (`grep -n "id: '" src/chapters/*.js | grep -i code`). Read prompt/solution/check
(and `wrong[]` where present) for every one, invented adversarial wrong solutions, and ran the real
`check` code against them with `python3` (numpy 1.23.5).

Exercises already hardened with a `wrong[]` array (ch05, ch10, ch15-topk, ch16-topp, ch20, ch21) were
not re-tested against those specific known-bad answers — I looked for *new* holes instead.

## CONFIRMED HOLES

### 1. src/chapters/ch02-vectors.js — `code-cosine` (`most_similar`)
No `wrong[]` array. Two independent holes:

**1a. Hardcoding passes.** The check only ever calls `most_similar` with `target = vecs[0]` and
`target = vecs[3]`, so a function that pattern-matches on the input instead of computing anything
passes.

**1b. Missing cosine normalization passes.** The prompt is specifically about *cosine* similarity, but
the check never varies vector magnitude, so a plain dot product (no division by norms) gives the same
ranking on this data and passes.

Verified: `/private/tmp/.../scratchpad/ch02_test1.py` and `ch02_test2.py`, both print `PASSED`.

Fix (add to check, closes 1b at least):
```python
# Long vector, wrong direction: raw dot product would rank it top; cosine must not.
words2 = words + ["loud"]
import numpy as np
vecs2 = np.vstack([vecs, np.array([50.0, 40.0, 5.0]) * 0 + np.array([5.0, 0.5, 3.0])])
assert most_similar(vecs2[0], vecs2, words2) != "loud", (
    "a long vector pointing the wrong way must not win — are you dividing by both norms?"
)
```
(1a is a generic "only two fixed probes" issue — harder to close without randomized/parametrized
targets; flagging for awareness rather than proposing a single patch.)

### 2. src/chapters/ch09-embeddings.js — `code-nearest` (`top_k`)
The check never asserts `len(result) == k`. A function that ignores `k` entirely and returns **all**
words sorted by cosine similarity still passes every assertion (`result[0]`, `result[1]`, and the
`top_k(vecs[3], vecs, words, k=2)[1]` check all still index correctly into a longer list).

Verified: `/private/tmp/.../scratchpad/ch09_test1.py` → `IGNORES-K HOLE: PASSED, len(result)= 6`.

Fix:
```python
assert len(result) == 3, f"top_k(..., k=3) must return exactly 3 words, got {len(result)}"
```

### 3. src/chapters/ch13-position.js — `code-rope` (`rope`)
The relative-position ("same gap → same score") property that the check leans on hardest is a generic
consequence of rotation composition — it holds for **any** consistent per-pair angle schedule, not just
the correct `pos / base**(i/d)`. A solution using the wrong exponent (e.g. `base**i` instead of
`base**(i/d)`) still passes identity-at-0, norm-preservation, gap-invariance, and gap-sensitivity.

Verified: `/private/tmp/.../scratchpad/ch13_test1.py` → `WRONG-FREQUENCY-SCHEDULE HOLE: PASSED`.

Fix (pin an actual numeric value from the correct frequency schedule, using d=4 so more than one pair
exists to distinguish `i` from `i/d`):
```python
import numpy as np
x2 = np.array([1.0, 0.0, 1.0, 0.0])
r = np.asarray(rope(x2, 1, base=10000), dtype=float)
expected = np.array([np.cos(1.0), np.sin(1.0), np.cos(1/100.0), np.sin(1/100.0)])
assert np.allclose(r, expected, atol=1e-6), (
    f"rope(x, pos=1, base=10000) with d=4 should give {expected}, got {r} — "
    "check the exponent is i/d, not i"
)
```

### 4. src/chapters/ch15-train.js — `code-generate` (`top_k_sample`)
The check only tests aggregate statistical behaviour over many draws. A solution that accepts the
`rng` parameter but silently samples from the **global** `np.random` state instead still passes every
assertion, because the statistics look the same either way — it just breaks reproducibility, which is
presumably the entire reason the function takes an `rng` argument.

Verified: `/private/tmp/.../scratchpad/ch15_test1.py` → `IGNORES-RNG-ARG HOLE: PASSED, ratio= 1.34...`.

Fix:
```python
r1 = top_k_sample(probs, 2, np.random.default_rng(42))
r2 = top_k_sample(probs, 2, np.random.default_rng(42))
assert r1 == r2, (
    "two calls with freshly-seeded, identically-seeded rng objects must return the same "
    "result — are you using the passed-in rng, or numpy's global random state?"
)
```

### 5. src/chapters/ch21-agent-loop.js — `code-gate` (`gate`) — most important find
This is a permission/security gate exercise, and the hole is a security bypass. The check tests that
approving `edit_file` doesn't approve `delete_all` (a *different* tool), but never tests approving the
**same** tool that has a `"deny"` policy. A solution that treats `"deny"` as just another
approval-overridable rule (merging its logic with `"confirm"`) passes every existing assertion, and lets
`{"delete_all"}` in `approved` silently flip a hard-denied tool to `run: True`.

Verified: `/private/tmp/.../scratchpad/ch21_test1.py` → all existing asserts pass, and
`gate({"name": "delete_all"}, POLICY, {"delete_all"})` returns `{'run': True}`.

Fix:
```python
# A 'deny' policy must be absolute — being in 'approved' must not override it.
still_denied = gate({"type": "tool_use", "name": "delete_all", "input": {}}, POLICY, {"delete_all"})
assert still_denied["run"] is False, (
    "delete_all is 'deny' — approval must not override a deny rule, only refine a 'confirm' one"
)
```

## Verified solid (adversarial attempts failed / already well-guarded)
- ch04-xor.js `code-xor` — checks all 4 truth-table cases, non-zero W1, and that removing relu breaks it.
- ch05-network.js `code-forward` — already has a `wrong[]` pair; also independently checks depth-generalization and no-relu-on-last-layer via a negative-output case.
- ch06-gradient-descent.js `code-descent` — checks path length, first step, and 200-step convergence; tried fixed-gradient and sign-flip bugs, both caught.
- ch07-backprop.js `code-backward` — explicitly tests `y = x + x` gradient accumulation (the classic `=` vs `+=` bug).
- ch08-tokenization.js `code-bpe` — tried a max-instead-of-sum weighting bug, caught by the "widest vs newest" tie-break case.
- ch10-language-model.js `code-softmax` — already has `wrong[]`; also tests overflow at extreme logits and rejects "subtract min" specifically.
- ch11-attention.js `code-attention` — leak test (changing V[3] must not affect earlier causal rows) plus an exact numeric match against the correctly-scaled reference.
- ch12-multi-head.js `code-multihead` — exact slice-equality checks catch the classic reshape/transpose-order bug directly.
- ch14-block.js `code-block` — check recomputes the exact expected arithmetic and compares with `np.allclose`, plus explicit post-norm and no-residual negative checks. About as airtight as a grader gets.
- ch16-sampling.js `code-topp` — already has `wrong[]`; boundary (crossing token kept), tight-p, and p=1.0 all explicitly tested.
- ch20-protocol.js `code-loop` — already has 3 `wrong[]` entries; independently checked message alternation, tool-call order, id-matching, and single-message batching for parallel tool calls.
