/* ---------------------------------------------------------------------------
   A counting language model.

   An n-gram model is the simplest thing that deserves the name: count how often
   each token follows each context, normalise, and you have a probability
   distribution over what comes next. That is exactly the task a transformer
   performs — the difference is entirely in how the distribution is computed.

   Building it here makes two things concrete before chapter 10 needs them:
   what "the model outputs a distribution" actually means, and why a fixed,
   short context is not enough.
   --------------------------------------------------------------------------- */

export const CORPUS = `
the cat sat on the mat and the cat was happy .
the dog sat on the rug and the dog was happy .
the cat chased the mouse and the mouse ran away .
the dog chased the cat and the cat ran away .
a small cat sat on a warm mat .
a large dog sat on a soft rug .
the mouse ate the cheese and the cat watched the mouse .
the child fed the cat and the child fed the dog .
the cat slept on the bed and the dog slept on the floor .
the sun was warm and the sky was blue .
the rain fell and the ground was wet .
the child ran to the park and the dog ran to the park .
the cat climbed the tree and the bird flew away .
the bird sang in the tree and the child listened .
a cat and a dog lived in the house .
the house was warm and the fire was bright .
the child read a book and the cat slept .
the book was old and the pages were thin .
`;

/** Split into word tokens, keeping punctuation as its own token. */
export function tokenize(text) {
  return text.toLowerCase().match(/[a-z']+|[.,!?;]/g) || [];
}

/**
 * Train an n-gram model.
 * @param {number} n  1 = unigram (ignores context), 2 = bigram, 3 = trigram…
 */
export function trainNgram(corpus, n = 2) {
  const tokens = tokenize(corpus);
  const vocab = [...new Set(tokens)].sort();
  const counts = new Map();   // context string -> Map(token -> count)

  for (let i = n - 1; i < tokens.length; i++) {
    const context = tokens.slice(i - n + 1, i).join(' ');
    const next = tokens[i];
    if (!counts.has(context)) counts.set(context, new Map());
    const row = counts.get(context);
    row.set(next, (row.get(next) || 0) + 1);
  }

  return { n, vocab, counts, tokens };
}

/**
 * The distribution over the next token, given a context.
 * Returns entries sorted by probability, plus the total count observed.
 */
export function nextDistribution(model, contextTokens, { temperature = 1 } = {}) {
  const ctx = contextTokens.slice(model.n - 1 ? -(model.n - 1) : 0).join(' ');
  const row = model.counts.get(ctx);

  if (!row || row.size === 0) {
    return { context: ctx, seen: 0, entries: [] };
  }

  let total = 0;
  for (const c of row.values()) total += c;

  // Temperature reshapes the distribution. Applying it to log-probabilities is
  // exactly what a real model does to its logits — see chapter 15.
  const t = Math.max(0.01, temperature);
  const scaled = [...row.entries()].map(([token, count]) => ({
    token,
    count,
    weight: Math.exp(Math.log(count / total) / t),
  }));

  let z = 0;
  for (const e of scaled) z += e.weight;

  return {
    context: ctx,
    seen: total,
    entries: scaled
      .map((e) => ({ token: e.token, count: e.count, p: e.weight / z, raw: e.count / total }))
      .sort((a, b) => b.p - a.p),
  };
}

/** Draw one token from a distribution. */
export function sample(entries, rand = Math.random) {
  const r = rand();
  let acc = 0;
  for (const e of entries) {
    acc += e.p;
    if (r <= acc) return e.token;
  }
  return entries.length ? entries[entries.length - 1].token : null;
}

/**
 * Generate text by repeatedly sampling. Returns the tokens produced and the
 * step at which it ran out of known context (if it did).
 */
export function generate(model, startTokens, { length = 24, temperature = 1, rand = Math.random } = {}) {
  const out = [...startTokens];
  let deadEnd = -1;

  for (let i = 0; i < length; i++) {
    const dist = nextDistribution(model, out, { temperature });
    if (!dist.entries.length) { deadEnd = i; break; }
    out.push(sample(dist.entries, rand));
  }

  return { tokens: out, generated: out.slice(startTokens.length), deadEnd };
}

/**
 * Perplexity on a held-out string: exp(average negative log-likelihood).
 * Reads as "how many options was the model effectively choosing between?"
 */
export function perplexity(model, text) {
  const tokens = tokenize(text);
  let logSum = 0;
  let counted = 0;
  let unseen = 0;

  for (let i = model.n - 1; i < tokens.length; i++) {
    const dist = nextDistribution(model, tokens.slice(0, i));
    const hit = dist.entries.find((e) => e.token === tokens[i]);
    if (!hit) { unseen++; continue; }
    logSum += -Math.log(hit.raw);
    counted++;
  }

  return {
    perplexity: counted ? Math.exp(logSum / counted) : Infinity,
    counted,
    unseen,
  };
}

/** Softmax over raw scores — the standard way to turn logits into probabilities. */
export function softmax(scores, temperature = 1) {
  const t = Math.max(1e-6, temperature);
  const scaled = scores.map((s) => s / t);
  const max = Math.max(...scaled);          // subtract the max for stability
  const exps = scaled.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}
