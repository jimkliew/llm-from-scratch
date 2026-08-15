/* ---------------------------------------------------------------------------
   Word embeddings, actually derived from text.

   Nothing here is hand-placed. The pipeline is the classic count-based one,
   which is genuinely how the first useful embeddings were made and is much
   easier to see through than a trained neural model:

     1. count which words appear near which other words
     2. reweight with PPMI, so "the" stops dominating everything
     3. reduce to a few dimensions with PCA

   The result has real structure — plurals sit in one direction, animals cluster
   together — and none of it was specified. It fell out of counting.

   PCA here is power iteration with deflation: about forty lines, no linear
   algebra library, and enough for the two components a plot needs.
   --------------------------------------------------------------------------- */

/** A corpus with deliberate, visible regularities to discover. */
export const CORPUS = `
the cat sat on the mat . the cats sat on the mats .
the dog sat on the rug . the dogs sat on the rugs .
a cat drinks milk . a dog drinks water . cats drink milk . dogs drink water .
the king ruled the land . the queen ruled the land .
the king wore a crown . the queen wore a crown .
a man walked to the city . a woman walked to the city .
the man ate bread . the woman ate bread . men ate bread . women ate bread .
the boy ran to the park . the girl ran to the park .
the boy ate bread . the girl ate bread .
boys ran fast . girls ran fast .
the car drove down the road . the cars drove down the roads .
the truck drove down the road . the trucks drove down the roads .
a car needs fuel . a truck needs fuel .
the bird flew over the tree . the birds flew over the trees .
the fish swam in the river . the fish swam in the sea .
cats and dogs are animals . birds and fish are animals .
cars and trucks are vehicles .
men and women are people . boys and girls are people .
kings and queens rule people .
`;

const STOP = new Set(['the', 'a', 'to', 'on', 'in', 'and', 'are', 'of', '.']);

/* --- counting -------------------------------------------------------------- */

export function tokenize(corpus) {
  return corpus.toLowerCase().split(/\s+/).filter(Boolean);
}

/**
 * Co-occurrence counts within a symmetric window.
 * @returns {{vocab: string[], counts: Float64Array, index: Map<string,number>}}
 */
export function cooccurrence(corpus, { window = 3, minCount = 2 } = {}) {
  const tokens = tokenize(corpus);

  const freq = new Map();
  for (const t of tokens) freq.set(t, (freq.get(t) || 0) + 1);

  const vocab = [...freq.entries()]
    .filter(([w, n]) => n >= minCount && !STOP.has(w))
    .map(([w]) => w)
    .sort();
  const index = new Map(vocab.map((w, i) => [w, i]));
  const V = vocab.length;
  const counts = new Float64Array(V * V);

  for (let i = 0; i < tokens.length; i++) {
    const a = index.get(tokens[i]);
    if (a === undefined) continue;
    for (let d = 1; d <= window; d++) {
      const j = i + d;
      if (j >= tokens.length) break;
      const b = index.get(tokens[j]);
      if (b === undefined) continue;
      counts[a * V + b] += 1;
      counts[b * V + a] += 1;
    }
  }

  return { vocab, counts, index };
}

/**
 * Positive pointwise mutual information.
 *
 * Raw counts are dominated by whichever words are simply common. PMI asks a
 * better question: do these two words co-occur *more than chance would
 * predict*? Negative values (co-occur less than chance) are unreliable on small
 * corpora, so they're clipped to zero — the "positive" in PPMI.
 */
export function ppmi(counts, V) {
  const out = new Float64Array(V * V);
  let total = 0;
  const rowSum = new Float64Array(V);

  for (let i = 0; i < V; i++) {
    for (let j = 0; j < V; j++) {
      const c = counts[i * V + j];
      rowSum[i] += c;
      total += c;
    }
  }
  if (total === 0) return out;

  for (let i = 0; i < V; i++) {
    for (let j = 0; j < V; j++) {
      const c = counts[i * V + j];
      if (c === 0) continue;
      const pmi = Math.log((c * total) / (rowSum[i] * rowSum[j]));
      out[i * V + j] = pmi > 0 ? pmi : 0;
    }
  }
  return out;
}

/* --- dimensionality reduction ------------------------------------------------ */

function matVec(M, v, n) {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s = 0;
    for (let j = 0; j < n; j++) s += M[i * n + j] * v[j];
    out[i] = s;
  }
  return out;
}

function normalise(v) {
  let m = 0;
  for (const x of v) m += x * x;
  m = Math.sqrt(m) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= m;
  return v;
}

/**
 * Top-k eigenvectors of a symmetric matrix, by power iteration with deflation.
 *
 * Repeatedly multiplying a random vector by M amplifies whichever direction M
 * stretches most, so the vector converges to the leading eigenvector. Subtract
 * that direction out and repeat for the next one.
 */
export function topEigenvectors(M, n, k = 2, iters = 220) {
  const vecs = [];
  const work = Float64Array.from(M);

  for (let c = 0; c < k; c++) {
    // Deterministic start, so the plot is identical on every visit.
    let v = new Float64Array(n);
    for (let i = 0; i < n; i++) v[i] = Math.sin(i * (c + 1) * 1.7) + 0.3;
    normalise(v);

    for (let t = 0; t < iters; t++) {
      v = normalise(matVec(work, v, n));
    }

    // Rayleigh quotient gives the eigenvalue for this direction.
    const Mv = matVec(work, v, n);
    let lambda = 0;
    for (let i = 0; i < n; i++) lambda += v[i] * Mv[i];

    vecs.push({ vector: v, value: lambda });

    // Deflate: remove this component so the next pass finds the next one.
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) work[i * n + j] -= lambda * v[i] * v[j];
    }
  }
  return vecs;
}

/**
 * Build embeddings end to end.
 * @returns {{vocab, vectors: number[][], points: number[][]}}
 */
export function buildEmbeddings(corpus, { window = 3, dims = 8, minCount = 2 } = {}) {
  const { vocab, counts } = cooccurrence(corpus, { window, minCount });
  const V = vocab.length;
  const M = ppmi(counts, V);

  // Centre the rows before PCA, otherwise the first component just points at
  // the mean of the data rather than at its most variable direction.
  const mean = new Float64Array(V);
  for (let i = 0; i < V; i++) {
    for (let j = 0; j < V; j++) mean[j] += M[i * V + j] / V;
  }
  const C = new Float64Array(V * V);
  for (let i = 0; i < V; i++) {
    for (let j = 0; j < V; j++) C[i * V + j] = M[i * V + j] - mean[j];
  }

  // Covariance of the centred rows, then its leading eigenvectors.
  const cov = new Float64Array(V * V);
  for (let a = 0; a < V; a++) {
    for (let b = a; b < V; b++) {
      let s = 0;
      for (let i = 0; i < V; i++) s += C[i * V + a] * C[i * V + b];
      cov[a * V + b] = s / V;
      cov[b * V + a] = cov[a * V + b];
    }
  }

  const comps = topEigenvectors(cov, V, Math.max(2, Math.min(dims, V)));

  const vectors = [];
  for (let i = 0; i < V; i++) {
    const row = [];
    for (const { vector } of comps) {
      let s = 0;
      for (let j = 0; j < V; j++) s += C[i * V + j] * vector[j];
      row.push(s);
    }
    vectors.push(row);
  }

  return {
    vocab,
    vectors,
    points: vectors.map((v) => [v[0], v[1]]),
  };
}

/* --- using them --------------------------------------------------------------- */

export function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
}

/** The n words closest in direction to a given vector. */
export function nearest(target, { vocab, vectors }, { exclude = [], n = 5 } = {}) {
  const skip = new Set(exclude);
  return vocab
    .map((w, i) => ({ word: w, score: cosine(target, vectors[i]) }))
    .filter((r) => !skip.has(r.word) && Number.isFinite(r.score))
    .sort((a, b) => b.score - a.score)
    .slice(0, n);
}

/** a is to b as c is to ___ — the classic vector-arithmetic analogy. */
export function analogy(a, b, c, emb) {
  const { vocab, vectors } = emb;
  const ia = vocab.indexOf(a);
  const ib = vocab.indexOf(b);
  const ic = vocab.indexOf(c);
  if (ia < 0 || ib < 0 || ic < 0) return null;

  const target = vectors[ib].map((v, i) => v - vectors[ia][i] + vectors[ic][i]);
  return { target, results: nearest(target, emb, { exclude: [a, b, c], n: 5 }) };
}
