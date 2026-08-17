/* ---------------------------------------------------------------------------
   The course map.

   One entry per tab. `ready: false` chapters appear in the navigation (so the
   shape of the whole course is visible from the first visit) but render a
   short placeholder instead of importing a module that doesn't exist yet.
   --------------------------------------------------------------------------- */

export const PARTS = [
  { id: 'start',       label: 'Start',       num: '' },
  { id: 'foundations', label: 'Foundations', num: 'I' },
  { id: 'language',    label: 'Language',    num: 'II' },
  { id: 'transformer', label: 'Transformer', num: 'III' },
  { id: 'assistant',   label: 'Assistant',   num: 'IV' },
  { id: 'harness',     label: 'Harness',     num: 'V' },
  { id: 'reference',   label: 'Reference',   num: '' },
];

export const CHAPTERS = [
  {
    slug: 'orientation',
    part: 'start',
    title: 'Orientation',
    nav: 'Orientation',
    blurb: 'The whole machine in one picture, and how to use this course.',
    ready: true,
    load: () => import('./ch01-orientation.js'),
  },

  /* --- I. Foundations --------------------------------------------------- */
  {
    slug: 'vectors',
    part: 'foundations',
    title: 'Numbers, vectors, and similarity',
    nav: 'Vectors',
    blurb: 'The dot product, discovered by dragging two arrows around.',
    ready: true,
    load: () => import('./ch02-vectors.js'),
  },
  {
    slug: 'neuron',
    part: 'foundations',
    title: 'The neuron',
    nav: 'Neuron',
    blurb: 'Weights, a bias, and a squash. The whole unit.',
    ready: true,
    load: () => import('./ch03-neuron.js'),
  },
  {
    slug: 'xor',
    part: 'foundations',
    title: 'The XOR problem',
    nav: 'XOR',
    blurb: 'The four-point puzzle that stopped the field for seventeen years.',
    ready: true,
    load: () => import('./ch04-xor.js'),
  },
  {
    slug: 'network',
    part: 'foundations',
    title: 'Networks and the forward pass',
    nav: 'Networks',
    blurb: 'Stack the neurons; watch a decision boundary bend.',
    ready: true,
    load: () => import('./ch05-network.js'),
  },
  {
    slug: 'gradient-descent',
    part: 'foundations',
    title: 'Loss and gradient descent',
    nav: 'Learning',
    blurb: 'Being wrong, measured — then walking downhill.',
    ready: true,
    load: () => import('./ch06-gradient-descent.js'),
  },
  {
    slug: 'backprop',
    part: 'foundations',
    title: 'Backpropagation',
    nav: 'Backprop',
    blurb: 'The chain rule, flowing backwards through the graph.',
    ready: true,
    load: () => import('./ch07-backprop.js'),
  },

  /* --- II. Language into numbers ---------------------------------------- */
  {
    slug: 'tokenization',
    part: 'language',
    title: 'Tokenization',
    nav: 'Tokens',
    blurb: 'Text becomes integers. Train a BPE tokenizer live.',
    ready: true,
    load: () => import('./ch08-tokenization.js'),
  },
  {
    slug: 'embeddings',
    part: 'language',
    title: 'Embeddings',
    nav: 'Embeddings',
    blurb: 'Meaning as geometry: direction, distance, analogy.',
    ready: true,
    load: () => import('./ch09-embeddings.js'),
  },
  {
    slug: 'language-model',
    part: 'language',
    title: 'Predicting the next token',
    nav: 'Next token',
    blurb: 'From counting n-grams to a neural language model.',
    ready: true,
    load: () => import('./ch10-language-model.js'),
  },

  /* --- III. The Transformer --------------------------------------------- */
  {
    slug: 'attention',
    part: 'transformer',
    title: 'Attention',
    nav: 'Attention',
    blurb: 'A soft dictionary lookup — and why it changed everything.',
    ready: true,
    load: () => import('./ch11-attention.js'),
  },
  {
    slug: 'multi-head',
    part: 'transformer',
    title: 'Multi-head attention and masking',
    nav: 'Heads & masks',
    blurb: 'Several lookups at once, and the mask that permits generation.',
    ready: true,
    load: () => import('./ch12-multi-head.js'),
  },
  {
    slug: 'position',
    part: 'transformer',
    title: 'Position',
    nav: 'Position',
    blurb: 'Attention is order-blind. Sinusoids and RoPE fix that.',
    ready: true,
    load: () => import('./ch13-position.js'),
  },
  {
    slug: 'block',
    part: 'transformer',
    title: 'The transformer block',
    nav: 'The block',
    blurb: 'Residuals, normalisation, and the feed-forward layer.',
    ready: true,
    load: () => import('./ch14-block.js'),
  },
  {
    slug: 'train',
    part: 'transformer',
    title: 'Train one yourself',
    nav: 'Train it',
    blurb: 'A real transformer, trained in your browser, in NumPy.',
    ready: true,
    load: () => import('./ch15-train.js'),
  },
  {
    slug: 'sampling',
    part: 'transformer',
    title: 'Sampling and decoding',
    nav: 'Sampling',
    blurb: 'Temperature, top-k, top-p — choosing what to say.',
    ready: true,
    load: () => import('./ch16-sampling.js'),
  },

  /* --- IV. From model to assistant -------------------------------------- */
  {
    slug: 'scaling',
    part: 'assistant',
    title: 'Scaling and pretraining',
    nav: 'Scaling',
    blurb: 'What actually happens when you make it bigger.',
    ready: true,
    load: () => import('./ch17-scaling.js'),
  },
  {
    slug: 'alignment',
    part: 'assistant',
    title: 'Instruction tuning and RLHF',
    nav: 'Alignment',
    blurb: 'Why a base model is not yet an assistant.',
    ready: true,
    load: () => import('./ch18-alignment.js'),
  },
  {
    slug: 'inference',
    part: 'assistant',
    title: 'Inference in the real world',
    nav: 'Inference',
    blurb: 'KV cache, context windows, latency, and what it costs.',
    ready: true,
    load: () => import('./ch19-inference.js'),
  },

  /* --- V. The harness ---------------------------------------------------- */
  {
    slug: 'protocol',
    part: 'harness',
    title: 'The message protocol',
    nav: 'Protocol',
    blurb: 'System, user, assistant, tool_use, tool_result — every frame.',
    ready: true,
    load: () => import('./ch20-protocol.js'),
  },
  {
    slug: 'agent-loop',
    part: 'harness',
    title: 'Tools and the agent loop',
    nav: 'Agent loop',
    blurb: 'Watch an agent read, search, and edit a real repository.',
    ready: true,
    load: () => import('./ch21-agent-loop.js'),
  },

  /* --- Reference --------------------------------------------------------- */
  {
    slug: 'papers',
    part: 'reference',
    title: 'Papers and further reading',
    nav: 'Papers',
    blurb: 'Every source cited in the course, in one list.',
    ready: true,
    load: () => import('./ch22-papers.js'),
  },
];

export const bySlug = Object.fromEntries(CHAPTERS.map((c) => [c.slug, c]));

export const DEFAULT_SLUG = CHAPTERS[0].slug;

export function chapterIndex(slug) {
  return CHAPTERS.findIndex((c) => c.slug === slug);
}

export function neighbours(slug) {
  const i = chapterIndex(slug);
  return {
    prev: i > 0 ? CHAPTERS[i - 1] : null,
    next: i >= 0 && i < CHAPTERS.length - 1 ? CHAPTERS[i + 1] : null,
  };
}
