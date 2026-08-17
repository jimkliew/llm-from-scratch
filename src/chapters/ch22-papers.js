/* Chapter 22 — Papers and further reading.

   Every source cited anywhere in the course, in one filterable list, plus an
   honest reading path for someone who wants to go further.

   The list is built from data rather than prose so it can be filtered and
   counted, and so a paper cited in three chapters appears once with all three
   noted.
*/

import { chapterShell, mount, figure, finalize } from '../core/chapter.js';
import { segmented } from '../core/controls.js';
import { el } from '../core/dom.js';

const SLUG = 'papers';

/*
 * The full bibliography.
 *
 * `era` drives the filter; `where` records which chapters cite it, so a reader
 * can jump back to the context. `note` is why it matters — a bare citation
 * list is much less useful than one that tells you whether to read the thing.
 */
const PAPERS = [
  /* --- foundations --------------------------------------------------------- */
  {
    year: 1943, era: 'foundations', where: ['neuron'],
    title: 'A Logical Calculus of the Ideas Immanent in Nervous Activity',
    who: 'Warren McCulloch & Walter Pitts',
    url: 'https://link.springer.com/article/10.1007/BF02478259',
    note: 'The first mathematical neuron. No learning yet — but the unit is here.',
  },
  {
    year: 1958, era: 'foundations', where: ['xor'],
    title: 'The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain',
    who: 'Frank Rosenblatt',
    url: 'https://psycnet.apa.org/doi/10.1037/h0042519',
    note: 'The machine that learned from examples. Where the field starts.',
  },
  {
    year: 1962, era: 'foundations', where: ['xor'],
    title: 'On Convergence Proofs for Perceptrons',
    who: 'Albert Novikoff',
    url: 'https://cs.uwaterloo.ca/~y328yu/classics/novikoff.pdf',
    note: 'The perceptron rule provably converges — when a solution exists. That caveat is the whole of chapter 4.',
  },
  {
    year: 1969, era: 'foundations', where: ['xor'],
    title: 'Perceptrons: An Introduction to Computational Geometry',
    who: 'Marvin Minsky & Seymour Papert',
    url: 'https://mitpress.mit.edu/9780262534772/perceptrons/',
    note: 'The book that stopped the field. Read what it actually claims, not the myth.',
  },
  {
    year: 1970, era: 'foundations', where: ['backprop'],
    title: 'The representation of the cumulative rounding error of an algorithm as a Taylor expansion',
    who: 'Seppo Linnainmaa',
    url: 'https://people.idsia.ch/~juergen/linnainmaa1970thesis.html',
    note: 'Reverse-mode automatic differentiation, in a numerical-analysis thesis. Backprop, before anyone connected it to networks.',
  },
  {
    year: 1974, era: 'foundations', where: ['xor', 'backprop'],
    title: 'Beyond Regression: New Tools for Prediction and Analysis in the Behavioral Sciences',
    who: 'Paul Werbos',
    url: 'https://www.researchgate.net/publication/35657389',
    note: 'Backpropagation for neural networks, twelve years before anyone noticed.',
  },
  {
    year: 1986, era: 'foundations', where: ['xor', 'backprop'],
    title: 'Learning representations by back-propagating errors',
    who: 'David Rumelhart, Geoffrey Hinton & Ronald Williams',
    url: 'https://www.nature.com/articles/323533a0',
    note: 'The paper that made the field pay attention. Arguably the most consequential four pages in machine learning.',
  },
  {
    year: 1989, era: 'foundations', where: ['neuron'],
    title: 'Approximation by Superpositions of a Sigmoidal Function',
    who: 'George Cybenko',
    url: 'https://link.springer.com/article/10.1007/BF02551274',
    note: 'Universal approximation, for sigmoidal units. Says nothing about how many units, or whether you can find them.',
  },
  {
    year: 1991, era: 'foundations', where: ['neuron', 'backprop'],
    title: 'Untersuchungen zu dynamischen neuronalen Netzen',
    who: 'Sepp Hochreiter',
    url: 'https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf',
    note: 'The vanishing gradient problem, identified. The reason deep networks did not work for twenty years.',
  },
  {
    year: 1994, era: 'foundations', where: ['backprop'],
    title: 'Learning Long-Term Dependencies with Gradient Descent is Difficult',
    who: 'Yoshua Bengio, Patrice Simard & Paolo Frasconi',
    url: 'https://ieeexplore.ieee.org/document/279181',
    note: 'Hochreiter\'s result in English, with the analysis. The standard citation.',
  },
  {
    year: 2010, era: 'foundations', where: ['network'],
    title: 'Understanding the difficulty of training deep feedforward neural networks',
    who: 'Xavier Glorot & Yoshua Bengio',
    url: 'https://proceedings.mlr.press/v9/glorot10a.html',
    note: 'Why initialisation scale decides whether training starts at all.',
  },
  {
    year: 2011, era: 'foundations', where: ['neuron'],
    title: 'Deep Sparse Rectifier Neural Networks',
    who: 'Xavier Glorot, Antoine Bordes & Yoshua Bengio',
    url: 'https://proceedings.mlr.press/v15/glorot11a.html',
    note: 'ReLU: the ugly activation that beat the elegant ones.',
  },
  {
    year: 2014, era: 'foundations', where: ['network'],
    title: 'On the Number of Linear Regions of Deep Neural Networks',
    who: 'Guido Montúfar, Razvan Pascanu, Kyunghyun Cho & Yoshua Bengio',
    url: 'https://arxiv.org/abs/1402.1869',
    note: 'Depth buys expressiveness exponentially; width buys it linearly.',
  },
  {
    year: 2015, era: 'foundations', where: ['network', 'train'],
    title: 'Delving Deep into Rectifiers',
    who: 'Kaiming He, Xiangyu Zhang, Shaoqing Ren & Jian Sun',
    url: 'https://arxiv.org/abs/1502.01852',
    note: 'He initialisation — the variance rule this course uses.',
  },
  {
    year: 2014, era: 'foundations', where: ['gradient-descent', 'train'],
    title: 'Adam: A Method for Stochastic Optimization',
    who: 'Diederik Kingma & Jimmy Ba',
    url: 'https://arxiv.org/abs/1412.6980',
    note: 'The optimiser almost everything is trained with, including chapter 15.',
  },
  {
    year: 2016, era: 'foundations', where: ['neuron', 'block'],
    title: 'Gaussian Error Linear Units (GELUs)',
    who: 'Dan Hendrycks & Kevin Gimpel',
    url: 'https://arxiv.org/abs/1606.08415',
    note: 'The smooth ReLU used in most production transformers.',
  },

  /* --- language ------------------------------------------------------------- */
  {
    year: 1948, era: 'language', where: ['language-model'],
    title: 'A Mathematical Theory of Communication',
    who: 'Claude Shannon',
    url: 'https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf',
    note: 'Entropy, and the idea that prediction and compression are the same problem. The floor in chapter 17 is this.',
  },
  {
    year: 1951, era: 'language', where: ['language-model'],
    title: 'Prediction and Entropy of Printed English',
    who: 'Claude Shannon',
    url: 'https://doi.org/10.1002/j.1538-7305.1951.tb01366.x',
    note: 'People guessing the next letter, to estimate the entropy of English at 0.6–1.3 bits per character.',
  },
  {
    year: 2003, era: 'language', where: ['language-model', 'embeddings'],
    title: 'A Neural Probabilistic Language Model',
    who: 'Yoshua Bengio, Réjean Ducharme, Pascal Vincent & Christian Jauvin',
    url: 'https://www.jmlr.org/papers/v3/bengio03a.html',
    note: 'Learned word vectors and a neural language model, a decade early.',
  },
  {
    year: 2013, era: 'language', where: ['embeddings'],
    title: 'Efficient Estimation of Word Representations in Vector Space (word2vec)',
    who: 'Tomas Mikolov, Kai Chen, Greg Corrado & Jeffrey Dean',
    url: 'https://arxiv.org/abs/1301.3781',
    note: 'The architectures. Made embeddings cheap enough for everyone.',
  },
  {
    year: 2013, era: 'language', where: ['embeddings'],
    title: 'Distributed Representations of Words and Phrases and their Compositionality',
    who: 'Mikolov, Sutskever, Chen, Corrado & Dean',
    url: 'https://arxiv.org/abs/1310.4546',
    note: 'Negative sampling, and the king − man + woman analogies.',
  },
  {
    year: 2014, era: 'language', where: ['embeddings'],
    title: 'Neural Word Embedding as Implicit Matrix Factorization',
    who: 'Omer Levy & Yoav Goldberg',
    url: 'https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization',
    note: 'Why counting and predicting converge on the same answer. Deeply satisfying.',
  },
  {
    year: 2016, era: 'language', where: ['tokenization'],
    title: 'Neural Machine Translation of Rare Words with Subword Units (BPE)',
    who: 'Rico Sennrich, Barry Haddow & Alexandra Birch',
    url: 'https://arxiv.org/abs/1508.07909',
    note: 'Byte-pair encoding, borrowed from compression. Still how nearly every model tokenizes.',
  },

  /* --- the transformer ------------------------------------------------------ */
  {
    year: 2014, era: 'transformer', where: ['attention'],
    title: 'Neural Machine Translation by Jointly Learning to Align and Translate',
    who: 'Dzmitry Bahdanau, Kyunghyun Cho & Yoshua Bengio',
    url: 'https://arxiv.org/abs/1409.0473',
    note: 'Attention arrives in NLP, as a fix for the fixed-length bottleneck.',
  },
  {
    year: 2015, era: 'transformer', where: ['block'],
    title: 'Deep Residual Learning for Image Recognition',
    who: 'Kaiming He, Xiangyu Zhang, Shaoqing Ren & Jian Sun',
    url: 'https://arxiv.org/abs/1512.03385',
    note: 'Residual connections. Not an NLP paper, and yet without it there is no deep transformer.',
  },
  {
    year: 2016, era: 'transformer', where: ['block'],
    title: 'Layer Normalization',
    who: 'Jimmy Ba, Jamie Kiros & Geoffrey Hinton',
    url: 'https://arxiv.org/abs/1607.06450',
    note: 'Normalising across features rather than the batch — what makes variable-length sequences workable.',
  },
  {
    year: 2017, era: 'transformer', where: ['attention', 'multi-head', 'block', 'train'],
    title: 'Attention Is All You Need',
    who: 'Ashish Vaswani et al.',
    url: 'https://arxiv.org/abs/1706.03762',
    note: 'The architecture. If you read one paper from this list, read this one — it is unusually clear.',
  },
  {
    year: 2018, era: 'transformer', where: ['language-model'],
    title: 'Improving Language Understanding by Generative Pre-Training (GPT)',
    who: 'Alec Radford, Karthik Narasimhan, Tim Salimans & Ilya Sutskever',
    url: 'https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf',
    note: 'Decoder-only, pretrain then fine-tune. The template everything follows.',
  },
  {
    year: 2019, era: 'transformer', where: ['block'],
    title: 'Root Mean Square Layer Normalization',
    who: 'Biao Zhang & Rico Sennrich',
    url: 'https://arxiv.org/abs/1910.07467',
    note: 'LayerNorm minus the mean subtraction. Cheaper, and works as well — chapter 15 uses it.',
  },
  {
    year: 2020, era: 'transformer', where: ['block'],
    title: 'On Layer Normalization in the Transformer Architecture',
    who: 'Ruibin Xiong et al.',
    url: 'https://arxiv.org/abs/2002.04745',
    note: 'Why pre-norm trains stably and post-norm needs a warmup schedule.',
  },
  {
    year: 2021, era: 'transformer', where: ['position'],
    title: 'RoFormer: Enhanced Transformer with Rotary Position Embedding',
    who: 'Jianlin Su et al.',
    url: 'https://arxiv.org/abs/2104.09864',
    note: 'RoPE. Position as rotation, so attention sees relative distance for free.',
  },
  {
    year: 2019, era: 'transformer', where: ['sampling'],
    title: 'The Curious Case of Neural Text Degeneration',
    who: 'Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes & Yejin Choi',
    url: 'https://arxiv.org/abs/1904.09751',
    note: 'Why maximising probability produces terrible text, and where nucleus sampling came from.',
  },
  {
    year: 2021, era: 'transformer', where: ['block'],
    title: 'Transformer Feed-Forward Layers Are Key-Value Memories',
    who: 'Mor Geva, Roei Schuster, Jonathan Berant & Omer Levy',
    url: 'https://arxiv.org/abs/2012.14913',
    note: 'Evidence for what the two-thirds of the parameters in the FFN are actually doing.',
  },

  /* --- scale and alignment --------------------------------------------------- */
  {
    year: 2020, era: 'assistant', where: ['scaling'],
    title: 'Scaling Laws for Neural Language Models',
    who: 'Jared Kaplan, Sam McCandlish et al.',
    url: 'https://arxiv.org/abs/2001.08361',
    note: 'Loss is a power law in scale. The result that made the industry investable.',
  },
  {
    year: 2020, era: 'assistant', where: ['scaling'],
    title: 'Language Models are Few-Shot Learners (GPT-3)',
    who: 'Tom Brown et al.',
    url: 'https://arxiv.org/abs/2005.14165',
    note: '175 billion parameters, and in-context learning as an unplanned side effect.',
  },
  {
    year: 2021, era: 'assistant', where: ['alignment'],
    title: 'Finetuned Language Models Are Zero-Shot Learners (FLAN)',
    who: 'Jason Wei et al.',
    url: 'https://arxiv.org/abs/2109.01652',
    note: 'Instruction tuning generalises to instructions never seen in training.',
  },
  {
    year: 2017, era: 'assistant', where: ['alignment'],
    title: 'Deep Reinforcement Learning from Human Preferences',
    who: 'Paul Christiano et al.',
    url: 'https://arxiv.org/abs/1706.03741',
    note: 'RLHF, before language models. Learning a reward from comparisons.',
  },
  {
    year: 2022, era: 'assistant', where: ['alignment'],
    title: 'Training language models to follow instructions with human feedback (InstructGPT)',
    who: 'Long Ouyang, Jeff Wu et al.',
    url: 'https://arxiv.org/abs/2203.02155',
    note: 'The direct ancestor of ChatGPT. A 1.3B model preferred over 175B.',
  },
  {
    year: 2022, era: 'assistant', where: ['alignment'],
    title: 'Constitutional AI: Harmlessness from AI Feedback',
    who: 'Yuntao Bai, Saurav Kadavath et al.',
    url: 'https://arxiv.org/abs/2212.08073',
    note: 'Written principles in place of collected labels.',
  },
  {
    year: 2022, era: 'assistant', where: ['scaling'],
    title: 'Training Compute-Optimal Large Language Models (Chinchilla)',
    who: 'Jordan Hoffmann, Sebastian Borgeaud et al.',
    url: 'https://arxiv.org/abs/2203.15556',
    note: 'Everyone had been building models too big and feeding them too little.',
  },
  {
    year: 2022, era: 'assistant', where: ['scaling'],
    title: 'Emergent Abilities of Large Language Models',
    who: 'Jason Wei et al.',
    url: 'https://arxiv.org/abs/2206.07682',
    note: 'The emergence claim. Read alongside the rebuttal below, not instead of it.',
  },
  {
    year: 2023, era: 'assistant', where: ['scaling'],
    title: 'Are Emergent Abilities of Large Language Models a Mirage?',
    who: 'Rylan Schaeffer, Brando Miranda & Sanmi Koyejo',
    url: 'https://arxiv.org/abs/2304.15004',
    note: 'Much of the cliff is the metric. A model lesson in reading graphs carefully.',
  },
  {
    year: 2023, era: 'assistant', where: ['alignment'],
    title: 'Direct Preference Optimization',
    who: 'Rafael Rafailov, Archit Sharma et al.',
    url: 'https://arxiv.org/abs/2305.18290',
    note: 'The RLHF objective has a closed form. The reward model was never needed.',
  },
  {
    year: 2023, era: 'assistant', where: ['alignment'],
    title: 'Towards Understanding Sycophancy in Language Models',
    who: 'Mrinank Sharma et al.',
    url: 'https://arxiv.org/abs/2310.13548',
    note: 'Measuring what preference training actually rewards. Uncomfortable and useful.',
  },

  /* --- inference and the harness --------------------------------------------- */
  {
    year: 2019, era: 'harness', where: ['inference'],
    title: 'Fast Transformer Decoding: One Write-Head is All You Need',
    who: 'Noam Shazeer',
    url: 'https://arxiv.org/abs/1911.02150',
    note: 'Multi-query attention. Four years early, and now everywhere.',
  },
  {
    year: 2022, era: 'harness', where: ['inference'],
    title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
    who: 'Tri Dao et al.',
    url: 'https://arxiv.org/abs/2205.14135',
    note: 'Same maths, restructured around the memory hierarchy. Exact, and much faster.',
  },
  {
    year: 2022, era: 'harness', where: ['inference'],
    title: 'Efficiently Scaling Transformer Inference',
    who: 'Reiner Pope et al.',
    url: 'https://arxiv.org/abs/2211.05102',
    note: 'The systems analysis behind modern serving. Where the roofline argument comes from.',
  },
  {
    year: 2023, era: 'harness', where: ['inference'],
    title: 'Fast Inference from Transformers via Speculative Decoding',
    who: 'Yaniv Leviathan, Matan Kalman & Yossi Matias',
    url: 'https://arxiv.org/abs/2211.17192',
    note: '2–3× faster, with provably identical output. A genuinely free lunch.',
  },
  {
    year: 2023, era: 'harness', where: ['inference'],
    title: 'GQA: Training Generalized Multi-Query Transformer Models',
    who: 'Joshua Ainslie et al.',
    url: 'https://arxiv.org/abs/2305.13245',
    note: 'The cache reduction that made long context affordable.',
  },
  {
    year: 2023, era: 'harness', where: ['inference'],
    title: 'Efficient Memory Management for LLM Serving with PagedAttention (vLLM)',
    who: 'Woosuk Kwon et al.',
    url: 'https://arxiv.org/abs/2309.06180',
    note: 'Operating-system paging, applied to the KV cache. Obvious in hindsight.',
  },
  {
    year: 2023, era: 'harness', where: ['inference', 'agent-loop'],
    title: 'Lost in the Middle: How Language Models Use Long Contexts',
    who: 'Nelson Liu et al.',
    url: 'https://arxiv.org/abs/2307.03172',
    note: 'A big context window is a capacity claim, not a guarantee of attention.',
  },
  {
    year: 2022, era: 'harness', where: ['protocol', 'agent-loop'],
    title: 'ReAct: Synergizing Reasoning and Acting in Language Models',
    who: 'Shunyu Yao et al.',
    url: 'https://arxiv.org/abs/2210.03629',
    note: 'Interleave thinking and acting. The pattern every agent loop implements.',
  },
  {
    year: 2023, era: 'harness', where: ['protocol'],
    title: 'Toolformer: Language Models Can Teach Themselves to Use Tools',
    who: 'Timo Schick et al.',
    url: 'https://arxiv.org/abs/2302.04761',
    note: 'Learning when to call an API, without hand-labelled data.',
  },
  {
    year: 2023, era: 'harness', where: ['agent-loop'],
    title: 'Reflexion: Language Agents with Verbal Reinforcement Learning',
    who: 'Noah Shinn et al.',
    url: 'https://arxiv.org/abs/2303.11366',
    note: 'Agents that read their own failure output and try differently.',
  },
  {
    year: 2023, era: 'harness', where: ['agent-loop'],
    title: 'SWE-bench: Can Language Models Resolve Real-World GitHub Issues?',
    who: 'Carlos Jimenez et al.',
    url: 'https://arxiv.org/abs/2310.06770',
    note: 'The benchmark that made coding agents measurable, and honest about how hard it is.',
  },
  {
    year: 2024, era: 'harness', where: ['agent-loop'],
    title: 'Model Context Protocol',
    who: 'Anthropic',
    url: 'https://modelcontextprotocol.io/',
    note: 'An open standard for exposing tools to any agent. Not a paper — a specification.',
  },
  {
    year: 2025, era: 'harness', where: ['agent-loop'],
    title: 'Building Effective Agents',
    who: 'Anthropic',
    url: 'https://www.anthropic.com/engineering/building-effective-agents',
    note: 'When a loop is the right answer, and when a plain workflow is better. Unusually practical.',
  },
];

const ERAS = [
  { value: 'all', label: 'everything' },
  { value: 'foundations', label: 'I · foundations' },
  { value: 'language', label: 'II · language' },
  { value: 'transformer', label: 'III · transformer' },
  { value: 'assistant', label: 'IV · assistant' },
  { value: 'harness', label: 'V · harness' },
];

const PATHS = [
  {
    title: 'If you read only five',
    note: 'The shortest path to understanding how a modern model works.',
    items: [
      'Rumelhart, Hinton & Williams 1986 — backpropagation',
      'Vaswani et al. 2017 — the transformer',
      'Kaplan et al. 2020 — scaling laws',
      'Ouyang et al. 2022 — InstructGPT',
      'Yao et al. 2022 — ReAct',
    ],
  },
  {
    title: 'If you want the history',
    note: 'How the field got stuck, and how it got unstuck.',
    items: [
      'Rosenblatt 1958 — the perceptron',
      'Minsky & Papert 1969 — what it cannot do',
      'Werbos 1974 — the answer, unnoticed',
      'Hochreiter 1991 — why depth still failed',
      'Glorot, Bordes & Bengio 2011 — ReLU, and depth finally working',
    ],
  },
  {
    title: 'If you are building systems',
    note: 'The engineering, rather than the science.',
    items: [
      'Pope et al. 2022 — scaling inference',
      'Dao et al. 2022 — FlashAttention',
      'Kwon et al. 2023 — PagedAttention / vLLM',
      'Ainslie et al. 2023 — grouped-query attention',
      'Anthropic 2025 — Building Effective Agents',
    ],
  },
  {
    title: 'If you want to be usefully sceptical',
    note: 'The papers that complicate the story the other papers tell.',
    items: [
      'Schaeffer, Miranda & Koyejo 2023 — emergence may be the metric',
      'Liu et al. 2023 — lost in the middle',
      'Sharma et al. 2023 — sycophancy from preference training',
      'Levy & Goldberg 2014 — the neural result was a matrix factorisation',
      'Minsky & Papert 1969 — still the best worked example of proving a limit',
    ],
  },
];

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Every source cited anywhere in this course, in one place. Sorted by year,
    filterable by part, and annotated — because a bare citation list does not
    tell you whether a paper is worth your evening.</p>

    <p>Almost all of these are freely available. Several are unusually
    well-written; <em>Attention Is All You Need</em> in particular repays being
    read directly rather than through summaries.</p>

    <div data-mount="list"></div>

    <h2>Where to go next</h2>

    <p>Four routes onward, depending on what you want.</p>

    <div data-mount="paths"></div>

    <h2>Beyond papers</h2>

    <ul>
      <li><strong>Andrej Karpathy's "Neural Networks: Zero to Hero"</strong> —
      builds micrograd and then a GPT, in video, from scratch. The closest thing
      to this course in another medium, and excellent.
      <a href="https://karpathy.ai/zero-to-hero.html" target="_blank" rel="noopener noreferrer">karpathy.ai/zero-to-hero ↗</a></li>
      <li><strong>The Illustrated Transformer</strong>, Jay Alammar — the diagrams
      most people learned attention from.
      <a href="https://jalammar.github.io/illustrated-transformer/" target="_blank" rel="noopener noreferrer">jalammar.github.io ↗</a></li>
      <li><strong>The Annotated Transformer</strong>, Harvard NLP — the 2017 paper
      with running PyTorch beside every equation.
      <a href="https://nlp.seas.harvard.edu/annotated-transformer/" target="_blank" rel="noopener noreferrer">nlp.seas.harvard.edu ↗</a></li>
      <li><strong>Distill.pub</strong> — no longer publishing, but the archive
      remains the high-water mark for explaining machine learning visually.
      <a href="https://distill.pub/" target="_blank" rel="noopener noreferrer">distill.pub ↗</a></li>
      <li><strong>Transformer Circuits</strong>, Anthropic — mechanistic
      interpretability: what individual components actually compute.
      <a href="https://transformer-circuits.pub/" target="_blank" rel="noopener noreferrer">transformer-circuits.pub ↗</a></li>
      <li><strong>The Model Context Protocol docs</strong> — if you want to build
      agent tooling.
      <a href="https://modelcontextprotocol.io/" target="_blank" rel="noopener noreferrer">modelcontextprotocol.io ↗</a></li>
    </ul>

    <div class="note">
      <span class="note-title">One habit worth forming</span>
      <p>When you read a paper claiming an improvement, look first for what it
      does <em>not</em> claim. Which baselines were tuned as carefully as the new
      method? What was the metric, and would a different one flatten the effect?
      Was the test set plausibly in the training data?</p>
      <p>Chapter 17's emergence debate is the clean worked example: two competent
      groups, the same runs, opposite headlines, and the difference was the
      y-axis. That is not a scandal — it is normal science, and reading for it is
      the difference between following the field and being carried along by
      it.</p>
    </div>

    <div data-mount="done"></div>
  `);

  host.append(article);

  /* --- the list ------------------------------------------------------------- */

  const listFig = figure({
    title: `All ${PAPERS.length} sources`,
    hint: 'filter by part',
    caption:
      'Chapters that cite each source are listed on the right. Papers cited in several ' +
      'chapters appear once.',
    alt:
      `A filterable list of all ${PAPERS.length} sources cited in the course, sorted by year ` +
      'from 1943 to 2025. Each entry gives the year, title, authors, a one-line note on why ' +
      'it matters, a link to the paper, and which chapters cite it. A control filters the ' +
      'list to a single part of the course.',
  });
  mount(article, 'list', listFig);

  const listBody = listFig.querySelector('.fig-body');
  const listHost = el('div', { class: 'paperlist' });
  const count = el('div', { class: 'fig-hint', style: 'margin-bottom:.6rem' });

  const paint = (era) => {
    const shown = (era === 'all' ? PAPERS : PAPERS.filter((p) => p.era === era))
      .slice()
      .sort((a, b) => a.year - b.year || a.title.localeCompare(b.title));

    count.textContent = `${shown.length} source${shown.length === 1 ? '' : 's'}`
      + (era === 'all' ? ', 1943 to 2025' : '');

    listHost.replaceChildren(...shown.map((p) => el('div', { class: 'paper-row' },
      el('span', { class: 'paper-year' }, String(p.year)),
      el('div', { class: 'paper-main' },
        el('a', {
          class: 'paper-title', href: p.url, target: '_blank', rel: 'noopener noreferrer',
        }, p.title),
        el('div', { class: 'paper-who' }, p.who),
        el('div', { class: 'paper-note' }, p.note)),
      el('div', { class: 'paper-where' },
        ...p.where.map((w) => el('a', { class: 'paper-chip', href: `#/${w}` }, w))))));
  };
  paint('all');

  listBody.append(
    el('div', { class: 'control-row' },
      segmented({ label: 'part', value: 'all', options: ERAS, onChange: paint }).node),
    count,
    listHost,
  );

  /* --- reading paths --------------------------------------------------------- */

  const pathFig = figure({
    title: 'Four reading paths',
    caption: 'Pick the one that matches what you are trying to do. None of them is long.',
    alt:
      'Four curated reading lists: a five-paper minimum path to understanding modern models, ' +
      'a historical path from the perceptron to ReLU, a systems-engineering path on inference ' +
      'and serving, and a sceptical path of papers that complicate the standard narrative.',
  });
  mount(article, 'paths', pathFig);

  pathFig.querySelector('.fig-body').append(
    el('div', { class: 'path-grid' }, ...PATHS.map((p) => el('div', { class: 'path-card' },
      el('h4', {}, p.title),
      el('p', { class: 'path-note' }, p.note),
      el('ol', {}, ...p.items.map((i) => el('li', {}, i)))))),
  );

  mount(article, 'done', el('div', { class: 'note' },
    el('span', { class: 'note-title' }, 'That is the whole course'),
    el('p', {},
      'You started with a single neuron: a weighted sum and a bend. You finished with '
      + 'an agent that reads a repository, finds a bug, and fixes it. Every step in between '
      + 'was something you ran yourself.'),
    el('p', {},
      'Nothing here required taking anything on faith, and nothing here is beyond you. '
      + 'The field is younger and more improvised than it looks from outside — most of what '
      + 'you have just learned was published in your lifetime, and the parts nobody '
      + 'understands are clearly marked.')));

  return finalize(article);
}
