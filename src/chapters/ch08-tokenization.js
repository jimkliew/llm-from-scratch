/* Chapter 7 — Tokenization.

   Where text becomes integers. Also where a surprising number of a model's
   famous failures come from. */

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { tokenStrip } from '../viz/tokenstrip.js';
import { trainBPE, encode, DEFAULT_CORPUS, display } from '../viz/bpe.js';
import { slider, actionButton } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'tokenization';

const CELL_BPE = `# Byte-pair encoding, complete. This is the real algorithm.
from collections import Counter

corpus = "low lower lowest slow slower slowest new newer newest"
words = [tuple(w) + ("</w>",) for w in corpus.split()]   # start from characters
                                                          # </w> marks a word ending

def merge_pair(word, a, b):
    """Replace every adjacent (a, b) in this word with the single symbol a+b."""
    out, i = [], 0
    while i < len(word):
        if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)

for step in range(8):
    # 1. count every adjacent pair, across every word
    pairs = Counter()
    for w in words:
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += 1
    if not pairs:
        break

    # 2. take the most common one
    (a, b), count = pairs.most_common(1)[0]
    print(f"merge {step+1}: {a!r} + {b!r}  (seen {count}x)  ->  {a+b!r}")

    # 3. rewrite every word using it, and go round again
    words = [merge_pair(w, a, b) for w in words]

print()
print("'lowest' is now:", list(words[2]))

# Nobody wrote down "low" or the "-est" ending. The counting found them.`;

const CELL_COUNT = `# The single most famous LLM failure, explained in four lines.
word = "strawberry"

# What a person sees:
print("letters :", list(word))
print("r count :", word.count("r"))

# What a tokenizer typically hands the model:
tokens = ["str", "aw", "berry"]
print()
print("tokens  :", tokens)
print("the model never sees the letters — it sees three opaque ids.")
print("counting 'r' in", tokens, "requires knowing how each id is SPELLED.")

# The model has to have memorised the spelling of every token from context
# alone. It usually has. Sometimes it hasn't. That's the whole phenomenon.`;

const CELL_NUMBERS = `# Why arithmetic is harder than it looks.
# Older tokenizers chopped numbers in inconsistent places:

examples = {
    "1234": ["123", "4"],
    "1235": ["12", "35"],
    "999":  ["999"],
    "1000": ["100", "0"],
}
for number, toks in examples.items():
    print(f"{number:>5}  ->  {toks}")

print()
print("Two numbers one apart can be split completely differently, so the model")
print("cannot rely on 'the last token is the units digit'. Modern tokenizers")
print("mostly fix this by forcing digits into fixed groups.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>The model from Part I takes vectors of numbers. Text is not numbers. This
    chapter is the bridge — and it is the source of several of the strangest
    things large language models do.</p>

    <h2>Why not just use letters?</h2>

    <p>Two obvious options both fail:</p>

    <ul>
      <li><strong>One token per character</strong> — a tiny vocabulary, but
      sequences become enormous. "Hello" is 5 steps instead of 1, and since
      attention cost grows with the <em>square</em> of the sequence length
      (chapter 10), this is ruinous.</li>
      <li><strong>One token per word</strong> — short sequences, but the
      vocabulary is unbounded. Every typo, name, compound and inflection is a new
      word, and anything unseen becomes <code>&lt;unk&gt;</code>, an information
      black hole.</li>
    </ul>

    <p>The answer sits between: <strong>frequent sequences get their own token,
    rare ones get broken into pieces</strong>. Common words stay whole; unusual
    words are assembled from parts. Nothing is ever unrepresentable.</p>

    <h2>Byte-pair encoding</h2>

    <p>The algorithm that does this is almost too simple. Start with characters.
    Find the most common adjacent pair. Glue it together into a new token. Repeat
    a few thousand times.</p>

    <div data-mount="cell-bpe"></div>

    <p>Run it and read the merges. Within eight steps it has built
    <code>low</code>, <code>new</code>, and <code>st&lt;/w&gt;</code> — the shared
    stems, and the ending that <em>slowest</em> and <em>newest</em> have in common.
    It is finding real morphology, and nobody encoded a theory of English
    suffixes: it is counting, and nothing else.</p>

    <h2>Train one, then use it</h2>

    <p>Below is a live BPE. Drag the merge count and watch the vocabulary
    assemble itself, then type anything into the box and see how it gets split.</p>

    <div data-mount="lab"></div>

    <p>Things worth trying in that box:</p>

    <ul>
      <li>A word from the corpus, like <code>running</code> — probably one or two
      tokens.</li>
      <li>A word it has never seen, like <code>zygomorphic</code> — it shatters
      into characters. That is the fallback working correctly.</li>
      <li>The same word with and without a leading space. Different tokens.
      Genuinely.</li>
    </ul>

    <div class="note warn">
      <span class="note-title">The space belongs to the word after it</span>
      <p><code>" the"</code> and <code>"the"</code> are <strong>different
      tokens</strong> with different ids. This is why a prompt ending in a
      trailing space can measurably change a model's output: you have handed it a
      token boundary it almost never saw during training.</p>
    </div>

    <h2>Where the famous failures come from</h2>

    <p>Once you have seen tokenization, a whole category of "how can it be so
    smart and not do this" becomes obvious.</p>

    <div data-mount="cell-count"></div>

    <p>The model does not receive letters. It receives opaque integers. Asking how
    many <em>r</em>s are in "strawberry" is like asking someone to count the
    letters in a word they only ever heard spoken — possible, if they happen to
    know the spelling, but it is a memory task rather than a looking task.</p>

    <div data-mount="cell-numbers"></div>

    <p>The same goes for reversing strings, rhyming, and counting syllables. These
    aren't reasoning failures. They are failures to see something that was thrown
    away before the model ever ran.</p>

    <h2>What this costs you</h2>

    <p>Tokens are also the unit of billing and of the context window, and they are
    not distributed evenly across languages:</p>

    <div class="two-col">
      <div class="card">
        <h4>English prose</h4>
        <p>Roughly <strong>0.75 words per token</strong> — about 4 characters
        each. Tokenizers are trained on corpora that are mostly English, so
        English gets the best compression.</p>
      </div>
      <div class="card">
        <h4>Other scripts</h4>
        <p>Languages written in other scripts routinely need <strong>2–5× more
        tokens</strong> for the same content. The same paragraph costs several
        times as much to process, and fills the context window several times
        faster.</p>
      </div>
    </div>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-bpe', codeCell({ code: CELL_BPE, title: 'BPE from scratch' }).node);
  mount(article, 'cell-count', codeCell({ code: CELL_COUNT, title: 'why "strawberry" is hard' }).node);
  mount(article, 'cell-numbers', codeCell({ code: CELL_NUMBERS, title: 'why arithmetic is hard' }).node);

  /* --- the live tokenizer ---------------------------------------------------- */

  const labFig = figure({
    title: 'Train a tokenizer, then use it',
    hint: 'type anything',
    caption:
      'Each box is one token, coloured so the boundaries are visible, with its id underneath. ' +
      '<code>␣</code> marks a space belonging to the token that follows it. With few merges ' +
      'everything is characters; as merges accumulate, common sequences fuse into single tokens.',
    alt:
      'A control sets how many byte-pair merges to train. A list shows the merges learned, in ' +
      'order, each with the pair that was joined and how often it appeared. A text box accepts ' +
      'any input and displays it split into tokens, each shown as a labelled box with its ' +
      'numeric id. Words present in the training corpus become one or two tokens; unseen words ' +
      'break down into individual characters.',
  });
  mount(article, 'lab', labFig);

  const body = labFig.querySelector('.fig-body');

  const input = el('input', {
    class: 'text-input',
    type: 'text',
    value: 'the running cat is unhappy',
    'aria-label': 'Text to tokenize',
  });

  const stripHost = el('div', { style: 'margin-top:.8rem' });
  const statsEl = el('div', { class: 'readout' });
  const mergeHost = el('div', { style: 'margin-top:.9rem' });

  let bpe = trainBPE(DEFAULT_CORPUS, 40);

  function renderMerges() {
    const rows = bpe.history.slice(-12).map((h) =>
      `<tr><td>${h.step}</td><td>${display(h.pair[0])} + ${display(h.pair[1])}</td>` +
      `<td><strong>${display(h.token)}</strong></td><td>${h.count}×</td></tr>`);
    mergeHost.innerHTML =
      `<p class="fig-hint" style="margin:.2rem 0 .4rem">last merges learned (of ${bpe.merges.length})</p>` +
      `<div class="scroll-x"><table class="viz-table">` +
      `<thead><tr><th>#</th><th>merged</th><th>new token</th><th>seen</th></tr></thead>` +
      `<tbody>${rows.join('')}</tbody></table></div>`;
  }

  function retokenize() {
    const tokens = encode(input.value || '', bpe);
    tokenStrip(stripHost, {
      items: tokens.map((t) => [display(t.text), t.id >= 0 ? t.id : '?']),
    });
    const chars = (input.value || '').length;
    const unknown = tokens.filter((t) => t.id < 0).length;
    statsEl.innerHTML =
      `${chars} characters → <span class="hl">${tokens.length} tokens</span>` +
      `   (${chars && tokens.length ? (chars / tokens.length).toFixed(2) : '0'} chars per token)` +
      (unknown ? `   <span class="hl2">${unknown} unseen</span>` : '') +
      `   vocabulary: ${bpe.vocab.length}`;
  }

  const mergeSlider = slider({
    label: 'merges to learn',
    min: 0, max: 120, step: 1, value: 40,
    format: (v) => String(v),
    onInput: (v) => {
      bpe = trainBPE(DEFAULT_CORPUS, v);
      renderMerges();
      retokenize();
    },
  });

  input.addEventListener('input', retokenize);

  body.append(
    el('div', { class: 'control-row' }, mergeSlider.node),
    el('label', { class: 'control-label', style: 'margin-top:.4rem' },
      el('span', {}, 'text to tokenize')),
    input,
    stripHost,
    statsEl,
    el('div', { class: 'control-row' },
      actionButton('Try an unseen word', () => { input.value = 'zygomorphic antidisestablishment'; retokenize(); }),
      actionButton('Compare space vs no space', () => { input.value = 'the the'; retokenize(); }),
      actionButton('Reset', () => { input.value = 'the running cat is unhappy'; retokenize(); })),
    mergeHost,
  );

  renderMerges();
  retokenize();

  /* --- under the hood ---------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: bytes, vocabulary size, and the cost of a bad split', `
    <p><strong>Byte-level BPE.</strong> Real tokenizers do not start from
    characters, they start from the 256 possible <em>bytes</em>. This guarantees
    any input at all — emoji, Chinese, corrupted UTF-8, raw binary — is
    representable without ever emitting an unknown token, at the cost of rare
    characters taking several tokens each. A single emoji is often 2–4 tokens.</p>

    <p><strong>How big should the vocabulary be?</strong> It is a direct trade.
    A larger vocabulary means fewer tokens per document (cheaper attention,
    more text per context window) but a larger embedding matrix and a larger
    softmax over the output — both scale linearly with vocabulary size, and the
    output softmax is often the single most expensive layer. Production models
    have converged on roughly 32k–256k, with the larger end driven by wanting
    decent multilingual and code coverage.</p>

    <p><strong>The tokenizer is frozen before training starts.</strong> It is
    trained first, on a sample of the corpus, then never changed — every
    parameter in the model is learned relative to those specific token ids.
    Changing the tokenizer afterwards invalidates the entire model. This is why a
    tokenizer's quirks are permanent for that model's whole life.</p>

    <p><strong>The glitch tokens.</strong> If a string appears in the tokenizer's
    training sample but is then filtered out of the model's training data, you get
    a token the model has essentially never seen in context. Its embedding stays
    near its random initialisation, and prompting it produces bizarre behaviour —
    evasion, insults, unrelated output. The <code>SolidGoldMagikarp</code> family
    of tokens in GPT-2/3 came from Reddit usernames that survived tokenizer
    training but were removed from the training corpus.</p>

    <p><strong>Prompt boundaries.</strong> Because merges are applied greedily in
    training order, the tokenization of a string depends on its full context. A
    prompt ending mid-word, or with a trailing space, can produce a token sequence
    that essentially never occurred in training, and the model's next-token
    distribution over it is correspondingly unreliable.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2016,
      title: 'Neural Machine Translation of Rare Words with Subword Units',
      authors: 'Rico Sennrich, Barry Haddow & Alexandra Birch — BPE brought to NLP',
      url: 'https://arxiv.org/abs/1508.07909',
    },
    {
      year: 2018,
      title: 'SentencePiece: A simple and language independent subword tokenizer',
      authors: 'Taku Kudo & John Richardson — where the ▁ convention comes from',
      url: 'https://arxiv.org/abs/1808.06226',
    },
    {
      year: 2019,
      title: 'Language Models are Unsupervised Multitask Learners (GPT-2)',
      authors: 'Alec Radford et al. — introduced byte-level BPE',
      url: 'https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf',
    },
  ]));

  /* --- exercises ----------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-subword',
      type: 'choice',
      prompt: '<p>Why do tokenizers use sub-word pieces rather than whole words?</p>',
      choices: [
        { text: 'Sub-words are faster to look up.',
          why: 'Lookup is a single array index either way — the cost is identical.' },
        { text: 'A fixed vocabulary can\'t cover every word that exists, and sub-words let any unseen word still be represented from its parts.',
          correct: true,
          why: 'Right. Names, typos, compounds and new coinages are unbounded. Sub-words mean nothing is ever unrepresentable — an unseen word degrades gracefully into pieces rather than vanishing into <unk>.' },
        { text: 'Because models can only handle vocabularies under 1000 tokens.',
          why: 'Production vocabularies are 32,000–256,000 tokens. Size is a cost trade-off, not a hard limit.' },
        { text: 'To make the model better at spelling.',
          why: 'Almost the reverse — sub-word tokenization is precisely what makes spelling-level tasks hard, since the model sees ids rather than letters.' },
      ],
    },
    {
      id: 'space-token',
      type: 'choice',
      prompt:
        '<p>You end your prompt with a trailing space: <code>"The capital of France is "</code>. ' +
        'Why might this give worse results than leaving the space off?</p>',
      choices: [
        { text: 'The space wastes a token from the context window.',
          why: 'It does cost a token, but one token out of thousands is not what degrades the output.' },
        { text: 'Spaces normally attach to the *following* word, so a trailing space produces a token sequence the model rarely saw in training.',
          correct: true,
          why: 'Exactly. The model overwhelmingly saw " Paris" as a single token. Having already been given a bare space, that token is no longer reachable, and it must now predict "Paris" without its leading space — a much rarer continuation. This is a real and reproducible effect.' },
        { text: 'The model strips whitespace, so it makes no difference.',
          why: 'Nothing strips it — whitespace is tokenized like any other character and reaches the model.' },
        { text: 'Trailing spaces cause an encoding error.',
          why: 'They tokenize perfectly well. The problem is statistical, not an error.' },
      ],
    },
    {
      id: 'predict-tokens',
      type: 'predict',
      prompt:
        '<p>A tokenizer averages about 4 characters per token on English prose. Roughly how ' +
        'many tokens is a 2,000-word article? (Assume ~5 characters plus a space per word.)</p>',
      answer: '3000',
      accept: (v) => {
        const n = parseFloat(String(v).replace(/[,\s]/g, ''));
        return Number.isFinite(n) && n >= 2400 && n <= 3600;
      },
      why:
        '<p>About <strong>3,000</strong> — 2,000 words × 6 characters ÷ 4 characters per token. ' +
        'The rule of thumb most people use is <strong>tokens ≈ words × 1.3</strong> for English. ' +
        'Anything from 2,400 to 3,600 was accepted here; the point is the ballpark, which is ' +
        'what you need for estimating cost and whether something fits in a context window.</p>',
      placeholder: 'roughly how many tokens?',
    },
    {
      id: 'code-bpe',
      type: 'code',
      prompt:
        '<p>Write <code>most_common_pair(words)</code>. <code>words</code> is a list of ' +
        '<code>(tuple_of_symbols, count)</code> pairs. Return the adjacent symbol pair with the ' +
        'highest total count, as a tuple <code>(a, b)</code>.</p>' +
        '<p>Weight each occurrence by the word\'s count — a pair inside a word seen 50 times ' +
        'counts 50 times.</p>',
      starterSetup: `from collections import Counter
words = [
    (("l", "o", "w"), 5),
    (("l", "o", "w", "e", "r"), 2),
    (("n", "e", "w", "e", "s", "t"), 6),
    (("w", "i", "d", "e", "s", "t"), 3),
]
`,
      starter: `def most_common_pair(words):
    # Count every adjacent pair, weighted by the word's count.
    pass
`,
      solution: `def most_common_pair(words):
    pairs = Counter()
    for symbols, count in words:
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += count
    return pairs.most_common(1)[0][0]
`,
      check: `
result = most_common_pair(words)
assert result is not None, "most_common_pair returned None — did you forget to return the pair?"
assert isinstance(result, tuple) and len(result) == 2, f"expected a 2-tuple like ('e','s'), got {result!r}"
assert result == ("e", "s"), (
    f"expected ('e', 's') with a weighted count of 9, but got {result!r} — "
    "did you weight each pair by the word's count?"
)

# A case that separates weighted counting from plain counting:
tricky = [(("a", "b"), 100), (("c", "d"), 1), (("c", "d"), 1)]
assert most_common_pair(tricky) == ("a", "b"), (
    "('a','b') appears in only one word but 100 times — counting words instead of "
    "occurrences gives the wrong answer"
)
`,
      why:
        '<p>Correct — and the second assertion is the one that matters. Counting how many ' +
        '<em>words</em> contain a pair, rather than how many <em>times</em> it occurs, is the ' +
        'classic bug in a first BPE implementation. That function is the core of the loop that ' +
        'built the vocabulary of every model in this course.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
