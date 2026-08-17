/* Chapter 19 — Inference in the real world.

   The chapter that makes the economics legible. Everything before this was
   about training; almost all the money and nearly all the engineering in a
   deployed system is spent on inference.

   The one idea that organises the whole chapter: generation has two phases with
   completely different bottlenecks. Prefill is compute-bound and parallel;
   decode is memory-bandwidth-bound and strictly sequential. Every optimisation
   in production — KV caching, batching, quantisation, speculative decoding —
   is an attack on one of those two, and knowing which explains why it helps.
*/

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { breakthroughFigure } from '../viz/breakthrough.js';
import { segmented, slider } from '../core/controls.js';
import { neighbours } from './index.js';
import { el, fmt } from '../core/dom.js';

const SLUG = 'inference';
const NS = 'infer';

const CELL_QUADRATIC = `# Generating text without a cache: the same work, over and over.
#
# To produce token N you run the whole prompt plus everything generated so far
# back through the model. Token 1 processes 10 tokens. Token 100 processes 109.

prompt_len = 10
total = 0
print(" generated   sequence fed in   cumulative token-steps")
for n in range(1, 101):
    fed = prompt_len + n - 1
    total += fed
    if n in (1, 10, 50, 100):
        print(f"{n:>10}{fed:>18}{total:>25,}")

print()
print(f"100 tokens of output cost {total:,} token-steps, not 100.")
print()
print("And nearly all of it is REDUNDANT. Token 50's key and value vectors")
print("do not change when token 51 arrives — they were computed from token 50")
print("and the tokens before it, and the causal mask means nothing later can")
print("ever affect them.")
print()
print("So compute them once. Keep them. That is the KV cache.")`;

const CELL_KV = `# What the KV cache costs, and why it is the real constraint.
#
#   bytes = 2 (K and V) * layers * kv_heads * head_dim * seq_len * batch * dtype

def kv_bytes(layers, kv_heads, head_dim, seq, batch=1, dtype=2):
    return 2 * layers * kv_heads * head_dim * seq * batch * dtype

GB = 1024**3

# A 7B-class model: 32 layers, 32 heads of 128 dims, fp16.
cfg = dict(layers=32, kv_heads=32, head_dim=128)

print("Model weights (7B, fp16): 14.0 GB\\n")
print(f"{'context':>10}{'batch 1':>12}{'batch 8':>12}{'batch 32':>12}")
for seq in [1_000, 8_000, 32_000, 128_000]:
    row = f"{seq:>10,}"
    for b in (1, 8, 32):
        row += f"{kv_bytes(seq=seq, batch=b, **cfg)/GB:>11.1f}G"
    print(row)

print()
print("At 128k context and batch 32 the cache is far larger than the model.")
print("This is why serving long contexts is expensive: you are not paying for")
print("more compute so much as for memory you must hold for the whole request.")
print()
print("Grouped-query attention attacks exactly this. Share one K/V across")
print("several query heads and the cache shrinks by that factor:")
for kv in (32, 8, 1):
    b = kv_bytes(layers=32, kv_heads=kv, head_dim=128, seq=32_000, batch=8)
    print(f"  {kv:>2} kv-heads -> {b/GB:6.2f} GB   ({32//kv}x smaller)")`;

const CELL_ROOFLINE = `# Why decoding feels slow even on an idle GPU.
#
# Generating ONE token requires reading every weight in the model out of
# memory, and doing only about 2 FLOPs per weight with it. That ratio -- the
# arithmetic intensity -- is terrible, so you are limited by memory bandwidth,
# not by the arithmetic units.

params = 7e9
bytes_per_param = 2          # fp16
bandwidth = 2.0e12           # ~2 TB/s, a modern accelerator
peak_flops = 400e12          # 400 TFLOP/s

# One token, batch size 1.
bytes_moved = params * bytes_per_param
flops_done = 2 * params

t_memory = bytes_moved / bandwidth
t_compute = flops_done / peak_flops

print(f"per generated token, batch 1:")
print(f"  memory time  : {t_memory*1000:.2f} ms   <- the real limit")
print(f"  compute time : {t_compute*1000:.2f} ms")
print(f"  ratio        : {t_memory/t_compute:.0f}x memory-bound")
print()
print(f"  -> about {1/t_memory:.0f} tokens/second, and the arithmetic units are")
print(f"     roughly {100*t_compute/t_memory:.0f}% busy. The chip is mostly waiting.")
print()
print("BATCHING is the fix. The weights are read once and used for every")
print("sequence in the batch, so the cost is amortised:")
print()
print(f"{'batch':>7}{'tokens/s total':>17}{'per user':>12}")
for b in (1, 8, 32, 128):
    t = max(bytes_moved / bandwidth, (2 * params * b) / peak_flops)
    print(f"{b:>7}{b/t:>17.0f}{1/t:>12.0f}")
print()
print("Throughput rises ~linearly until compute finally becomes the limit.")
print("This is why providers batch aggressively, and why your tokens/second")
print("depends on how busy the server is.")`;

const CELL_COST = `# What a request actually costs, and where the asymmetry comes from.

def cost(in_tok, out_tok, in_price, out_price):
    """Prices in dollars per million tokens."""
    return (in_tok * in_price + out_tok * out_price) / 1e6

IN, OUT = 3.00, 15.00        # a representative mid-tier model

cases = [
    ("short chat turn",            500,    200),
    ("summarise a long document", 50_000,   800),
    ("write a long essay",         1_000, 4_000),
    ("agent run, 20 turns",       420_000, 8_000),
]

print(f"{'task':<26}{'in':>9}{'out':>8}{'cost':>10}")
for name, i, o in cases:
    print(f"{name:<26}{i:>9,}{o:>8,}{'$' + format(cost(i, o, IN, OUT), '.4f'):>10}")

print()
print("Output tokens cost 5x input tokens here. That is not a markup -- it is")
print("the two phases: input is processed in PARALLEL in one prefill pass,")
print("output must be generated ONE TOKEN AT A TIME, each needing a full")
print("read of the model's weights.")
print()
print("Note the agent run: 420,000 input tokens for a 20-turn conversation,")
print("because the whole transcript is resent every turn (chapter 20).")
print()
print("Prompt caching changes this a lot -- a cached prefix typically bills at")
print("about a tenth of the input rate:")
agent_cached = (420_000 * 0.9 * 0.30 + 420_000 * 0.1 * IN + 8_000 * OUT) / 1e6
print(f"  agent run, 90% cache hit: \${agent_cached:.4f}  "
      f"(vs \${cost(420_000, 8_000, IN, OUT):.4f})")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>Training a frontier model costs tens of millions of dollars, once.
    Serving it costs more than that, continuously, forever.</p>

    <p>This chapter is about what actually happens when you press enter — and
    it explains most of the things people find puzzling about using these
    systems: why the first token is slow but the rest stream smoothly, why
    output costs several times more than input, why long context is expensive,
    and why the same model is faster some days than others.</p>

    <div class="note">
      <span class="note-title">The one idea to hold onto</span>
      <p>Generation happens in <strong>two phases with completely different
      bottlenecks</strong>.</p>
      <p><strong>Prefill</strong> reads your whole prompt at once. Every token is
      processed in parallel, the arithmetic units are saturated, and it is
      <em>compute-bound</em>.</p>
      <p><strong>Decode</strong> produces output one token at a time. Each token
      needs a full pass over the model's weights to produce a single token, so
      the chip spends nearly all its time waiting for memory. It is
      <em>memory-bandwidth-bound</em>, and strictly sequential.</p>
      <p>Every optimisation below attacks one of those two. Knowing which tells
      you when it will help and when it will not.</p>
    </div>

    <h2>The redundancy that a cache removes</h2>

    <p>Here is the naive way to generate text: to produce the next token, run
    the whole sequence through the model. Then, for the token after that, run the
    whole sequence — now one token longer — through again.</p>

    <div data-mount="cell-quadratic"></div>

    <p>Almost all of that is repeated work, and the causal mask is what proves
    it. Token 50's key and value vectors were computed from token 50 and
    everything before it. Token 51 arriving cannot change them, because nothing
    later is allowed to influence anything earlier.</p>

    <p>So compute them once and keep them.</p>

    <div data-mount="bt-kv"></div>

    <p>This single change turns generation from quadratic to linear in the number
    of output tokens, and it is why streaming text feels smooth rather than
    grinding steadily to a halt.</p>

    <h2>What the cache costs</h2>

    <p>Nothing is free. The cache has to live in memory for the whole request,
    and it grows with every token.</p>

    <div data-mount="cell-kv"></div>

    <div data-mount="kvlab"></div>

    <p>This is the real reason long context is expensive. It is not that the
    arithmetic is harder — it is that you must hold a large and growing block of
    memory for the entire duration of the request, and that memory could
    otherwise be serving other users.</p>

    <div data-mount="bt-gqa"></div>

    <h2>Why decoding is slow, and why batching fixes it</h2>

    <p>Now the fact that surprises most people: when generating a single stream
    of text, a modern accelerator is almost entirely idle.</p>

    <div data-mount="cell-roofline"></div>

    <p>To produce <em>one</em> token you must read <em>every weight</em> in the
    model out of memory, and do only about two arithmetic operations per weight
    along the way. The arithmetic finishes almost instantly and then waits.</p>

    <div class="note">
      <span class="note-title">Consequences you can feel</span>
      <ul>
        <li><strong>Your tokens/second depends on other people.</strong>
        Providers batch many users' requests together to amortise those weight
        reads. A busy server may actually serve you faster per-batch, but a
        heavily loaded one queues.</li>
        <li><strong>Quantisation speeds up decoding directly.</strong> Halving
        the bytes per weight halves the memory traffic, and decoding is bound by
        memory traffic. This is why int8 and int4 inference is so widely used —
        the gain is bandwidth, not arithmetic.</li>
        <li><strong>A small model is not proportionally faster to train, but it
        is proportionally faster to decode.</strong> Fewer weights, less to
        read.</li>
      </ul>
    </div>

    <div data-mount="bt-spec"></div>

    <h2>The context window</h2>

    <p>Attention is <span data-tex="O(L^2)"></span> in sequence length, and the
    KV cache is <span data-tex="O(L)"></span> in memory. Both bite, and the
    window is where they are capped.</p>

    <div data-mount="window"></div>

    <div class="note warn">
      <span class="note-title">A long window is not the same as using it well</span>
      <p>Models with very large advertised context windows frequently perform
      worse on information placed in the middle of a long input than on the same
      information placed at either end — the "lost in the middle" effect. A
      1M-token window is a capacity claim, not a guarantee of uniform
      attention.</p>
      <p>In practice, retrieving the relevant few thousand tokens and passing
      only those often beats passing everything and hoping. That is the same
      argument for retrieval that chapter 21 makes for context management.</p>
    </div>

    <h2>What it costs</h2>

    <div data-mount="cell-cost"></div>

    <p>The input/output price asymmetry now has a mechanical explanation rather
    than being an arbitrary pricing decision: input is processed in parallel in
    a single prefill pass, output must be produced one token at a time, each
    requiring a complete pass over the weights.</p>

    <p>And notice the agent row. Twenty turns of conversation cost 420,000 input
    tokens, because the whole transcript is resent every turn. That is the
    quadratic growth from chapter 20, showing up on an invoice.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-quadratic', codeCell({ code: CELL_QUADRATIC, title: 'generating without a cache', nsKey: NS }).node);
  mount(article, 'cell-kv', codeCell({ code: CELL_KV, title: 'what the KV cache costs', nsKey: NS }).node);
  mount(article, 'cell-roofline', codeCell({ code: CELL_ROOFLINE, title: 'memory-bound decoding, and batching', nsKey: NS }).node);
  mount(article, 'cell-cost', codeCell({ code: CELL_COST, title: 'the bill', nsKey: NS }).node);

  /* --- contribution cards ---------------------------------------------------- */

  mount(article, 'bt-kv', breakthroughFigure({
    year: 2019,
    what: 'Cache each token\'s keys and values so generation never recomputes the past',
    headline: 'the KV cache',
    who: 'Standard practice from the earliest transformer decoders; described in Vaswani et al. 2017 and universal by the GPT-2 era',
    wall: {
      glyph: 'bottleneck',
      text:
        'Generating each new token meant re-running the entire sequence through the model. '
        + 'Producing 100 tokens cost thousands of token-steps, almost all repeated work.',
    },
    move: {
      glyph: 'cache',
      text:
        'The causal mask guarantees earlier tokens\' keys and values can never change. So '
        + 'compute them once, store them, and each new token attends over the stored cache.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'Generation drops from quadratic to linear in output length. Long responses stream '
        + 'at a steady rate instead of slowing to a crawl.',
    },
    unlocked: [
      'Interactive chat at usable speed and cost',
      'Long-form generation that does not degrade as it proceeds',
      'A new dominant constraint — cache memory — that shaped every later design',
    ],
    legacy:
      'every deployed autoregressive model uses one; it is the reason streaming text '
      + 'feels smooth, and the reason long context costs what it does',
    paper: { title: 'Attention Is All You Need (§3.2.3, the causal mask that makes it valid)', url: 'https://arxiv.org/abs/1706.03762' },
    caption:
      'A consequence of the causal mask rather than a new mechanism — which is exactly why ' +
      'it is exact rather than an approximation. Nothing is given up.',
  }, { title: 'The optimisation: never compute the same thing twice' }));

  mount(article, 'bt-gqa', breakthroughFigure({
    year: 2023,
    what: 'Share one set of keys and values across several query heads, shrinking the cache several-fold',
    headline: 'grouped-query attention',
    who: 'Joshua Ainslie et al. (Google) — building on Noam Shazeer\'s multi-query attention, 2019',
    wall: {
      glyph: 'bottleneck',
      text:
        'The KV cache grows with layers × heads × context × batch. At long context it exceeds '
        + 'the model weights themselves and caps how many users a server can hold at once.',
    },
    move: {
      glyph: 'heads',
      text:
        'Keep all the query heads, but let groups of them share a single key/value head. '
        + 'Multi-query is the extreme case: one K/V for every query head.',
    },
    unlock: {
      glyph: 'cache',
      text:
        'An 8× smaller cache for a barely measurable quality cost — so longer contexts and '
        + 'far larger serving batches on the same hardware.',
    },
    unlocked: [
      'Long-context serving at economically viable cost',
      'Much larger batch sizes, and so much better hardware utilisation',
      'Practical 128k+ context windows',
    ],
    legacy:
      'essentially every model released since 2023 uses grouped-query or multi-query '
      + 'attention; full multi-head KV is now the exception',
    paper: { title: 'GQA: Training Generalized Multi-Query Transformer Models', url: 'https://arxiv.org/abs/2305.13245' },
    caption:
      'A rare optimisation with almost no downside — which is why adoption was close to ' +
      'universal within a year.',
  }, { title: 'The optimisation: a smaller cache, for almost nothing' }));

  mount(article, 'bt-spec', breakthroughFigure({
    year: 2023,
    what: 'Draft several tokens with a small fast model, then verify them all in one pass of the big one',
    headline: 'speculative decoding',
    who: 'Yaniv Leviathan, Matan Kalman & Yossi Matias (Google); independently Chen et al. (DeepMind)',
    wall: {
      glyph: 'bottleneck',
      text:
        'Decoding is sequential and memory-bound: one full pass over every weight per token, '
        + 'with the arithmetic units almost idle. You cannot parallelise a sequence you have '
        + 'not generated yet.',
    },
    move: {
      glyph: 'agent-loop',
      text:
        'Have a small cheap model guess the next few tokens. Then check all the guesses in a '
        + 'SINGLE pass of the large model — verification is parallel even though generation '
        + 'is not. Keep the longest correct prefix, discard the rest.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'Two to three times faster decoding with mathematically IDENTICAL output — the '
        + 'acceptance rule preserves the large model\'s exact distribution.',
    },
    unlocked: [
      'Lower latency with no quality trade-off whatsoever',
      'Better use of otherwise-idle arithmetic units during decode',
      'A family of successors — Medusa, EAGLE, n-gram drafting, self-speculation',
    ],
    legacy:
      'widely deployed in production serving stacks; the rare optimisation that is free '
      + 'in the strict sense of changing nothing about what the model outputs',
    paper: { title: 'Fast Inference from Transformers via Speculative Decoding', url: 'https://arxiv.org/abs/2211.17192' },
    caption:
      'Worth pausing on: the output distribution is provably unchanged. This is a pure ' +
      'scheduling win, not an approximation.',
  }, { title: 'The optimisation: guess ahead, verify in parallel' }));

  /* --- the KV lab ------------------------------------------------------------ */

  const kvFig = figure({
    title: 'Size the cache yourself',
    hint: 'drag the sliders',
    caption:
      'Compare the result against the model weights beneath it. At long context and large ' +
      'batch the cache is the dominant memory cost, and it is what actually limits how many ' +
      'users a server can hold.',
    alt:
      'An interactive calculator for KV cache size. Sliders set the context length, the batch ' +
      'size, and the number of key/value heads. The readout reports the resulting cache size ' +
      'in gigabytes, compares it against the 14 GB of model weights, and states how many ' +
      'concurrent requests would fit in 80 GB of accelerator memory.',
  });
  mount(article, 'kvlab', kvFig);

  const kvBody = kvFig.querySelector('.fig-body');
  const kvOut = el('div', { class: 'readout' });
  const st = { seq: 8000, batch: 8, kvHeads: 32 };

  const recompute = () => {
    const GB = 1024 ** 3;
    const bytes = 2 * 32 * st.kvHeads * 128 * st.seq * st.batch * 2;
    const gb = bytes / GB;
    const weights = 14.0;
    const free = 80 - weights;
    const perReq = (2 * 32 * st.kvHeads * 128 * st.seq * 2) / GB;
    const fits = Math.floor(free / perReq);
    kvOut.innerHTML =
      `<strong style="color:var(--ink)">KV cache</strong>   ${fmt(gb, 2)} GB` +
      `   (${fmt(gb / weights, 2)}× the 14 GB of model weights)\n` +
      `<strong style="color:var(--ink)">per request</strong> ${fmt(perReq, 3)} GB at this context length\n` +
      `<strong style="color:var(--ink)">on one 80 GB card</strong> about ` +
      `<span class="${fits < 4 ? 'hl2' : 'hl'}">${fits}</span> concurrent requests fit alongside the weights\n\n` +
      (st.kvHeads < 32
        ? `Grouped-query attention with ${st.kvHeads} kv-heads makes the cache `
          + `${fmt(32 / st.kvHeads, 0)}× smaller than full multi-head.`
        : 'Full multi-head attention: one key/value head per query head — the expensive case.');
  };

  kvBody.append(
    el('div', { class: 'control-row' },
      slider({
        label: 'context length', min: 1000, max: 128000, step: 1000, value: 8000,
        format: (v) => `${(v / 1000).toFixed(0)}k`,
        onInput: (v) => { st.seq = v; recompute(); },
      }).node,
      slider({
        label: 'batch size', min: 1, max: 64, step: 1, value: 8,
        format: (v) => String(v),
        onInput: (v) => { st.batch = v; recompute(); },
      }).node),
    el('div', { class: 'control-row' },
      segmented({
        label: 'kv heads',
        value: 32,
        options: [
          { value: 32, label: '32 · multi-head' },
          { value: 8, label: '8 · grouped' },
          { value: 1, label: '1 · multi-query' },
        ],
        onChange: (v) => { st.kvHeads = v; recompute(); },
      }).node),
    kvOut,
  );
  recompute();

  /* --- context window table ---------------------------------------------------- */

  const winFig = figure({
    title: 'What a context window actually costs',
    caption:
      'Attention compute grows with the square of the length; the cache grows linearly but ' +
      'persists for the whole request. The window is where both are capped.',
    alt:
      'A table showing, for context lengths from 4,000 to 1,000,000 tokens, the relative ' +
      'attention compute, the KV cache size for a 7-billion-parameter model at batch size 1, ' +
      'and the practical consequence at each scale.',
  });
  mount(article, 'window', winFig);

  const GB = 1024 ** 3;
  const rows = [4_000, 32_000, 128_000, 1_000_000].map((L) => {
    const rel = (L / 4000) ** 2;
    const cache = (2 * 32 * 32 * 128 * L * 2) / GB;
    return [
      `${(L / 1000).toFixed(0)}k`,
      `${rel < 1000 ? fmt(rel, 0) : rel.toExponential(1)}×`,
      `${fmt(cache, 1)} GB`,
    ];
  });
  const notes = [
    'Comfortable. The default for most deployments.',
    'Routine today. Cache already larger than many models.',
    'Expensive but common. Serving batch size drops sharply.',
    'Frontier. Requires sparse or windowed attention to be tractable at all.',
  ];
  const winTable = el('table', { class: 'viz-table' },
    el('thead', {}, el('tr', {},
      el('th', {}, 'context'), el('th', {}, 'attention compute'),
      el('th', {}, 'KV cache (7B, batch 1)'), el('th', {}, 'in practice'))),
    el('tbody', {}, ...rows.map((r, i) => el('tr', {}, ...r.map((c) => el('td', {}, c)), el('td', {}, notes[i])))));
  winFig.querySelector('.fig-body').append(el('div', { class: 'scroll-x' }, winTable));

  /* --- under the hood ---------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: arithmetic intensity, paging, and where the time really goes', `
    <p><strong>Arithmetic intensity explains almost everything.</strong> The
    ratio of FLOPs performed to bytes moved decides which resource binds. Decode
    at batch size 1 does roughly 2 FLOPs per parameter while moving 2 bytes per
    parameter — an intensity near 1, when modern accelerators need on the order
    of 100–300 to saturate their arithmetic units. Prefill processes many tokens
    against the same weights and easily clears that bar. Same model, same
    hardware, opposite bottleneck, purely because of how many tokens are in
    flight.</p>

    <p><strong>Continuous batching, not static batching.</strong> Naive batching
    waits for every sequence in a batch to finish, so one long generation stalls
    everything behind it. Production servers use continuous (in-flight) batching:
    a finished sequence is evicted and a queued one takes its slot on the very
    next step. This alone typically multiplies throughput several-fold and is why
    real serving stacks bear little resemblance to a training loop.</p>

    <p><strong>PagedAttention.</strong> Allocating a contiguous block for each
    request's maximum possible length wastes most of it — the vLLM authors
    measured 60–80% waste. Paging the cache into fixed-size blocks with a lookup
    table, exactly as an operating system pages virtual memory, cuts that to a few
    percent and lets multiple requests share identical prefix blocks by reference.
    A classic systems idea, imported wholesale.</p>

    <p><strong>Speculative decoding is exact, and that is the surprising
    part.</strong> The acceptance rule — accept a drafted token with probability
    <span data-tex="\\min(1, p_{\\text{big}}/p_{\\text{draft}})"></span> and
    otherwise sample from the residual distribution — makes the output
    distribution provably identical to sampling from the large model alone. It is
    a rejection-sampling argument, not an approximation, which is why it is
    deployable without any quality review.</p>

    <p><strong>Quantisation targets bandwidth, not arithmetic.</strong> Because
    decode is memory-bound, halving the bytes per weight roughly halves decode
    latency. int8 is generally near-lossless; int4 needs care around outlier
    channels, which is what methods like GPTQ and AWQ address. Note the
    asymmetry: quantising weights helps decode a great deal and prefill rather
    little, since prefill was never bandwidth-bound.</p>

    <p><strong>Time-to-first-token versus inter-token latency.</strong> These are
    separate numbers with separate causes and should be measured separately.
    TTFT is prefill, and scales with prompt length. ITL is decode, and is roughly
    constant per token regardless of how long the prompt was. Prompt caching
    attacks TTFT specifically — it does nothing at all for generation speed.</p>

    <p><strong>Long-context attention is not always quadratic in
    practice.</strong> Sliding-window attention, attention sinks, and various
    sparse patterns reduce the asymptotic cost, at the price of some tokens no
    longer being able to attend to some others. The "lost in the middle" effect
    has been observed even in fully dense models, so it is not purely an artefact
    of these approximations — position and training distribution both play a
    part.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 2019,
      title: 'Fast Transformer Decoding: One Write-Head is All You Need',
      authors: 'Noam Shazeer — multi-query attention, the ancestor of GQA',
      url: 'https://arxiv.org/abs/1911.02150',
    },
    {
      year: 2022,
      title: 'Efficiently Scaling Transformer Inference',
      authors: 'Pope et al. — the systems analysis behind modern serving',
      url: 'https://arxiv.org/abs/2211.05102',
    },
    {
      year: 2022,
      title: 'FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness',
      authors: 'Dao et al. — exact attention, restructured around the memory hierarchy',
      url: 'https://arxiv.org/abs/2205.14135',
    },
    {
      year: 2023,
      title: 'Fast Inference from Transformers via Speculative Decoding',
      authors: 'Leviathan, Kalman & Matias — faster, and provably identical output',
      url: 'https://arxiv.org/abs/2211.17192',
    },
    {
      year: 2023,
      title: 'GQA: Training Generalized Multi-Query Transformer Models',
      authors: 'Ainslie et al. — the cache reduction everyone adopted',
      url: 'https://arxiv.org/abs/2305.13245',
    },
    {
      year: 2023,
      title: 'Efficient Memory Management for LLM Serving with PagedAttention (vLLM)',
      authors: 'Kwon et al. — virtual memory, applied to the KV cache',
      url: 'https://arxiv.org/abs/2309.06180',
    },
    {
      year: 2023,
      title: 'Lost in the Middle: How Language Models Use Long Contexts',
      authors: 'Liu et al. — why a big window is not the same as using it',
      url: 'https://arxiv.org/abs/2307.03172',
    },
  ]));

  /* --- exercises ---------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'why-cache-works',
      type: 'choice',
      prompt:
        '<p>Why is it valid to cache a token\'s key and value vectors and never recompute ' +
        'them?</p>',
      choices: [
        { text: 'The causal mask means no later token can influence an earlier one, so those vectors can never change.',
          correct: true,
          why: 'Exactly — and it is worth appreciating that the cache is therefore EXACT, not an approximation. Token 50\'s K and V were computed from token 50 and everything before it. Token 51 arriving cannot affect them, because causal masking forbids any backwards influence. Chapter 12\'s mask is what makes chapter 19\'s central optimisation legal.' },
        { text: 'The differences are small enough not to matter.',
          why: 'There are no differences at all. This is an exact optimisation, which is precisely why it is universal — nothing is traded away.' },
        { text: 'Keys and values are the same for every token.',
          why: 'They differ per token — that is the whole point of attention. What is true is that a given token\'s K and V, once computed, are final.' },
        { text: 'The cache is refreshed every few tokens to stay accurate.',
          why: 'It is never refreshed, and never needs to be. Entries are only appended.' },
      ],
    },
    {
      id: 'memory-bound',
      type: 'choice',
      prompt:
        '<p>Generating one token at a time, a modern accelerator sits at a few percent ' +
        'arithmetic utilisation. Why?</p>',
      choices: [
        { text: 'Producing one token requires reading every weight from memory while doing only ~2 FLOPs per weight, so memory bandwidth is the limit.',
          correct: true,
          why: 'Right — decode is memory-bandwidth-bound, not compute-bound. This single fact explains batching (amortise the weight reads over many sequences), quantisation (fewer bytes to read), and why your tokens-per-second depends on server load. Prefill is the opposite: many tokens against the same weights, so it saturates the arithmetic units.' },
        { text: 'The model is too small to use the hardware.',
          why: 'The same is true of enormous models. It is the ratio of arithmetic to memory traffic that matters, not the absolute size.' },
        { text: 'Sampling is expensive.',
          why: 'Sampling touches one vector of vocabulary logits — utterly negligible next to a full pass over the weights.' },
        { text: 'Python overhead dominates.',
          why: 'Production serving runs compiled kernels. The bottleneck is physics: bytes per second off the memory bus.' },
      ],
    },
    {
      id: 'output-price',
      type: 'choice',
      prompt: '<p>Why do output tokens typically cost several times more than input tokens?</p>',
      choices: [
        { text: 'Input is processed in parallel in one prefill pass; output must be generated sequentially, each token needing a full pass over the weights.',
          correct: true,
          why: 'Correct, and it follows directly from the two-phase picture. Ten thousand input tokens go through together in one compute-bound prefill. A thousand output tokens require a thousand separate memory-bound passes. The price difference reflects genuinely different work, not a markup.' },
        { text: 'Output tokens are longer.',
          why: 'Tokens are tokens; a token of output is the same object as a token of input.' },
        { text: 'Output requires running the model twice.',
          why: 'It requires running the model once per generated token — which is far more than twice, and the real reason.' },
        { text: 'Safety filtering is applied to output.',
          why: 'Any such filtering is negligible next to the cost of generation itself.' },
      ],
    },
    {
      id: 'kv-predict',
      type: 'predict',
      prompt:
        '<p>You switch a model from 32 KV heads to 8 (grouped-query attention), changing ' +
        'nothing else. The KV cache was 16 GB. What is it now?</p>',
      answer: '4 GB',
      accept: (v) => {
        const n = Number(String(v).match(/-?\d+(\.\d+)?/)?.[0]);
        return Number.isFinite(n) && Math.abs(n - 4) < 0.01;
      },
      why:
        '<p><strong>4 GB.</strong> Cache size is linear in the number of KV heads, so going ' +
        'from 32 to 8 divides it by 4.</p>' +
        '<p>Note what does <em>not</em> change: the number of query heads, and therefore the ' +
        'model\'s expressive capacity, is untouched. That is why GQA was adopted so widely ' +
        'and so fast — a 4× memory saving for a barely measurable quality cost.</p>',
      placeholder: 'e.g. 8 GB',
    },
    {
      id: 'code-kv',
      type: 'code',
      prompt:
        '<p>Write <code>kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem)</code> ' +
        'returning the KV cache size in <strong>gigabytes</strong> (using 1 GB = 1024³ bytes).</p>' +
        '<p>Remember there are <strong>two</strong> tensors per layer — one for keys and one ' +
        'for values.</p>',
      starterSetup: `GB = 1024 ** 3
`,
      starter: `def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    return 0.0
`,
      solution: `def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    # 2 for K and V, then every dimension the cache spans.
    total_bytes = 2 * layers * kv_heads * head_dim * seq * batch * bytes_per_elem
    return total_bytes / GB
`,
      check: `
GB = 1024 ** 3

# A 7B-class model, 8k context, fp16, batch 1.
got = kv_cache_gb(32, 32, 128, 8000, 1, 2)
want = 2 * 32 * 32 * 128 * 8000 * 1 * 2 / GB
assert abs(got - want) < 1e-9, f"expected {want:.4f} GB, got {got:.4f}"

# THE FACTOR OF 2 IS THE CLASSIC MISTAKE: keys AND values.
assert abs(got - want / 2) > 1e-6, (
    "your answer is exactly half the right size — you have counted one tensor per "
    "layer, but the cache stores BOTH the keys and the values"
)

# Linear in every dimension.
base = kv_cache_gb(32, 32, 128, 1000, 1, 2)
assert abs(kv_cache_gb(32, 32, 128, 2000, 1, 2) - 2 * base) < 1e-9, "must be linear in seq"
assert abs(kv_cache_gb(32, 32, 128, 1000, 4, 2) - 4 * base) < 1e-9, "must be linear in batch"
assert abs(kv_cache_gb(64, 32, 128, 1000, 1, 2) - 2 * base) < 1e-9, "must be linear in layers"
assert abs(kv_cache_gb(32, 8, 128, 1000, 1, 2) - base / 4) < 1e-9, "must be linear in kv_heads"
assert abs(kv_cache_gb(32, 32, 128, 1000, 1, 1) - base / 2) < 1e-9, "must be linear in bytes_per_elem"

# Returned in gigabytes, not bytes.
assert got < 100, (
    f"expected an answer in GB (around {want:.1f}), got {got:.3e} — divide by 1024**3"
)
`,
      wrong: [
        {
          label: 'forgets the factor of 2 for keys and values',
          code: `def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    return layers * kv_heads * head_dim * seq * batch * bytes_per_elem / GB
`,
        },
        {
          label: 'returns bytes instead of gigabytes',
          code: `def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_per_elem
`,
        },
        {
          label: 'ignores batch size',
          code: `def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_per_elem):
    return 2 * layers * kv_heads * head_dim * seq * bytes_per_elem / GB
`,
        },
      ],
      why:
        '<p>You have just written the formula that decides how many users fit on a GPU.</p>' +
        '<p>Try it with a 128k context and batch 32: the cache dwarfs the model weights. ' +
        'That is the calculation behind every "why is long context so expensive?" question — ' +
        'and behind the industry-wide switch to grouped-query attention, which divides the ' +
        '<code>kv_heads</code> term and nothing else.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
