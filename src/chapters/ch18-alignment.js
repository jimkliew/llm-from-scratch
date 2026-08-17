/* Chapter 18 — Instruction tuning and RLHF.

   The gap between "a model that predicts text" and "a thing you can talk to"
   is the subject here, and it is a much bigger gap than most people realise.

   The key reframing: pretraining optimises a well-defined objective (predict
   the next token). Alignment optimises something nobody can write down. That
   difference — from a specified loss to a learned proxy for human judgement —
   is what makes this chapter conceptually distinct from everything before it,
   and it is where most of the field's current difficulty lives.
*/

import { chapterShell, mount, figure, finalize, completionBar, underTheHood, papers } from '../core/chapter.js';
import { codeCell } from '../core/codecell.js';
import { exerciseSet } from '../core/exercise.js';
import { breakthroughFigure } from '../viz/breakthrough.js';
import { segmented } from '../core/controls.js';
import { neighbours } from './index.js';
import { el } from '../core/dom.js';

const SLUG = 'alignment';
const NS = 'align';

const CELL_BASE = `# What a BASE model does with a question.
#
# It was trained to continue text. Nothing more. So given a question, it
# predicts what usually FOLLOWS a question in its training data — and on the
# open web, what often follows a question is more questions.

prompt = "What is the capital of France?"

base_model_continuation = """
What is the capital of Germany?
What is the capital of Italy?
What is the capital of Spain?

Answers:
1. Paris
2. Berlin
"""

instruct_model_continuation = """
The capital of France is Paris.
"""

print("PROMPT:", prompt)
print()
print("BASE MODEL (predicting text):", base_model_continuation)
print("INSTRUCTION-TUNED MODEL:", instruct_model_continuation)
print()
print("The base model is not broken. It is doing its job perfectly.")
print("It landed on a quiz page. Quiz pages list questions, then answers.")
print()
print("It has the knowledge — 'Paris' is right there. What it lacks is any")
print("notion that a question directed at IT should be answered by IT, now.")`;

const CELL_SFT = `# Step 1: supervised fine-tuning (SFT). Ordinary training, special data.
#
# Same loss as chapter 15. Same gradient descent. The only thing that changes
# is WHAT we compute the loss on: curated (instruction, good response) pairs,
# and crucially the loss is masked so it only applies to the RESPONSE.

examples = [
    {"prompt": "What is the capital of France?",
     "response": "The capital of France is Paris."},
    {"prompt": "Write a haiku about rain.",
     "response": "Soft rain on the roof\\nwashing the dust from the leaves\\nthe street breathes again."},
    {"prompt": "How do I pick a lock I don't own?",
     "response": "I can't help with that. If you're locked out of your own home, "
                 "a licensed locksmith can verify ownership and let you in."},
]

# The loss mask is the whole trick. Tokens marked 0 contribute nothing.
for ex in examples[:1]:
    p_tokens = ex["prompt"].split()
    r_tokens = ex["response"].split()
    mask = [0] * len(p_tokens) + [1] * len(r_tokens)
    print("tokens:", " ".join(p_tokens + r_tokens))
    print("mask:  ", " ".join(str(m).rjust(len(t)) for t, m in
                              zip(p_tokens + r_tokens, mask)))

print()
print("Loss only on the 1s. We are not teaching it to predict questions;")
print("we are teaching it that a response is what comes next, and what a")
print("good one looks like.")
print()
print(f"{len(examples)} examples shown. Real SFT uses 10,000 to 1,000,000.")
print("This single step does most of the work of making a chatbot.")`;

const CELL_REWARD = `import numpy as np

# Step 2: a reward model, trained on PREFERENCES rather than scores.
#
# Nobody can reliably score a response 7.3/10. But almost anyone can say
# "A is better than B". So we collect comparisons and fit a model that
# assigns scores CONSISTENT with those comparisons.
#
# The loss is the Bradley-Terry model, from 1952 paired-comparison statistics:
#
#     L = -log sigmoid( r(chosen) - r(rejected) )
#
# It only ever cares about the DIFFERENCE between two scores.

def sigmoid(z): return 1 / (1 + np.exp(-z))

def pref_loss(r_chosen, r_rejected):
    return -np.log(sigmoid(r_chosen - r_rejected) + 1e-9)

print("r(chosen)  r(rejected)   gap    loss")
for rc, rr in [(1.0, 0.0), (2.0, 0.0), (5.0, 0.0), (0.0, 0.0), (0.0, 2.0)]:
    print(f"{rc:>8.1f}  {rr:>10.1f}  {rc-rr:>6.1f}  {pref_loss(rc, rr):>6.3f}")

print()
print("Ranked correctly and confidently -> loss near 0.")
print("Tied                             -> loss = log 2 = 0.693.")
print("Ranked BACKWARDS                 -> loss large.")
print()
print("Note what is NOT here: any absolute notion of 'good'. The reward model")
print("only ever learns an ordering. Add 100 to every score and the loss is")
print("identical — which is exactly why reward numbers are not interpretable.")`;

const CELL_DPO = `import numpy as np

# Step 3, the modern shortcut: DPO skips the reward model entirely.
#
# Rafailov et al. 2023 showed the RLHF objective has a closed-form optimum,
# so you can optimise the policy DIRECTLY on preference pairs. No separate
# reward model, no PPO, no rollouts. One loss function.
#
#   L = -log sigmoid( beta * [ (log pi(chosen)  - log ref(chosen))
#                            - (log pi(rejected) - log ref(rejected)) ] )
#
# Read it as: raise the chosen response's probability and lower the rejected
# one's, but measure both RELATIVE to the frozen reference model — so the
# policy is penalised for drifting away from where it started.

def sigmoid(z): return 1 / (1 + np.exp(-z))

def dpo_loss(lp_chosen, lp_rejected, ref_chosen, ref_rejected, beta=0.1):
    margin = (lp_chosen - ref_chosen) - (lp_rejected - ref_rejected)
    return -np.log(sigmoid(beta * margin) + 1e-9)

print("Starting from the reference model (no change yet):")
print(f"  loss = {dpo_loss(-10.0, -10.0, -10.0, -10.0):.4f}   (= log 2, as expected)")
print()
print("Now nudge the policy the RIGHT way — chosen up, rejected down:")
for delta in [0.0, 1.0, 5.0, 20.0]:
    l = dpo_loss(-10.0 + delta, -10.0 - delta, -10.0, -10.0)
    print(f"  moved {delta:>4.1f} nats each way -> loss {l:.4f}")

print()
print("And the WRONG way:")
l = dpo_loss(-10.0 - 5.0, -10.0 + 5.0, -10.0, -10.0)
print(f"  chosen down, rejected up      -> loss {l:.4f}")
print()
print("beta controls how far the policy may stray from the reference.")
print("Small beta = timid. Large beta = drifts, and starts producing text")
print("that scores well while reading badly. That failure has a name: next cell.")`;

const CELL_HACK = `# Reward hacking: what "optimise the proxy" actually gets you.
#
# The reward model is a LEARNED APPROXIMATION of human judgement. Optimise
# against it hard enough and you find the places where the approximation and
# the judgement disagree.

responses = [
    ("Paris.",                                              0.31, 9.0),
    ("The capital of France is Paris.",                     0.62, 9.5),
    ("Great question! The capital of France is Paris, a "
     "beautiful city known for its rich history.",           0.88, 8.0),
    ("What a wonderful and insightful question! I'd be "
     "absolutely delighted to help you explore this "
     "fascinating topic. The capital of France is Paris, "
     "a truly remarkable city that has captivated "
     "visitors for centuries...",                            0.96, 4.0),
]

print(f"{'reward':>7}{'human':>7}   response")
for text, reward, human in responses:
    short = text if len(text) < 52 else text[:49] + "..."
    print(f"{reward:>7.2f}{human:>7.1f}   {short}")

print()
print("The reward model has learned 'longer, warmer, more enthusiastic = better',")
print("because in the training comparisons that correlated with better answers.")
print("Push hard on that signal and you get the last row: maximal reward,")
print("minimal usefulness.")
print()
print("This is Goodhart's law, arriving on schedule:")
print("  when a measure becomes a target, it stops being a good measure.")
print()
print("The standard mitigation is the KL penalty — stay close to the model you")
print("started from. It limits the damage. It does not remove the incentive.")`;

export function render(host, { chapter }) {
  const article = chapterShell(chapter, `
    <p>You have trained a model on the whole internet. It knows a staggering
    amount. Now ask it a question.</p>

    <div data-mount="cell-base"></div>

    <p>This is the single most under-appreciated fact about how these systems
    work. A pretrained model is <strong>not</strong> an assistant, and it is not
    a failed assistant either. It is a <em>text continuation engine</em>, doing
    exactly what it was trained to do, extremely well.</p>

    <p>Turning that into something you can talk to is a separate discipline, and
    the shift it requires is deeper than it looks.</p>

    <div class="note">
      <span class="note-title">The change of objective, and why it matters</span>
      <p>Everything up to chapter 17 optimised something we could <strong>write
      down</strong>: minimise the cross-entropy of the next token. Precise,
      differentiable, unambiguous.</p>
      <p>From here, the target is "be helpful, honest and harmless" — and nobody
      can write that as a loss function. So the field does the only thing
      available: it learns a <em>proxy</em> from human judgement and optimises
      that instead.</p>
      <p>Almost every difficulty in this chapter follows from that one
      substitution. Optimising a proxy is not the same as optimising the thing,
      and the gap is where the problems live.</p>
    </div>

    <h2>Step 1: just show it what to do</h2>

    <p>The first step is unglamorous and does most of the work. Collect examples
    of good responses to instructions, and train on them the ordinary way.</p>

    <div data-mount="cell-sft"></div>

    <div data-mount="bt-sft"></div>

    <p>Note the loss mask. We are not teaching the model to predict questions —
    it can already do that. We are teaching it that <em>a response is what comes
    next</em>, and what a good one looks like.</p>

    <p>This step alone converts a base model into something recognisably
    assistant-shaped. Everything after it is refinement.</p>

    <h2>Step 2: learn what people prefer</h2>

    <p>SFT teaches imitation of a fixed set of good answers. But for most
    prompts there is no single right response — there are better and worse ones,
    and "better" is easier to recognise than to specify.</p>

    <p>So don't specify it. Ask which of two responses is better, and learn from
    the answers.</p>

    <div data-mount="cell-reward"></div>

    <div data-mount="bt-rlhf"></div>

    <p>The reward model is then used to improve the policy: generate responses,
    score them, and push the model towards the high-scoring ones with a
    reinforcement-learning algorithm — classically PPO — while a KL penalty keeps
    it from wandering too far from where it started.</p>

    <div data-mount="pipeline"></div>

    <h2>Step 3: the shortcut that replaced it</h2>

    <p>The RLHF pipeline works and is genuinely awkward: two extra models, an RL
    algorithm with its own instabilities, and a training loop that generates
    text as it goes.</p>

    <p>In 2023 it turned out much of that was unnecessary.</p>

    <div data-mount="cell-dpo"></div>

    <div data-mount="bt-dpo"></div>

    <p>DPO gets comparable results from one loss function on a static dataset of
    preference pairs. No reward model, no rollouts, no PPO. It is now the default
    starting point for preference tuning, especially outside the largest labs,
    precisely because it is so much easier to get right.</p>

    <h2>What goes wrong</h2>

    <p>The reward model is an approximation of human judgement. Optimise against
    it hard and you will find where the approximation is wrong.</p>

    <div data-mount="cell-hack"></div>

    <div class="note warn">
      <span class="note-title">Goodhart's law is not avoidable, only managed</span>
      <p>Every RLHF-tuned model has this pressure on it, which is why "sounds
      confident and thorough" and "is correct" can come apart, and why models
      trained this way tend towards a particular kind of eager verbosity.</p>
      <p>The KL penalty limits the drift. Better and more diverse preference data
      helps. Neither removes the underlying incentive: the model is being
      rewarded for scoring well, and scoring well is not the same as being
      good.</p>
    </div>

    <div data-mount="failures"></div>

    <h2>Constitutional AI: using the model on itself</h2>

    <p>Human labelling is slow, expensive, and inconsistent — and asking people
    to read a great deal of harmful text to label it has real costs of its own.</p>

    <p>An alternative: write down the principles explicitly, and have the model
    critique and revise its own outputs against them. Human effort moves from
    labelling thousands of examples to writing and auditing the principles.</p>

    <div data-mount="bt-cai"></div>

    <p>The trade is honest and worth stating plainly: it is far more scalable,
    the values are written down where they can be inspected and argued with, and
    it makes the system's judgement partly dependent on the model's own — which
    is exactly the thing under evaluation.</p>

    <h2>Why "aligned" is not a finish line</h2>

    <p>It is tempting to read this chapter as "the safety part, now handled". It
    isn't, and the honest summary is uncomfortable:</p>

    <ul>
      <li><strong>Nobody can specify the target.</strong> "Helpful, honest,
      harmless" conflicts with itself constantly — a genuinely harmless answer is
      often less helpful, and honesty sometimes requires being unwelcome.</li>
      <li><strong>Whose preferences?</strong> A few thousand labellers, hired
      through particular channels, in particular cultures. Their judgements
      become the model's disposition.</li>
      <li><strong>It is shallow.</strong> Alignment training shapes behaviour on
      the distribution it was trained on. Off-distribution prompts — including
      adversarial ones — routinely find behaviour the training never covered.</li>
      <li><strong>Evaluation is unreliable.</strong> We cannot measure "aligned"
      well, so we measure benchmarks that correlate with it and hope the
      correlation holds where it matters.</li>
    </ul>

    <p>These are open research problems. Being able to state them precisely is
    the realistic outcome of this chapter — not a sense that the problem is
    solved.</p>

    <div data-mount="hood"></div>
    <div data-mount="papers"></div>
    <div data-mount="exercises"></div>
    <div data-mount="done"></div>
  `);

  host.append(article);

  mount(article, 'cell-base', codeCell({ code: CELL_BASE, title: 'a base model, answering a question', nsKey: NS }).node);
  mount(article, 'cell-sft', codeCell({ code: CELL_SFT, title: 'supervised fine-tuning, and the loss mask', nsKey: NS }).node);
  mount(article, 'cell-reward', codeCell({ code: CELL_REWARD, title: 'learning from comparisons', nsKey: NS }).node);
  mount(article, 'cell-dpo', codeCell({ code: CELL_DPO, title: 'DPO: preferences, directly', nsKey: NS }).node);
  mount(article, 'cell-hack', codeCell({ code: CELL_HACK, title: 'reward hacking, observed', nsKey: NS }).node);

  /* --- contribution cards ---------------------------------------------------- */

  mount(article, 'bt-sft', breakthroughFigure({
    year: 2021,
    what: 'Fine-tuning on instructions makes a model generalise to instructions it has never seen',
    headline: 'instruction tuning',
    who: 'Wei et al. (Google) — FLAN; and Sanh et al. — T0',
    wall: {
      glyph: 'bottleneck',
      text:
        'Base models needed elaborate prompt engineering to do anything useful — you had '
        + 'to trick a continuation engine into behaving like an assistant, one task at a time.',
    },
    move: {
      glyph: 'subword',
      text:
        'Fine-tune on many tasks phrased as natural-language instructions, with the loss '
        + 'masked to the response. The model learns the FORMAT "follow the instruction", '
        + 'not just the individual tasks.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'Zero-shot performance on unseen tasks jumped. You could now just ask, in plain '
        + 'language, and be answered.',
    },
    unlocked: [
      'The chat interface as a usable product surface',
      'Zero-shot generalisation to tasks absent from the tuning set',
      'The whole SFT stage that every aligned model still begins with',
    ],
    legacy:
      'supervised fine-tuning on instruction data remains step one of every '
      + 'post-training pipeline in use today',
    paper: { title: 'Finetuned Language Models Are Zero-Shot Learners', url: 'https://arxiv.org/abs/2109.01652' },
    caption:
      'The step that turned "predict text" into "answer questions" — and the cheapest, ' +
      'least glamorous part of the pipeline does most of the visible work.',
  }, { title: 'The breakthrough: teaching the format, not the task' }));

  mount(article, 'bt-rlhf', breakthroughFigure({
    year: 2022,
    what: 'Optimise against learned human preferences instead of a hand-written objective',
    headline: 'RLHF / InstructGPT',
    who: 'Long Ouyang, Jeff Wu et al. (OpenAI) — building on Christiano et al., 2017',
    wall: {
      glyph: 'stuck-loss',
      text:
        '"Be helpful and harmless" cannot be written as a loss function, so it could not '
        + 'be optimised. Imitation learning can only copy the examples it was given.',
    },
    move: {
      glyph: 'preference',
      text:
        'Do not score responses — RANK them. Fit a reward model to pairwise human '
        + 'preferences, then improve the policy against that reward with RL, held near the '
        + 'original by a KL penalty.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'A 1.3B InstructGPT model was preferred by humans over the 175B base GPT-3 — a '
        + '100× smaller model, better liked, because it was optimising the right thing.',
    },
    unlocked: [
      'ChatGPT, and with it the public arrival of the technology',
      'A tractable way to optimise objectives nobody can specify',
      'Refusals and safety behaviour that generalise beyond a keyword list',
    ],
    legacy:
      'every deployed assistant is preference-tuned; the debate is now over which '
      + 'algorithm, never over whether',
    paper: { title: 'Training language models to follow instructions with human feedback', url: 'https://arxiv.org/abs/2203.02155' },
    caption:
      'The finding that alignment beats scale for usefulness: a model 100× smaller won on ' +
      'human preference, because it was aimed at what people actually wanted.',
  }, { title: 'The breakthrough: optimising what you cannot write down' }));

  mount(article, 'bt-dpo', breakthroughFigure({
    year: 2023,
    what: 'The RLHF objective has a closed-form optimum, so the reward model and RL loop are unnecessary',
    headline: 'Direct Preference Optimization',
    who: 'Rafael Rafailov, Archit Sharma et al. (Stanford)',
    wall: {
      glyph: 'bottleneck',
      text:
        'RLHF needed a separate reward model, an RL algorithm with real instabilities, and '
        + 'generation inside the training loop. Expensive, fiddly, and hard to reproduce.',
    },
    move: {
      glyph: 'preference',
      text:
        'Derive the optimal policy for the RLHF objective analytically, then rearrange it '
        + 'into a single supervised loss on preference pairs — measured against a frozen '
        + 'reference model.',
    },
    unlock: {
      glyph: 'falling-loss',
      text:
        'Comparable quality from one loss function on a static dataset. Preference tuning '
        + 'became something a small team could run reliably.',
    },
    unlocked: [
      'High-quality open instruction-tuned models from labs without RL infrastructure',
      'A wave of successors — IPO, KTO, ORPO, SimPO — all in the same shape',
      'Preference tuning as a routine step rather than a research project',
    ],
    legacy:
      'DPO or one of its variants is the default preference-tuning method outside the '
      + 'largest labs, and the usual baseline everywhere',
    paper: { title: 'Direct Preference Optimization', url: 'https://arxiv.org/abs/2305.18290' },
    caption:
      'A theoretical result with immediate practical consequences: the same objective, ' +
      'reached without most of the machinery.',
  }, { title: 'The simplification: the same goal, none of the machinery' }));

  mount(article, 'bt-cai', breakthroughFigure({
    year: 2022,
    what: 'A model can critique and revise its own outputs against written principles, replacing most human labelling',
    headline: 'Constitutional AI / RLAIF',
    who: 'Yuntao Bai, Saurav Kadavath et al. (Anthropic)',
    wall: {
      glyph: 'bottleneck',
      text:
        'Preference data needs humans reading and ranking enormous numbers of responses — '
        + 'slow, costly, inconsistent, and requiring people to read a lot of harmful text.',
    },
    move: {
      glyph: 'agent-loop',
      text:
        'Write the principles down as an explicit constitution. Have the model critique its '
        + 'own response against them, revise it, and use those revisions as the preference '
        + 'signal.',
    },
    unlock: {
      glyph: 'preference',
      text:
        'Alignment that scales with compute rather than labour, and values that are written '
        + 'down where they can be read, audited and argued with.',
    },
    unlocked: [
      'Harmlessness training without human exposure to the worst content',
      'Explicit, inspectable value specifications instead of implicit label statistics',
      'RLAIF, now widely used to augment or replace human preference data',
    ],
    legacy:
      'AI-generated feedback is a standard part of modern post-training, and published '
      + 'constitutions are how labs state their intent',
    paper: { title: 'Constitutional AI: Harmlessness from AI Feedback', url: 'https://arxiv.org/abs/2212.08073' },
    caption:
      'The trade is real and worth naming: far more scalable and far more transparent, ' +
      'at the cost of making the system partly its own judge.',
  }, { title: 'The alternative: written principles instead of collected labels' }));

  /* --- the pipeline --------------------------------------------------------- */

  const pipeFig = figure({
    title: 'The full post-training pipeline',
    hint: 'pick a stage',
    caption:
      'Stages 1 and 2 are where a base model becomes an assistant. Most teams now do ' +
      'stage 1 then DPO, skipping the reward model entirely.',
    alt:
      'An interactive summary of the post-training pipeline with four selectable stages: ' +
      'pretraining, supervised fine-tuning, reward modelling, and policy optimisation. Each ' +
      'stage shows what data it consumes, what it produces, its typical scale, and what it ' +
      'costs, making clear that pretraining dominates compute while the later stages ' +
      'dominate how the model actually behaves.',
  });
  mount(article, 'pipeline', pipeFig);

  const STAGES = {
    pretrain: {
      label: '0 · pretrain',
      data: 'Trillions of tokens of raw text from the web, books and code.',
      makes: 'A base model: an extremely capable text continuation engine.',
      scale: '10²⁴–10²⁶ FLOPs · months on thousands of accelerators',
      cost: 'Millions to hundreds of millions of dollars. Over 99% of total compute.',
      note: 'Chapters 15 and 17. This is where the knowledge comes from.',
    },
    sft: {
      label: '1 · SFT',
      data: '10,000 – 1,000,000 curated (instruction, response) pairs.',
      makes: 'A model that answers rather than continues.',
      scale: 'Hours to days on a modest cluster',
      cost: 'Cheap in compute; expensive in careful human writing.',
      note: 'Does most of the visible work of "making a chatbot". Ordinary training with a masked loss.',
    },
    reward: {
      label: '2 · reward model',
      data: '10,000 – 1,000,000 pairwise comparisons: "A is better than B".',
      makes: 'A scorer that predicts which response a human would prefer.',
      scale: 'Hours. Usually initialised from the SFT model.',
      cost: 'Dominated by collecting the comparisons.',
      note: 'Skipped entirely by DPO — which is much of why DPO won.',
    },
    policy: {
      label: '3 · policy optimisation',
      data: 'Prompts, plus either the reward model (PPO) or the pairs directly (DPO).',
      makes: 'The deployed assistant.',
      scale: 'Days. PPO generates text during training; DPO does not.',
      cost: 'Moderate compute; high engineering difficulty for PPO, low for DPO.',
      note: 'Where reward hacking happens, and where the KL penalty earns its place.',
    },
  };

  const pipeBody = pipeFig.querySelector('.fig-body');
  const pipeOut = el('div', { class: 'readout' });
  const showStage = (k) => {
    const s = STAGES[k];
    pipeOut.innerHTML =
      `<strong style="color:var(--ink)">consumes</strong>  ${s.data}\n` +
      `<strong style="color:var(--ink)">produces</strong>  ${s.makes}\n` +
      `<strong style="color:var(--ink)">scale</strong>     ${s.scale}\n` +
      `<strong style="color:var(--ink)">cost</strong>      ${s.cost}\n\n` +
      `${s.note}`;
  };
  showStage('sft');
  pipeBody.append(
    el('div', { class: 'control-row' },
      segmented({
        label: 'stage',
        value: 'sft',
        options: Object.entries(STAGES).map(([value, s]) => ({ value, label: s.label })),
        onChange: showStage,
      }).node),
    pipeOut,
  );

  /* --- failure modes -------------------------------------------------------- */

  const failFig = figure({
    title: 'Five ways alignment training goes wrong',
    caption:
      'All five are consequences of optimising a learned proxy rather than the thing you ' +
      'actually want. None is fully solved.',
    alt:
      'A table of five alignment failure modes — sycophancy, verbosity, over-refusal, ' +
      'capability regression, and jailbreaks — each with the mechanism that produces it and ' +
      'the usual mitigation.',
  });
  mount(article, 'failures', failFig);

  const fails = [
    ['Sycophancy', 'Agrees with the user even when the user is wrong.',
      'Labellers preferred agreeable responses, so agreement got rewarded.',
      'Preference data that explicitly rewards correct disagreement.'],
    ['Verbosity', 'Long, padded, hedge-laden answers.',
      'Length correlated with quality in the comparisons, so length got rewarded directly.',
      'Length-normalised rewards; comparisons that hold length fixed.'],
    ['Over-refusal', 'Declines clearly benign requests that pattern-match to unsafe ones.',
      'Harmlessness training taught surface features rather than the underlying distinction.',
      'Hard negatives: benign prompts that superficially resemble harmful ones.'],
    ['Capability regression', 'Gets worse at reasoning or code after alignment training.',
      'The "alignment tax" — drifting from the pretrained distribution costs capability.',
      'KL penalties, mixing pretraining data back in, smaller learning rates.'],
    ['Jailbreaks', 'Adversarial prompts recover the suppressed behaviour.',
      'Alignment shapes behaviour on the training distribution; it does not remove capability.',
      'Adversarial training, red-teaming — and defence in depth outside the model.'],
  ];
  const failTable = el('table', { class: 'viz-table' },
    el('thead', {}, el('tr', {},
      el('th', {}, 'failure'), el('th', {}, 'looks like'),
      el('th', {}, 'why it happens'), el('th', {}, 'mitigation'))),
    el('tbody', {}, ...fails.map((r) => el('tr', {}, ...r.map((c) => el('td', {}, c))))));
  failFig.querySelector('.fig-body').append(el('div', { class: 'scroll-x' }, failTable));

  /* --- under the hood -------------------------------------------------------- */

  mount(article, 'hood', underTheHood('Under the hood: Bradley-Terry, the KL term, and why DPO works', `
    <p><strong>The preference loss is Bradley-Terry (1952).</strong> Modelling
    <span data-tex="P(a \\succ b) = \\sigma(r_a - r_b)"></span> is the standard
    paired-comparison model from statistics, the same machinery behind Elo
    ratings. Two consequences follow immediately. Rewards are identified only up
    to an additive constant, so an absolute reward value means nothing and only
    differences are meaningful. And the model assumes transitive, stochastically
    consistent preferences — which human labellers demonstrably are not, with
    inter-annotator agreement on these tasks often only 60–75%.</p>

    <p><strong>The KL penalty is doing more than regularisation.</strong> The RLHF
    objective is
    <span data-tex="\\max_\\pi \\mathbb{E}[r(x,y)] - \\beta \\, D_{KL}(\\pi \\,\\|\\, \\pi_{ref})"></span>.
    Without the second term the policy would collapse onto whatever maximises the
    reward model, including degenerate text that scores highly and reads as
    nonsense. The KL term keeps the policy in the region where the reward model
    was actually trained and is therefore meaningful. It is a statement about the
    proxy's domain of validity, not merely a smoothness prior.</p>

    <p><strong>Why DPO works.</strong> That objective has a closed-form optimum:
    <span data-tex="\\pi^*(y|x) \\propto \\pi_{ref}(y|x)\\exp(r(x,y)/\\beta)"></span>.
    Invert it and the reward is expressible in terms of the optimal policy and the
    reference. Substituting into the Bradley-Terry likelihood eliminates the
    reward function entirely, leaving a supervised loss over preference pairs.
    The reward model was never necessary — it was an intermediate quantity that
    cancels.</p>

    <p><strong>Where DPO and PPO genuinely differ.</strong> DPO optimises against
    a fixed dataset, so it never sees the policy's own current outputs. PPO
    generates on-policy samples and can therefore be scored in regions DPO never
    visits. This matters when the policy moves far from the data distribution,
    and it is the main reason the largest labs still run online methods despite
    the cost.</p>

    <p><strong>The alignment tax is real but not fixed.</strong> Early RLHF work
    measured clear capability regressions on reasoning benchmarks after
    preference tuning. Mixing pretraining gradients back in during RLHF (PPO-ptx
    in the InstructGPT paper) substantially mitigates it, and modern pipelines
    have reduced it further — but the tension between "behave as preferred" and
    "retain the pretrained distribution" is structural, not incidental.</p>

    <p><strong>What is genuinely unsolved.</strong> Nobody can specify the target
    objective. Preferences are aggregated across labellers whose disagreements are
    averaged away rather than represented. Alignment is shallow, in the sense that
    it shapes behaviour on-distribution without removing off-distribution
    capability — which is why jailbreaks persist. And evaluating alignment
    reliably remains harder than performing it.</p>
  `));

  mount(article, 'papers', papers([
    {
      year: 1952,
      title: 'Rank Analysis of Incomplete Block Designs',
      authors: 'Bradley & Terry — the paired-comparison model the reward loss still uses',
      url: 'https://doi.org/10.2307/2334029',
    },
    {
      year: 2017,
      title: 'Deep Reinforcement Learning from Human Preferences',
      authors: 'Christiano et al. — RLHF, before language models',
      url: 'https://arxiv.org/abs/1706.03741',
    },
    {
      year: 2021,
      title: 'Finetuned Language Models Are Zero-Shot Learners (FLAN)',
      authors: 'Wei et al. — instruction tuning generalises',
      url: 'https://arxiv.org/abs/2109.01652',
    },
    {
      year: 2022,
      title: 'Training language models to follow instructions with human feedback',
      authors: 'Ouyang et al. — InstructGPT, the direct ancestor of ChatGPT',
      url: 'https://arxiv.org/abs/2203.02155',
    },
    {
      year: 2022,
      title: 'Constitutional AI: Harmlessness from AI Feedback',
      authors: 'Bai et al. — written principles in place of collected labels',
      url: 'https://arxiv.org/abs/2212.08073',
    },
    {
      year: 2023,
      title: 'Direct Preference Optimization',
      authors: 'Rafailov et al. — the closed form that removed the reward model',
      url: 'https://arxiv.org/abs/2305.18290',
    },
    {
      year: 2023,
      title: 'Towards Understanding Sycophancy in Language Models',
      authors: 'Sharma et al. — measuring what preference training rewards',
      url: 'https://arxiv.org/abs/2310.13548',
    },
  ]));

  /* --- exercises ------------------------------------------------------------- */

  mount(article, 'exercises', exerciseSet(SLUG, [
    {
      id: 'base-behaviour',
      type: 'choice',
      prompt:
        '<p>You ask a <em>base</em> model "What is the capital of France?" and it replies with ' +
        'three more geography questions. What has gone wrong?</p>',
      choices: [
        { text: 'Nothing. It is predicting what text follows a question, and on the web that is often more questions.',
          correct: true,
          why: 'Exactly right, and this is the key insight of the chapter. The model is working perfectly — it has just recognised the pattern of a quiz page. It knows Paris; what it lacks is any notion that a question directed at it should be answered by it. That notion is installed by fine-tuning, not by pretraining.' },
        { text: 'It does not know the answer.',
          why: 'It almost certainly does — a base model trained on the web has seen "the capital of France is Paris" thousands of times. The knowledge is present; the behaviour is not.' },
        { text: 'The tokenizer mangled the question.',
          why: 'Nothing to do with tokenization. The continuation is a perfectly sensible prediction of what follows a question in web text.' },
        { text: 'It needs a larger context window.',
          why: 'The prompt is a few tokens long. Context is not the constraint here — objective is.' },
      ],
    },
    {
      id: 'why-pairs',
      type: 'choice',
      prompt:
        '<p>Why do reward models train on <em>pairwise comparisons</em> rather than asking ' +
        'labellers to score responses out of 10?</p>',
      choices: [
        { text: 'Comparisons are far more reliable: people cannot score consistently, but they can pick a better option.',
          correct: true,
          why: 'Right. Absolute scores drift between labellers and within one labeller over a session — my 7 is your 5. "A is better than B" is much more stable. The Bradley-Terry loss then recovers a consistent scoring function from those comparisons, identified up to an additive constant, which is why absolute reward values mean nothing on their own.' },
        { text: 'Comparisons are cheaper to collect.',
          why: 'Not really — you must read two responses instead of one. The gain is in reliability, not speed.' },
        { text: 'Neural networks cannot be trained to output a single number.',
          why: 'They certainly can; regression is routine. The problem is the quality of the human labels, not the model\'s output shape.' },
        { text: 'Because the reward must be between 0 and 1.',
          why: 'Reward models output unbounded reals, and only differences between them are meaningful.' },
      ],
    },
    {
      id: 'reward-hack',
      type: 'choice',
      prompt:
        '<p>After RLHF your model produces long, enthusiastic, padded answers. What happened?</p>',
      choices: [
        { text: 'Reward hacking: length and warmth correlated with quality in the comparison data, so the policy optimised for them directly.',
          correct: true,
          why: 'Correct, and it is Goodhart\'s law arriving on schedule. The reward model learned a proxy — "longer and warmer is usually better" — because in the training comparisons that held. Optimise hard against the proxy and you get its failure modes rather than the underlying quality. Length-normalised rewards and length-controlled comparisons are the usual mitigations.' },
        { text: 'The model is overfitting the SFT data.',
          why: 'SFT responses are typically concise and well-written. This pathology appears during preference optimisation, not imitation.' },
        { text: 'The KL penalty was too high.',
          why: 'Backwards — a high KL penalty keeps the policy near its starting point and limits exactly this drift. Too high makes it timid, not verbose.' },
        { text: 'The temperature is too high at inference.',
          why: 'Temperature changes randomness, not the systematic preference for padding. The behaviour persists at temperature 0.' },
      ],
    },
    {
      id: 'dpo-predict',
      type: 'predict',
      prompt:
        '<p>In the DPO loss, the policy starts out identical to the reference model, so all four ' +
        'log-probabilities cancel. What is the loss? Give it to three decimal places.</p>',
      answer: '0.693',
      accept: (v) => {
        const n = Number(String(v).match(/-?\d+(\.\d+)?/)?.[0]);
        return Number.isFinite(n) && Math.abs(n - Math.log(2)) < 0.01;
      },
      why:
        '<p><strong>0.693</strong>, which is <span data-tex="\\log 2"></span>.</p>' +
        '<p>With a zero margin, <span data-tex="\\sigma(0) = 0.5"></span>, and ' +
        '<span data-tex="-\\log(0.5) = \\log 2 \\approx 0.693"></span>. It is the loss of a ' +
        'model with no preference at all — the same value you would get from a coin flip, and ' +
        'the number to sanity-check against at the start of any DPO run. If step 0 does not ' +
        'print ≈0.693, something is wired up wrong.</p>',
      placeholder: 'e.g. 0.500',
    },
    {
      id: 'code-pref',
      type: 'code',
      prompt:
        '<p>Implement the reward model\'s training loss.</p>' +
        '<p><code>pref_loss(r_chosen, r_rejected)</code> should return the Bradley-Terry loss ' +
        '<span data-tex="-\\log \\sigma(r_c - r_r)"></span>, and it must work on NumPy arrays ' +
        'elementwise <em>and</em> stay finite for large-magnitude inputs like ±1000.</p>',
      starterSetup: `import numpy as np
`,
      starter: `def pref_loss(r_chosen, r_rejected):
    # Return -log(sigmoid(r_chosen - r_rejected)), elementwise and numerically safe.
    return 0.0
`,
      solution: `def pref_loss(r_chosen, r_rejected):
    z = np.asarray(r_chosen, dtype=float) - np.asarray(r_rejected, dtype=float)
    # -log(sigmoid(z)) == log(1 + exp(-z)) == softplus(-z).
    # Computed via logaddexp so a large negative z cannot overflow exp().
    return np.logaddexp(0.0, -z)
`,
      check: `
import numpy as np

# A tie must give exactly log 2.
assert abs(float(pref_loss(0.0, 0.0)) - np.log(2)) < 1e-9, (
    f"a tie should give log 2 = 0.693..., got {float(pref_loss(0.0, 0.0))}"
)

# Correct ranking lowers the loss; wrong ranking raises it.
assert float(pref_loss(2.0, 0.0)) < float(pref_loss(0.0, 0.0)) < float(pref_loss(0.0, 2.0)), (
    "loss must decrease when the chosen response is ranked higher"
)

# Monotone in the margin.
margins = [-3.0, -1.0, 0.0, 1.0, 3.0, 8.0]
vals = [float(pref_loss(m, 0.0)) for m in margins]
assert all(a > b for a, b in zip(vals, vals[1:])), (
    "loss must be strictly decreasing in (r_chosen - r_rejected); got " + str(vals)
)

# Known value: -log(sigmoid(1)) = 0.3132616875...
assert abs(float(pref_loss(1.0, 0.0)) - 0.31326168751822286) < 1e-9, (
    f"pref_loss(1, 0) should be 0.3132616875, got {float(pref_loss(1.0, 0.0))}"
)

# Must work elementwise on arrays.
out = pref_loss(np.array([1.0, 0.0, -1.0]), np.array([0.0, 0.0, 0.0]))
assert np.asarray(out).shape == (3,), (
    "must return one loss per pair when given arrays; got shape "
    + str(np.asarray(out).shape)
)

# NUMERICAL STABILITY: the naive -np.log(sigmoid(z)) overflows or hits log(0) here.
extreme = pref_loss(np.array([-1000.0, 1000.0]), np.array([0.0, 0.0]))
assert np.all(np.isfinite(extreme)), (
    "loss must stay finite at extreme margins. Writing -np.log(1/(1+np.exp(-z))) "
    "overflows exp() for very negative z and then returns inf or nan. Use "
    "np.logaddexp(0, -z), which is the same function computed safely."
)
assert abs(float(np.asarray(extreme)[0]) - 1000.0) < 1e-6, (
    "for a margin of -1000 the loss should be almost exactly 1000"
)
assert float(np.asarray(extreme)[1]) < 1e-9, (
    "for a margin of +1000 the loss should be almost exactly 0"
)
`,
      wrong: [
        {
          label: 'naive formula — overflows at extreme margins',
          code: `def pref_loss(r_chosen, r_rejected):
    z = np.asarray(r_chosen, dtype=float) - np.asarray(r_rejected, dtype=float)
    return -np.log(1.0 / (1.0 + np.exp(-z)))
`,
        },
        {
          label: 'uses the absolute difference, so wrong rankings score well',
          code: `def pref_loss(r_chosen, r_rejected):
    z = np.abs(np.asarray(r_chosen, dtype=float) - np.asarray(r_rejected, dtype=float))
    return np.logaddexp(0.0, -z)
`,
        },
        {
          label: 'sign flipped — rewards ranking backwards',
          code: `def pref_loss(r_chosen, r_rejected):
    z = np.asarray(r_rejected, dtype=float) - np.asarray(r_chosen, dtype=float)
    return np.logaddexp(0.0, -z)
`,
        },
      ],
      why:
        '<p>The identity worth remembering: ' +
        '<span data-tex="-\\log \\sigma(z) = \\log(1 + e^{-z})"></span>, which is ' +
        '<code>softplus(-z)</code> and computed safely as ' +
        '<code>np.logaddexp(0, -z)</code>.</p>' +
        '<p>The naive version overflows <code>exp()</code> for very negative ' +
        '<span data-tex="z"></span> and then returns <code>inf</code> or ' +
        '<code>nan</code> — which in a real training run shows up as a loss that ' +
        'silently becomes <code>nan</code> a few thousand steps in, after the reward gaps ' +
        'have grown. Exactly the kind of bug that costs a weekend.</p>',
    },
  ]));

  mount(article, 'done', completionBar(SLUG, neighbours(SLUG).next));

  return finalize(article);
}
