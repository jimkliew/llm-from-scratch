/* ---------------------------------------------------------------------------
   Exercises.

   Three kinds, because three different things need checking:

     choice   — did you understand the idea?
     predict  — can you say what the code will do before running it?
     code     — can you actually make it work? (graded by running assertions
                against the learner's own namespace)

   Wrong answers always explain *why*. A quiz that only says "incorrect" has
   taught nobody anything.
   --------------------------------------------------------------------------- */

import { el, html, esc } from './dom.js';
import { createEditor } from './editor.js';
import { runPython, getPyodide, isReady } from './pyodide.js';
import { exerciseState, setExerciseState } from './progress.js';

export function exerciseSet(slug, items, { title = 'Exercises' } = {}) {
  const wrap = el('section', { class: 'exercise-set' });
  // Kept on the node so the offline checker can run every code exercise's
  // solution against its own assertions. Unused by the page itself.
  wrap.__items = items;

  const build = () => {
    for (const [i, item] of items.entries()) {
      const builder =
        item.type === 'choice' ? choiceExercise
        : item.type === 'predict' ? predictExercise
        : codeExercise;
      wrap.append(builder(slug, item, i + 1));
    }
  };

  /*
   * Reset clears the saved answers and rebuilds the exercises from scratch.
   *
   * Rebuilding rather than un-styling matters: a code exercise holds a live
   * editor with the learner's text in it, and the only reliable way to restore
   * the original starter is to construct a fresh one.
   */
  const reset = el('button', {
    class: 'ex-reset', type: 'button',
    title: 'Clear your answers for this chapter and start over',
    onclick: () => {
      if (!confirm(`Clear your answers for all ${items.length} exercises in this chapter?`)) return;
      for (const item of items) setExerciseState(slug, item.id, null);
      // Drop everything after the header, then rebuild.
      while (wrap.lastChild && wrap.lastChild !== head) wrap.removeChild(wrap.lastChild);
      build();
      head.scrollIntoView({ behavior: 'smooth', block: 'start' });
    },
  }, 'Reset answers');

  const head = el('div', { class: 'exercise-head' }, el('h2', {}, title), reset);
  wrap.append(head);
  build();
  return wrap;
}

/* --- multiple choice ------------------------------------------------------ */

function choiceExercise(slug, item, n) {
  const box = shell(item, n);
  const list = el('div', { class: 'ex-choices' });
  const feedback = el('div', { class: 'ex-feedback', hidden: true });

  const saved = exerciseState(slug, item.id);
  let answered = false;

  item.choices.forEach((choice, ci) => {
    const btn = el('button', { class: 'ex-choice', type: 'button' },
      el('span', { class: 'mark' }, String.fromCharCode(97 + ci) + '.'),
      el('span', {}, choice.text));

    btn.addEventListener('click', () => {
      if (answered) return;
      answered = true;
      reveal(ci);
      setExerciseState(slug, item.id, { chosen: ci, correct: !!choice.correct });
      if (choice.correct) box.classList.add('solved');
    });

    list.append(btn);
  });

  function reveal(chosen) {
    [...list.children].forEach((btn, ci) => {
      const c = item.choices[ci];
      if (c.correct) btn.dataset.state = 'correct';
      else if (ci === chosen) btn.dataset.state = 'wrong';
      btn.querySelector('.mark').textContent = c.correct ? '✓' : (ci === chosen ? '✗' : String.fromCharCode(97 + ci) + '.');
    });

    const c = item.choices[chosen];
    feedback.hidden = false;
    feedback.className = `ex-feedback ${c.correct ? 'good' : 'bad'}`;
    feedback.replaceChildren(html`${c.why || (c.correct ? 'Correct.' : 'Not quite.')}`);
  }

  if (saved) {
    answered = true;
    reveal(saved.chosen);
    if (saved.correct) box.classList.add('solved');
  }

  box.append(list, feedback);
  return box;
}

/* --- predict the output --------------------------------------------------- */

function predictExercise(slug, item, n) {
  const box = shell(item, n);
  const input = el('input', {
    class: 'text-input', type: 'text',
    placeholder: item.placeholder || 'your answer',
    'aria-label': 'Your prediction',
  });
  const check = el('button', { class: 'btn small', type: 'button' }, 'Check');
  const feedback = el('div', { class: 'ex-feedback', hidden: true });

  function grade() {
    const value = input.value.trim();
    if (!value) return;
    const ok = item.accept
      ? item.accept(value)
      : normalise(value) === normalise(String(item.answer));

    feedback.hidden = false;
    feedback.className = `ex-feedback ${ok ? 'good' : 'bad'}`;
    feedback.replaceChildren(html`
      ${ok ? '' : `<p>The answer is <code>${esc(item.answer)}</code>.</p>`}
      ${item.why || ''}`);
    if (ok) box.classList.add('solved');
    setExerciseState(slug, item.id, { value, correct: ok });
  }

  check.addEventListener('click', grade);
  input.addEventListener('keydown', (e) => { if (e.key === 'Enter') grade(); });

  const saved = exerciseState(slug, item.id);
  if (saved) { input.value = saved.value; grade(); }

  box.append(
    el('div', { style: 'display:flex;gap:.5rem;margin-top:.7rem;align-items:center' }, input, check),
    feedback,
  );
  return box;
}

const normalise = (s) => s.toLowerCase().replace(/\s+/g, ' ').replace(/[,]/g, '').trim();

/* --- write the code ------------------------------------------------------- */

function codeExercise(slug, item, n) {
  const box = shell(item, n);
  const editor = createEditor(item.starter || '', { onRun: () => grade() });
  const runBtn = el('button', { class: 'btn primary small', type: 'button' }, 'Check my answer');
  const solveBtn = item.solution
    ? el('button', { class: 'btn ghost small', type: 'button' }, 'Show solution')
    : null;
  const feedback = el('div', { class: 'ex-feedback', hidden: true });

  async function grade() {
    runBtn.disabled = true;
    runBtn.textContent = isReady() ? 'Checking…' : 'Starting Python…';
    feedback.hidden = true;

    try {
      const py = await getPyodide();
      const ns = py.globals.get('dict')();

      // The learner's code runs first, then the assertions run against whatever
      // it defined. Errors from each stage are reported differently, because
      // "your code crashed" and "your code ran but is wrong" need different help.
      const first = await runPython(item.starterSetup ? item.starterSetup + '\n' + editor.getValue() : editor.getValue(), { namespace: ns });
      if (!first.ok) {
        show(false, `<p>Your code raised an error:</p><pre>${esc(first.error)}</pre>`);
        return;
      }

      const verdict = await runPython(item.check, { namespace: ns });
      if (verdict.ok) {
        show(true, item.why || '<p>That works.</p>');
        box.classList.add('solved');
        setExerciseState(slug, item.id, { code: editor.getValue(), correct: true });
      } else {
        const msg = verdict.error.split('\n').filter(Boolean).pop() || verdict.error;
        show(false, `<p>Not yet — ${esc(stripAssert(msg))}</p>`);
        setExerciseState(slug, item.id, { code: editor.getValue(), correct: false });
      }
      ns.destroy?.();
    } catch (err) {
      show(false, `<p>${esc(err.message || String(err))}</p>`);
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = 'Check my answer';
    }
  }

  function show(ok, htmlText) {
    feedback.hidden = false;
    feedback.className = `ex-feedback ${ok ? 'good' : 'bad'}`;
    feedback.replaceChildren(html`${htmlText}`);
  }

  runBtn.addEventListener('click', grade);
  solveBtn?.addEventListener('click', () => {
    editor.setValue(item.solution);
    solveBtn.disabled = true;
    solveBtn.textContent = 'Solution shown';
  });

  const saved = exerciseState(slug, item.id);
  if (saved?.code) editor.setValue(saved.code);
  if (saved?.correct) box.classList.add('solved');

  box.append(
    el('div', { class: 'cell', style: 'margin:.8rem 0 .6rem' }, editor.node),
    el('div', { style: 'display:flex;gap:.5rem' }, runBtn, solveBtn),
    feedback,
  );
  return box;
}

function stripAssert(msg) {
  return msg.replace(/^AssertionError:?\s*/, '').trim() || 'the check did not pass.';
}

/* --- shared shell --------------------------------------------------------- */

function shell(item, n) {
  return el('div', { class: 'exercise' },
    el('div', { class: 'ex-head' },
      el('span', { class: 'ex-num' }, `Exercise ${n}`),
    ),
    el('div', { class: 'ex-prompt' }, html`${item.prompt}`),
  );
}
