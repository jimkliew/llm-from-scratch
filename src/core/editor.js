/* ---------------------------------------------------------------------------
   A small Python editor: a transparent <textarea> layered over a syntax-
   highlighted <pre>.

   Why not CodeMirror or Monaco? This site has no build step, and a real editor
   library without a bundler is a lot of moving parts to hang a course on. The
   trade is worth it: this is ~200 readable lines, works offline, keeps the
   native mobile keyboard, and is itself a decent example of the kind of code
   the course is teaching people to read.
   --------------------------------------------------------------------------- */

import { el, esc } from './dom.js';

const KEYWORDS =
  'False|None|True|and|as|assert|async|await|break|class|continue|def|del|' +
  'elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|' +
  'not|or|pass|raise|return|try|while|with|yield';

const BUILTINS =
  'abs|all|any|bool|dict|enumerate|filter|float|format|getattr|hasattr|int|' +
  'isinstance|len|list|map|max|min|next|open|print|range|repr|reversed|round|' +
  'set|setattr|sorted|str|sum|tuple|type|zip|self';

// One pass, ordered so that comments and strings win over anything inside them.
// Exactly eight capture groups, matching the destructuring below.
const TOKENS = new RegExp(
  [
    '(#[^\\n]*)',                                              // 1 comment
    '("""[\\s\\S]*?"""|\'\'\'[\\s\\S]*?\'\'\')',               // 2 triple-quoted
    '("(?:\\\\.|[^"\\\\\\n])*"|\'(?:\\\\.|[^\'\\\\\\n])*\')',  // 3 string
    '(@[A-Za-z_]\\w*)',                                        // 4 decorator
    `\\b(${KEYWORDS})\\b`,                                     // 5 keyword
    `\\b(${BUILTINS})\\b`,                                     // 6 builtin
    '\\b(0[xXbBoO][0-9a-fA-F]+|\\d+\\.?\\d*(?:[eE][+-]?\\d+)?)\\b', // 7 number
    '([A-Za-z_]\\w*)(?=\\s*\\()',                              // 8 call
  ].join('|'),
  'g'
);

/** Turn Python source into highlighted HTML. */
export function highlightPython(src) {
  let out = '';
  let last = 0;
  TOKENS.lastIndex = 0;

  let m;
  while ((m = TOKENS.exec(src)) !== null) {
    out += esc(src.slice(last, m.index));
    const [text, comment, triple, str, dec, kw, bi, num, call] = m;

    if (comment) out += `<span class="tok-com">${esc(text)}</span>`;
    else if (triple || str) out += `<span class="tok-str">${esc(text)}</span>`;
    else if (dec) out += `<span class="tok-dec">${esc(text)}</span>`;
    else if (kw) out += `<span class="tok-kw">${esc(text)}</span>`;
    else if (bi) out += `<span class="tok-bi">${esc(text)}</span>`;
    else if (num) out += `<span class="tok-num">${esc(text)}</span>`;
    else if (call) out += `<span class="tok-fn">${esc(text)}</span>`;
    else out += esc(text);

    last = m.index + text.length;
  }
  out += esc(src.slice(last));
  return out;
}

const INDENT = '    ';

/**
 * Mount an editor.
 *
 * @param {string} initial  starting source
 * @param {object} opts     { onRun, onChange, minLines }
 * @returns {{ node, getValue, setValue, focus }}
 */
export function createEditor(initial = '', opts = {}) {
  const { onRun, onChange, minLines = 3 } = opts;

  const gutter = el('div', { class: 'ed-gutter', 'aria-hidden': 'true' });
  const pre = el('pre', { class: 'ed-pre', 'aria-hidden': 'true' });
  const ta = el('textarea', {
    class: 'ed-ta',
    spellcheck: 'false',
    autocapitalize: 'off',
    autocorrect: 'off',
    autocomplete: 'off',
    'aria-label': 'Editable Python code',
  });
  ta.value = initial;

  const inner = el('div', { class: 'ed-inner' }, pre, ta);
  const scroll = el('div', { class: 'ed-scroll' }, inner);
  const node = el('div', { class: 'ed' }, gutter, scroll);

  function paint() {
    const src = ta.value;
    // The trailing newline keeps the final (possibly empty) line rendered, so
    // the textarea and the <pre> stay exactly the same height.
    pre.innerHTML = highlightPython(src) + '\n';

    const lines = Math.max(src.split('\n').length, minLines);
    const nums = [];
    for (let i = 1; i <= lines; i++) nums.push(i);
    gutter.textContent = nums.join('\n');

    onChange?.(src);
  }

  /* --- editing behaviour ------------------------------------------------- */

  function replaceSelection(text, selectionOffset = text.length) {
    const { selectionStart: s, selectionEnd: e, value } = ta;
    ta.value = value.slice(0, s) + text + value.slice(e);
    ta.selectionStart = ta.selectionEnd = s + selectionOffset;
    paint();
  }

  function lineBoundsOfSelection() {
    const { value, selectionStart, selectionEnd } = ta;
    const start = value.lastIndexOf('\n', selectionStart - 1) + 1;
    let end = value.indexOf('\n', selectionEnd);
    if (end === -1) end = value.length;
    return { start, end };
  }

  function indentSelection(dedent) {
    const { start, end } = lineBoundsOfSelection();
    const block = ta.value.slice(start, end);
    const changed = block
      .split('\n')
      .map((line) => {
        if (!dedent) return INDENT + line;
        if (line.startsWith(INDENT)) return line.slice(INDENT.length);
        return line.replace(/^ {1,3}|^\t/, '');
      })
      .join('\n');

    const selStart = ta.selectionStart;
    const selEnd = ta.selectionEnd;
    const delta = changed.length - block.length;

    ta.value = ta.value.slice(0, start) + changed + ta.value.slice(end);
    ta.selectionStart = Math.max(start, selStart + (dedent ? -INDENT.length : INDENT.length));
    ta.selectionEnd = selEnd + delta;
    paint();
  }

  ta.addEventListener('keydown', (e) => {
    // Cmd/Ctrl+Enter runs, matching every notebook people have used.
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      onRun?.();
      return;
    }

    if (e.key === 'Tab') {
      // Escape hatch: Esc then Tab moves focus out, so keyboard users are
      // never trapped inside the editor.
      const collapsed = ta.selectionStart === ta.selectionEnd;
      e.preventDefault();
      if (collapsed && !e.shiftKey) replaceSelection(INDENT);
      else indentSelection(e.shiftKey);
      return;
    }

    if (e.key === 'Enter') {
      const { value, selectionStart } = ta;
      const lineStart = value.lastIndexOf('\n', selectionStart - 1) + 1;
      const line = value.slice(lineStart, selectionStart);
      const indent = (line.match(/^[ \t]*/) || [''])[0];
      const deeper = /:\s*$/.test(line) ? INDENT : '';
      e.preventDefault();
      replaceSelection('\n' + indent + deeper);
      return;
    }

    if (e.key === 'Escape') {
      // Let the next Tab leave the editor.
      ta.blur();
    }
  });

  ta.addEventListener('input', paint);

  // Keep the highlighted layer aligned when the textarea scrolls itself
  // (happens on very long single lines).
  ta.addEventListener('scroll', () => {
    scroll.scrollLeft = ta.scrollLeft;
  });

  paint();

  return {
    node,
    getValue: () => ta.value,
    setValue(v) { ta.value = v; paint(); },
    focus() { ta.focus(); },
  };
}
