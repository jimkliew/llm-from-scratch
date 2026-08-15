/* ---------------------------------------------------------------------------
   Sliders and toggles.

   Small wrappers, but they keep every chapter's controls consistent and
   properly labelled — each one is a real <input> with a real <label>, so
   keyboard and screen-reader users get the native behaviour for free.
   --------------------------------------------------------------------------- */

import { el, fmt } from './dom.js';

let uid = 0;
const nextId = (prefix) => `${prefix}-${++uid}`;

export function slider({
  label,
  min = 0,
  max = 1,
  step = 0.01,
  value = 0.5,
  format = (v) => fmt(v, 2),
  onInput = null,
}) {
  const id = nextId('slider');
  const valueEl = el('span', { class: 'val' }, format(value));

  const input = el('input', {
    type: 'range', id, min, max, step, value,
  });

  input.addEventListener('input', () => {
    const v = parseFloat(input.value);
    valueEl.textContent = format(v);
    onInput?.(v);
  });

  const node = el('div', { class: 'control' },
    el('label', { class: 'control-label', for: id },
      el('span', {}, label),
      valueEl),
    input);

  return {
    node,
    get value() { return parseFloat(input.value); },
    set value(v) {
      input.value = v;
      valueEl.textContent = format(parseFloat(input.value));
    },
  };
}

export function segmented({ label = null, options, value, onChange }) {
  const group = el('div', { class: 'seg', role: 'group', 'aria-label': label || 'options' });
  let current = value;

  const buttons = options.map((opt) => {
    const btn = el('button', {
      type: 'button',
      'aria-pressed': String(opt.value === current),
    }, opt.label);

    btn.addEventListener('click', () => {
      current = opt.value;
      buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i].value === current)));
      onChange?.(current);
    });
    group.append(btn);
    return btn;
  });

  const node = label
    ? el('div', { class: 'control', style: 'flex:0 0 auto' },
        el('span', { class: 'control-label' }, el('span', {}, label)),
        group)
    : group;

  return {
    node,
    get value() { return current; },
    set value(v) {
      current = v;
      buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(options[i].value === current)));
    },
  };
}

/** A row of controls. */
export function controlRow(...controls) {
  return el('div', { class: 'control-row' }, ...controls.map((c) => c.node || c));
}

/** A labelled button that does one thing. */
export function actionButton(label, onClick, { primary = false } = {}) {
  return el('button', {
    class: `btn ${primary ? 'primary' : ''} small`,
    type: 'button',
    onclick: onClick,
  }, label);
}
