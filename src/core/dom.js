/* ---------------------------------------------------------------------------
   Tiny DOM helpers.

   Chapters are authored as template-literal HTML because that reads far closer
   to the finished page than nested function calls do — this site is meant to be
   readable by the people learning from it.
   --------------------------------------------------------------------------- */

/** Escape a value for safe interpolation into markup. */
export function esc(value) {
  return String(value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

/**
 * Tagged template that builds a DocumentFragment.
 *
 *   const frag = html`<p>Hello ${name}</p>`;
 *
 * Interpolated values are inserted as-is (all content here is authored, not
 * user-supplied). Wrap anything dynamic in esc() yourself. Arrays are joined,
 * which makes list rendering read naturally:
 *
 *   html`<ul>${items.map(i => `<li>${esc(i)}</li>`)}</ul>`
 */
export function html(strings, ...values) {
  let out = '';
  strings.forEach((chunk, i) => {
    out += chunk;
    if (i < values.length) {
      const v = values[i];
      out += Array.isArray(v) ? v.join('') : (v ?? '');
    }
  });
  const tpl = document.createElement('template');
  tpl.innerHTML = out.trim();
  return tpl.content;
}

/** Create an element with attributes and children in one call. */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
    else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else if (k === 'dataset') Object.assign(node.dataset, v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

/** Same idea as el(), for SVG. */
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

export const qs = (sel, root = document) => root.querySelector(sel);
export const qsa = (sel, root = document) => [...root.querySelectorAll(sel)];

/** Read a CSS custom property off the document root (so viz follows the theme). */
export function token(name, fallback = '') {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

/** Run fn now and again whenever the colour theme changes. */
const themeListeners = new Set();
export function onThemeChange(fn) {
  themeListeners.add(fn);
  return () => themeListeners.delete(fn);
}
export function notifyThemeChange() {
  for (const fn of themeListeners) {
    try { fn(); } catch (err) { console.error('theme listener failed', err); }
  }
}

/** Debounce, used by resize handlers in the visualisations. */
export function debounce(fn, ms = 120) {
  let t;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

/** Format a number for on-screen readouts: short, aligned, never "0.30000000004". */
export function fmt(n, places = 2) {
  if (!Number.isFinite(n)) return String(n);
  const s = n.toFixed(places);
  return s === '-' + (0).toFixed(places) ? (0).toFixed(places) : s;
}
