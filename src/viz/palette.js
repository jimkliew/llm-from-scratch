/* ---------------------------------------------------------------------------
   Colour helpers for the visualisations.

   Every colour is read from the CSS custom properties at draw time, so the
   figures follow the light/dark theme without keeping a second palette in JS.
   --------------------------------------------------------------------------- */

import { token } from '../core/dom.js';

/** '#1a2b3c' -> [26, 43, 60] */
export function hexToRgb(hex) {
  const h = hex.replace('#', '').trim();
  const full = h.length === 3 ? h.split('').map((c) => c + c).join('') : h;
  const n = parseInt(full, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export function rgbToCss([r, g, b], alpha = 1) {
  return alpha >= 1 ? `rgb(${r} ${g} ${b})` : `rgb(${r} ${g} ${b} / ${alpha})`;
}

function mix(a, b, t) {
  return [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t));
}

/** The sequential ramp used for attention maps, weights and gradients. */
export function heatRamp() {
  return ['--heat-0', '--heat-1', '--heat-2', '--heat-3', '--heat-4', '--heat-5']
    .map((name) => hexToRgb(token(name, '#888888')));
}

/**
 * Build a value -> css colour function over [lo, hi].
 * `diverging` centres the ramp on zero, which is what you want for weights and
 * gradients (negative and positive read differently); the default sequential
 * ramp is right for probabilities and attention.
 */
export function colorScale(lo, hi, { diverging = false } = {}) {
  if (diverging) {
    const neg = hexToRgb(token('--c4', '#c24c68'));
    const mid = hexToRgb(token('--surface-2', '#eeeeee'));
    const pos = hexToRgb(token('--c1', '#218c84'));
    const bound = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    return (v) => {
      const t = Math.max(-1, Math.min(1, v / bound));
      return rgbToCss(t < 0 ? mix(mid, neg, -t) : mix(mid, pos, t));
    };
  }

  const ramp = heatRamp();
  const span = hi - lo || 1;
  return (v) => {
    const t = Math.max(0, Math.min(1, (v - lo) / span));
    const scaled = t * (ramp.length - 1);
    const i = Math.min(ramp.length - 2, Math.floor(scaled));
    return rgbToCss(mix(ramp[i], ramp[i + 1], scaled - i));
  };
}

/** Pick a legible text colour for a filled cell. */
export function contrastInk(cssColor) {
  const m = cssColor.match(/\d+/g);
  if (!m) return token('--ink', '#000');
  const [r, g, b] = m.map(Number);
  // Rec. 601 luma is good enough for choosing black-or-white on a swatch.
  const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  return luma > 0.6 ? '#101418' : '#F7F7F5';
}

/** The categorical series colours, in order. */
export function series(i) {
  const names = ['--c1', '--c2', '--c3', '--c4', '--c5', '--c6'];
  return token(names[i % names.length], '#666');
}
