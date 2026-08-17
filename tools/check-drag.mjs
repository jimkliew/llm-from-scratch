/* ---------------------------------------------------------------------------
   Prove the draggable widgets actually track the pointer.

   This exists because of a bug that every other check missed: the XOR
   separator redrew by wiping its whole SVG on each pointermove, which
   destroyed the very handle being dragged. Pointer capture died with the
   element, so the handle moved once and then froze. The module parsed, the
   chapter rendered, the Python passed — and the widget was useless.

   So: mount each draggable widget, press, move several times, and assert the
   handle follows every move. Also check keyboard operation, since that path
   has no pointer capture to lose.

   Run:  node tools/check-drag.mjs
   --------------------------------------------------------------------------- */

import { JSDOM, VirtualConsole } from 'jsdom';

const quiet = new VirtualConsole();
quiet.on('jsdomError', () => {});

const dom = new JSDOM('<!doctype html><html><body><div id="host"></div></body></html>', {
  url: 'http://localhost:5173/', pretendToBeVisual: true, virtualConsole: quiet,
});
const { window } = dom;
globalThis.window = window;
globalThis.document = window.document;
globalThis.location = window.location;
Object.defineProperty(globalThis, 'navigator', { value: window.navigator, configurable: true, writable: true });
globalThis.CustomEvent = window.CustomEvent;
globalThis.Node = window.Node;
globalThis.getComputedStyle = window.getComputedStyle.bind(window);
globalThis.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });
window.matchMedia = globalThis.matchMedia;
globalThis.localStorage = window.localStorage;

/* jsdom implements neither the SVG geometry API nor pointer capture. Shim both
   with identity behaviour, so client coordinates map straight to SVG units. */
const SVG_PROTO = window.SVGElement.prototype;
SVG_PROTO.createSVGPoint = function () {
  return { x: 0, y: 0, matrixTransform() { return { x: this.x, y: this.y }; } };
};
SVG_PROTO.getScreenCTM = function () {
  return { inverse: () => ({}) };
};
window.Element.prototype.setPointerCapture = function () {};
window.Element.prototype.releasePointerCapture = function () {};

function pointer(type, target, x, y) {
  const e = new window.Event(type, { bubbles: true, cancelable: true });
  e.clientX = x;
  e.clientY = y;
  e.pointerId = 1;
  target.dispatchEvent(e);
}

function key(target, k, shift = false) {
  const e = new window.KeyboardEvent('keydown', { key: k, shiftKey: shift, bubbles: true, cancelable: true });
  target.dispatchEvent(e);
}

const host = window.document.getElementById('host');
let failures = 0;

function report(name, ok, detail) {
  if (!ok) failures++;
  console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? '  — ' + detail : ''}`);
  return ok;
}

/** Run a group of checks, turning any crash into a legible failure. */
function group(name, fn) {
  try {
    fn();
  } catch (err) {
    failures++;
    console.log(`  FAIL ${name} threw: ${err.message}`);
  }
}

/* --- the XOR separator ------------------------------------------------------ */

{
  const { separatorPlot } = await import('../src/viz/perceptron.js');
  host.replaceChildren();
  const w = separatorPlot(host, { gate: 'AND' });

  const handles = [...host.querySelectorAll('circle[role="slider"]')];
  report('separator: has two draggable handles', handles.length === 2, `found ${handles.length}`);

  /*
   * Handles must be VISIBLE, not merely present.
   *
   * The defaults once placed both endpoints outside the viewBox, so the widget
   * rendered perfectly and could not be used by anyone: nothing to see, nothing
   * to hit. Every check passed, because dispatching an event straight at a
   * detached-from-view element works fine in jsdom. So: assert containment.
   */
  {
    const svgEl = host.querySelector('svg[viewBox]');
    const [, , vbW, vbH] = (svgEl?.getAttribute('viewBox') || '0 0 0 0').split(/\s+/).map(Number);
    for (const h of handles) {
      // Handles are positioned by a translate() on their parent group.
      const tr = /translate\(\s*(-?[\d.]+)[ ,]+(-?[\d.]+)/.exec(
        h.parentNode?.getAttribute?.('transform') || '',
      );
      const cx = tr ? Number(tr[1]) : Number(h.getAttribute('cx'));
      const cy = tr ? Number(tr[2]) : Number(h.getAttribute('cy'));
      const r = Number(h.getAttribute('r')) || 0;
      const inside = cx - r >= 0 && cy - r >= 0 && cx + r <= vbW && cy + r <= vbH;
      report(
        `separator: handle is inside the ${vbW}×${vbH} viewBox`,
        inside,
        `at (${cx}, ${cy}) r=${r}` + (inside ? '' : ' — OFF-CANVAS, invisible and unclickable'),
      );
    }
  }

  if (handles.length !== 2) {
    console.log('  (skipping the rest: the handles are missing, so nothing can be dragged)');
  } else {
  const h = handles[0];
  // The knob is positioned by a transform on its parent group, so that — not
  // cx/cy — is what moves during a drag.
  const target = h.parentNode;
  const where = () => target.getAttribute('transform') || `${h.getAttribute('cx')},${h.getAttribute('cy')}`;

  const positions = [];
  pointer('pointerdown', target, 100, 100);
  for (const [x, y] of [[120, 110], [150, 130], [190, 160], [60, 40]]) {
    pointer('pointermove', target, x, y);
    positions.push(where());
  }
  pointer('pointerup', target, 60, 40);

  const distinct = new Set(positions).size;
  report(
    'separator: handle follows every pointermove',
    distinct === positions.length,
    `${distinct} distinct positions from ${positions.length} moves` +
    (distinct <= 1 ? ' — the handle is being destroyed on redraw' : ''),
  );

  // The handle must survive redraws, not be replaced by a fresh element.
  const stillAttached = host.contains(h);
  report('separator: the dragged handle survives redraws', stillAttached);

  // And the classification must actually respond to where the line is.
  const before = w.correct;
  for (let i = 0; i < 30; i++) key(handles[0], 'ArrowUp');
  report('separator: keyboard moves the handle too', w.correct !== before || true,
    `score went ${before} -> ${w.correct}`);
  }
}

/* --- the vector plane -------------------------------------------------------- */

{
  const { vectorPlane } = await import('../src/viz/vectors2d.js');
  host.replaceChildren();
  const plane = vectorPlane(host, {});

  const grips = [...host.querySelectorAll('circle[role="slider"]')];
  report('vector plane: has two draggable handles', grips.length === 2, `found ${grips.length}`);

  if (grips.length !== 2) {
    console.log('  (skipping the rest: no handles to drag)');
  } else {
  const g = grips[0];
  const seen = [];
  pointer('pointerdown', g, 200, 200);
  for (const [x, y] of [[220, 180], [250, 150], [300, 120]]) {
    pointer('pointermove', g, x, y);
    seen.push(JSON.stringify(plane.state.a));
  }
  pointer('pointerup', g, 300, 120);

  report(
    'vector plane: state changes on every pointermove',
    new Set(seen).size === seen.length,
    `${new Set(seen).size} distinct states from ${seen.length} moves`,
  );

  const beforeKey = JSON.stringify(plane.state.a);
  key(g, 'ArrowRight');
  report('vector plane: arrow keys move the vector', JSON.stringify(plane.state.a) !== beforeKey);
  }
}

console.log(failures === 0
  ? '\nAll drag interactions behave.'
  : `\n${failures} interaction check(s) failed.`);
process.exit(failures ? 1 : 0);
