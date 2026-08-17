import { JSDOM, VirtualConsole } from 'jsdom';
const q = new VirtualConsole(); q.on('jsdomError', () => {});
const dom = new JSDOM('<div id=h></div>', { pretendToBeVisual: true, virtualConsole: q });
globalThis.window = dom.window;
globalThis.document = dom.window.document;
globalThis.Node = dom.window.Node;
globalThis.CustomEvent = dom.window.CustomEvent;
Object.defineProperty(globalThis, 'navigator', { value: dom.window.navigator, configurable: true });
globalThis.getComputedStyle = dom.window.getComputedStyle.bind(dom.window);

const { xorTrainer } = await import('/Users/jim/Desktop/Projects/llm-from-scratch/src/viz/xorlab.js');
const host = document.getElementById('h');
let solved = 0; const steps = [];
for (let seed = 1; seed <= 12; seed++) {
  const t = xorTrainer(host, {});
  t.reset(seed, 2);
  let n = 0, l = 1;
  while (n < 8000 && l > 0.02) { t.step(200); n += 200; l = t.info.history.at(-1); }
  const ok = l < 0.02;
  if (ok) { solved++; steps.push(n); }
  console.log('seed', String(seed).padStart(2), 'loss', l.toFixed(4), ok ? `solved in ~${n} steps` : 'STUCK');
}
steps.sort((a, b) => a - b);
console.log(`\nsolved ${solved} of 12; median ${steps[Math.floor(steps.length / 2)]} steps`);
