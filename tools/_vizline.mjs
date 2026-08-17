import { JSDOM, VirtualConsole } from 'jsdom';
const quiet = new VirtualConsole(); quiet.on('jsdomError', () => {});
const dom = new JSDOM('<!doctype html><body><div id="h"></div>', { url:'http://localhost:5173/', pretendToBeVisual:true, virtualConsole:quiet });
globalThis.window = dom.window; globalThis.document = dom.window.document;
Object.defineProperty(globalThis,'navigator',{value:dom.window.navigator,configurable:true});
globalThis.getComputedStyle = dom.window.getComputedStyle.bind(dom.window);
globalThis.matchMedia = () => ({matches:false,addEventListener(){},removeEventListener(){}});
dom.window.matchMedia = globalThis.matchMedia;
globalThis.localStorage = dom.window.localStorage;
globalThis.Node = dom.window.Node;
globalThis.CustomEvent = dom.window.CustomEvent;

const { makeVizSink } = await import('../src/core/viz-bridge.js');
const host = document.getElementById('h');
const sink = makeVizSink(host);

// Exactly the shape ch03 sends.
const z = Array.from({length: 60}, (_, i) => -4 + i*8/59);
sink('line', {
  series: [
    { label: 'sigmoid', values: z.map(v => 1/(1+Math.exp(-v))) },
    { label: 'tanh',    values: z.map(v => Math.tanh(v)) },
    { label: 'relu',    values: z.map(v => Math.max(0,v)) },
  ],
  title: 'the three activations you will actually meet',
  xlabel: 'z',
});

const svg = host.querySelector('svg');
const polys = [...host.querySelectorAll('polyline,path')].filter(p => (p.getAttribute('points')||p.getAttribute('d')||'').length > 20);
const text = host.textContent;
console.log('curves drawn :', polys.length);
console.log('legend       :', text.replace(/\s+/g,' ').slice(0,160));
const bad = text.includes('[object Object]') || text.includes('NaN');
console.log(polys.length === 3 && !bad ? '\nPASS — three named curves, no [object Object]' : '\nFAIL');
process.exit(polys.length === 3 && !bad ? 0 : 1);
