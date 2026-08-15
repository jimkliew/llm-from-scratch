# LLMs from Scratch

An interactive course that takes you from **zero background** to understanding
how a large language model and an agent harness actually work — with real Python
you can edit and run in the browser, and visualizations of the math you can drag
around.

No prior knowledge assumed. No linear algebra, no calculus, no Python.

**[Read it →](#)** *(add your deployed URL here)*

---

## What makes it different

- **Real code, really running.** Every code box contains CPython compiled to
  WebAssembly ([Pyodide](https://pyodide.org)) with NumPy. Edit any line, press
  Run, watch the figure above it change. Nothing is faked or pre-rendered.
- **Pictures before formulas.** Every concept gets an interactive widget first;
  the notation shows up afterwards, once it has something to describe.
- **Depth on tap.** Each chapter has a collapsed *Under the hood* panel with the
  full derivations, for readers who want them.
- **It covers the harness.** Attention is well explained across the internet.
  The message protocol, tool schemas, the agent loop, and context management
  mostly are not. The last part of this course is about those.

## The course

| Part | Chapters |
|---|---|
| **Foundations** | vectors & the dot product · the neuron · networks · gradient descent · backpropagation |
| **Language** | tokenization · embeddings · next-token prediction |
| **Transformer** | attention · multi-head & masking · position · the block · **train one yourself** · sampling |
| **Assistant** | scaling & pretraining · instruction tuning & RLHF · inference, KV cache and cost |
| **Harness** | the message protocol · tools and the agent loop |

## Running it locally

```sh
npm install
npm run dev        # http://localhost:5173
```

Other scripts:

```sh
npm run build      # production build to dist/
npm run check      # parse every module (uses JavaScriptCore, no deps)
node tools/smoke.mjs   # render every chapter headlessly and report on it
```

## How it's built

Deliberately plain, because the source is part of the teaching material:

- **No framework.** Vanilla ES modules. Vite for the dev server and the
  production bundle; nothing in `src/` depends on it.
- **Python computes, JavaScript draws.** Rather than shipping matplotlib, a
  small `viz` module inside Python passes plain data to the canvas/SVG
  renderers in [`src/viz/`](src/viz). See [`src/core/pyodide.js`](src/core/pyodide.js).
- **Pyodide loads lazily.** Never on page boot — the page is interactive
  immediately, and the ~16 MB runtime is fetched in the background once the
  browser goes idle, then cached after the first visit. It is served from the
  site's own origin (staged out of node_modules by `tools/copy-pyodide.mjs`),
  so there is no CDN to drift or disappear.
- **One page, hash-routed chapters.** Each chapter is a dynamic import, so
  visitors only download the chapters they open.
- **Every figure has a text alternative** and every control is keyboard
  operable. The visualizations follow the light/dark theme by reading CSS custom
  properties at draw time.

```
src/
  core/      engine: router, editor, code cells, Pyodide, exercises, progress
  viz/       reusable visualizations (heatmaps, charts, the neuron, the plane…)
  chapters/  one module per chapter — prose plus wiring
  agent/     the in-browser filesystem, tools and agent-loop simulator
```

## Deploying

The site is static. Push to GitHub and import the repo at
[vercel.com/new](https://vercel.com/new) — Vercel detects Vite automatically and
redeploys on every push. Any static host works equally well.

## Contributing

Corrections to the explanations are especially welcome. If a chapter left you
confused, that's a bug — please open an issue saying where you got lost.

## License

Code is [MIT](LICENSE). Prose and figures are
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) — reuse them,
including commercially, as long as you credit and share alike.
