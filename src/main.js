/* ---------------------------------------------------------------------------
   Boot.

   Deliberately small and synchronous-feeling: the page must be readable and
   interactive immediately. Nothing heavy (Pyodide, KaTeX typesetting) happens
   on this path.
   --------------------------------------------------------------------------- */

import { startRouter } from './core/router.js';
import { qs, notifyThemeChange } from './core/dom.js';
import { schedulePrefetch, onPyodideStatus } from './core/pyodide.js';

/* --- theme -------------------------------------------------------------- */

const THEME_KEY = 'lfs.theme';

function applyTheme(theme) {
  if (theme === 'light' || theme === 'dark') {
    document.documentElement.setAttribute('data-theme', theme);
  } else {
    document.documentElement.removeAttribute('data-theme');
  }
  notifyThemeChange();
}

function currentTheme() {
  const stored = localStorage.getItem(THEME_KEY);
  if (stored === 'light' || stored === 'dark') return stored;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function initTheme() {
  const stored = localStorage.getItem(THEME_KEY);
  if (stored) applyTheme(stored);

  qs('#theme-toggle')?.addEventListener('click', () => {
    const next = currentTheme() === 'dark' ? 'light' : 'dark';
    localStorage.setItem(THEME_KEY, next);
    applyTheme(next);
  });

  // Follow the OS if the learner has never expressed a preference.
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (!localStorage.getItem(THEME_KEY)) notifyThemeChange();
  });
}

/* --- Python status pill -------------------------------------------------- */

function initPyStatus() {
  const pill = qs('#py-status');
  const text = pill?.querySelector('.py-status-text');
  if (!pill) return;

  onPyodideStatus(({ state, detail }) => {
    if (state === 'idle') { pill.hidden = true; return; }
    pill.hidden = false;
    pill.dataset.state = state;
    if (!text) return;
    text.textContent =
      state === 'loading' ? (detail || 'Starting Python…')
      : state === 'ready' ? 'Python ready'
      : 'Python unavailable';
  });
}

/* --- go ------------------------------------------------------------------ */

initTheme();
initPyStatus();
startRouter();

// Warm the Python runtime in the background once the page has settled, so the
// first "Run" click usually costs nothing. This never blocks anything: if it
// hasn't finished when the learner clicks, they just see the loading state.
schedulePrefetch();
