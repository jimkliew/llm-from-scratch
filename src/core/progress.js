/* ---------------------------------------------------------------------------
   Progress tracking.

   Deliberately local-only: no account, no server, no tracking. A learner's
   place in the course lives in their own browser and nowhere else.
   --------------------------------------------------------------------------- */

const KEY = 'lfs.progress.v1';

function read() {
  try {
    return JSON.parse(localStorage.getItem(KEY) || '{}');
  } catch {
    return {};
  }
}

function write(state) {
  try {
    localStorage.setItem(KEY, JSON.stringify(state));
  } catch {
    /* private browsing or full storage — progress simply won't persist */
  }
}

const listeners = new Set();
function emit() {
  for (const fn of listeners) {
    try { fn(); } catch (err) { console.error(err); }
  }
}

export function onProgressChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Chapters the learner has explicitly marked complete. */
export function isComplete(slug) {
  return Boolean(read().complete?.[slug]);
}

export function setComplete(slug, done = true) {
  const state = read();
  state.complete = state.complete || {};
  if (done) state.complete[slug] = Date.now();
  else delete state.complete[slug];
  write(state);
  emit();
}

export function completedCount() {
  return Object.keys(read().complete || {}).length;
}

/** Individual exercises, so a reload doesn't wipe someone's answers. */
export function exerciseState(slug, id) {
  return read().exercises?.[`${slug}/${id}`] ?? null;
}

export function setExerciseState(slug, id, value) {
  const state = read();
  state.exercises = state.exercises || {};
  state.exercises[`${slug}/${id}`] = value;
  write(state);
  emit();
}

/** Last chapter visited, used to offer "pick up where you left off". */
export function lastVisited() {
  return read().last || null;
}

export function setLastVisited(slug) {
  const state = read();
  state.last = slug;
  write(state);
}

export function resetAll() {
  try { localStorage.removeItem(KEY); } catch { /* ignore */ }
  emit();
}
