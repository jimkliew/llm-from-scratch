/* ---------------------------------------------------------------------------
   A small in-browser filesystem holding a small broken repository.

   This is not set dressing. The tools in tools.js genuinely read, search and
   edit these files, and the test runner genuinely executes the resulting Python
   in Pyodide. When the agent fixes the bug, the test passes because the code
   changed — not because a script said so.

   The bug is deliberately the kind that survives code review: the arithmetic
   looks plausible, the function is short, and the failing case is the one
   nobody thought about.
   --------------------------------------------------------------------------- */

const CART_PY = `"""A shopping cart with per-item and order-level discounts."""


class Cart:
    def __init__(self):
        self.items = []

    def add(self, name, price, qty=1):
        self.items.append({"name": name, "price": price, "qty": qty})

    def subtotal(self):
        return sum(item["price"] * item["qty"] for item in self.items)

    def apply_discount(self, subtotal, percent_off):
        """Reduce a subtotal by a percentage.

        percent_off is given as a whole number, so 20 means twenty percent off.
        """
        return subtotal * (percent_off / 100)

    def total(self, percent_off=0):
        sub = self.subtotal()
        if percent_off:
            return round(self.apply_discount(sub, percent_off), 2)
        return round(sub, 2)
`;

const TEST_CART_PY = `from cart import Cart


def test_subtotal():
    c = Cart()
    c.add("widget", 10.0, qty=2)
    c.add("gizmo", 5.5)
    assert c.subtotal() == 25.5


def test_total_without_discount():
    c = Cart()
    c.add("widget", 10.0, qty=2)
    assert c.total() == 20.0


def test_total_with_discount():
    c = Cart()
    c.add("widget", 100.0)
    # 20% off 100.00 should leave 80.00 to pay.
    assert c.total(percent_off=20) == 80.0


def test_full_discount_is_free():
    c = Cart()
    c.add("widget", 42.0)
    assert c.total(percent_off=100) == 0.0
`;

const README_MD = `# shopcart

A tiny shopping cart library.

## Running the tests

    python -m pytest tests/

## Known issue

Customers have reported that discount codes are charging them *more*
than the undiscounted price, not less. Two of the four tests fail.
`;

const PRICING_MD = `# Pricing rules

- \`percent_off\` is always a whole number: 20 means 20% off.
- A 100% discount must result in a total of exactly 0.00.
- Totals are rounded to 2 decimal places, at the very end.
`;

/** The repository as it ships: broken, with a failing test that says so. */
export function initialFiles() {
  return new Map([
    ['README.md', README_MD],
    ['docs/pricing.md', PRICING_MD],
    ['src/cart.py', CART_PY],
    ['tests/test_cart.py', TEST_CART_PY],
  ]);
}

/**
 * A minimal filesystem: a flat map of path -> contents, with directory
 * semantics derived from the path strings.
 */
export class FakeFS {
  constructor(files = initialFiles()) {
    this.files = new Map(files);
    this.initial = new Map(files);
    this.writes = [];
  }

  reset() {
    this.files = new Map(this.initial);
    this.writes = [];
  }

  exists(path) {
    return this.files.has(normalise(path));
  }

  read(path) {
    const p = normalise(path);
    if (!this.files.has(p)) {
      const near = this.closest(p);
      throw new FsError(
        `No such file: ${p}` + (near ? `. Did you mean ${near}?` : ''),
      );
    }
    return this.files.get(p);
  }

  write(path, content) {
    const p = normalise(path);
    this.writes.push({ path: p, before: this.files.get(p) ?? null, after: content });
    this.files.set(p, content);
    return content;
  }

  /** Directory listing, one level deep, directories marked with a slash. */
  list(dir = '') {
    const d = dir === '.' || dir === '/' ? '' : normalise(dir).replace(/\/$/, '');
    const prefix = d ? `${d}/` : '';
    const entries = new Set();

    for (const path of this.files.keys()) {
      if (!path.startsWith(prefix)) continue;
      const rest = path.slice(prefix.length);
      if (!rest) continue;
      const slash = rest.indexOf('/');
      entries.add(slash === -1 ? rest : `${rest.slice(0, slash)}/`);
    }

    if (entries.size === 0 && d && !this.exists(d)) {
      throw new FsError(`No such directory: ${d}`);
    }
    return [...entries].sort();
  }

  /** Every path in the repo, sorted. */
  paths() {
    return [...this.files.keys()].sort();
  }

  /** Substring or regex search across all files, returning path:line:text. */
  grep(pattern, { regex = false, ignoreCase = false, glob = null } = {}) {
    const re = regex
      // nosemgrep: javascript.lang.security.audit.detect-non-literal-regexp.detect-non-literal-regexp -- in-browser sandbox fs; pattern comes from the learner's own session
      ? new RegExp(pattern, ignoreCase ? 'i' : '')
      : null;
    const needle = ignoreCase ? pattern.toLowerCase() : pattern;
    const hits = [];

    for (const path of this.paths()) {
      if (glob && !matchGlob(path, glob)) continue;
      const lines = this.files.get(path).split('\n');
      lines.forEach((text, i) => {
        const hay = ignoreCase ? text.toLowerCase() : text;
        const found = re ? re.test(text) : hay.includes(needle);
        if (found) hits.push({ path, line: i + 1, text });
      });
    }
    return hits;
  }

  /** A unified-ish diff of everything that changed, for the summary panel. */
  diff() {
    const out = [];
    for (const [path, after] of this.files) {
      const before = this.initial.get(path);
      if (before === after) continue;
      out.push({ path, before: before ?? '', after, added: before === undefined });
    }
    return out;
  }

  /** Nearest existing path, so a typo produces a helpful error, not a dead end. */
  closest(path) {
    const base = path.split('/').pop();
    return this.paths().find((p) => p.endsWith(`/${base}`) || p === base) || null;
  }
}

export class FsError extends Error {}

function normalise(path) {
  return String(path).replace(/^\.?\//, '').replace(/\/+/g, '/').trim();
}

/** Enough glob for `*.py` and `src/*`, which is all the tools offer. */
function matchGlob(path, glob) {
  // nosemgrep: javascript.lang.security.audit.detect-non-literal-regexp.detect-non-literal-regexp -- glob is fully regex-escaped below
  const re = new RegExp(
    '^' + glob.split('*').map((s) => s.replace(/[.+?^${}()|[\]\\]/g, '\\$&')).join('.*') + '$',
  );
  return re.test(path) || re.test(path.split('/').pop());
}
