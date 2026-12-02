// line.mjs — per-line dynamic programming for nonogram rows/columns.
//
// A line is n cells with a clue (block lengths). We use a small automaton
// whose state is (completed blocks j, current run length r):
//   state (j, r): j blocks fully placed, currently inside block j with run r
//   (r = 0 means between blocks). Start state is (0,0); accept is (k,0).
// Transitions: placing 0 is allowed only when not mid-block; placing 1
// extends the current run (or starts the next block).
//
// lineSolve runs forward-backward over this automaton and returns exact
// per-cell marginals (probability the cell is filled, uniform over all
// feasible completions, optionally weighted by per-cell priors). A cell
// whose marginal is 0 or 1 (within epsilon) is forced, which is what the
// propagator needs; the marginals are also the raw material for belief
// propagation.
//
// projectLine returns the feasible binary pattern closest (Euclidean) to a
// real-valued vector, via a min-cost DP over (blocks placed, position) with
// prefix sums of squared errors. This is the projection operator used by
// the reflection-projection (Douglas-Rachford) search.

// ---------------------------------------------------------------------------
// Automaton construction
// ---------------------------------------------------------------------------

export function makeLine(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  let S = 0;
  for (let j = 0; j < k; j++) {
    off[j] = S;
    S += clue[j] + 1;
  }
  off[k] = S;
  S += 1; // accept state (k, 0)
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    const c = clue[j];
    for (let r = 0; r <= c; r++) {
      const s = off[j] + r;
      if (r === 0) {
        t0[s] = s; // stay between blocks
        t1[s] = s + 1; // start block j
      } else if (r < c) {
        t1[s] = s + 1; // extend run
      } else {
        t0[s] = off[j + 1]; // block complete -> next gap
      }
    }
  }
  t0[off[k]] = off[k]; // accept state loops on 0
  return { clue, k, S, off, t0, t1 };
}

// Work charged for one line solve: proportional to positions x states.
export function lineCost(line, n) {
  return n * line.S;
}

// ---------------------------------------------------------------------------
// Forward-backward marginals. Scratch buffers are module-level and grow on
// demand; all calls are sequential, so reuse is safe and deterministic.
// vals: Int8Array(n), -1 unknown / 0 / 1.
// priors: Float64Array(n) with P(cell = 1), or null for uniform.
// marg: Float64Array(n) output.
// Returns true iff the line is feasible under vals, false otherwise.
// ---------------------------------------------------------------------------

let _alpha = null;
let _beta = null;
let _scratchCap = 0;

function ensureScratch(n, S) {
  const need = (n + 1) * S;
  if (!_alpha || _scratchCap < need) {
    _alpha = new Float64Array(need);
    _beta = new Float64Array(need);
    _scratchCap = need;
  }
}

export function lineSolve(line, vals, priors, marg) {
  const { S, t0, t1, off, k, clue } = line;
  const n = vals.length;
  ensureScratch(n, S);
  const A = _alpha;
  const B = _beta;
  const accept = off[k];
  // A completion may also end with the last block finishing exactly at
  // the line's end (state (k-1, clue[k-1])), without a trailing 0.
  const accept2 = k > 0 ? off[k - 1] + clue[k - 1] : -1;

  // Forward pass, one normalised row per position.
  let cur = A.subarray(0, S);
  cur.fill(0);
  cur[0] = 1;
  for (let i = 0; i < n; i++) {
    const nxt = A.subarray((i + 1) * S, (i + 2) * S);
    nxt.fill(0);
    const v = vals[i];
    const w0 = priors ? 1 - priors[i] : 1;
    const w1 = priors ? priors[i] : 1;
    for (let s = 0; s < S; s++) {
      const av = cur[s];
      if (av === 0) continue;
      if (v !== 1) {
        const ns = t0[s];
        if (ns >= 0) nxt[ns] += av * w0;
      }
      if (v !== 0) {
        const ns = t1[s];
        if (ns >= 0) nxt[ns] += av * w1;
      }
    }
    let sum = 0;
    for (let s = 0; s < S; s++) sum += nxt[s];
    if (sum <= 0) return false; // no feasible completion
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) nxt[s] *= inv;
    cur = nxt;
  }
  // Feasible only if some mass ends in an accept state.
  if (cur[accept] <= 0 && (accept2 < 0 || cur[accept2] <= 0)) return false;

  // Backward pass; marginals are read off as we go.
  let browNext = B.subarray(n * S, (n + 1) * S);
  browNext.fill(0);
  browNext[accept] = 1;
  if (accept2 >= 0) browNext[accept2] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const arow = A.subarray(i * S, (i + 1) * S);
    const v = vals[i];
    const w0 = priors ? 1 - priors[i] : 1;
    const w1 = priors ? priors[i] : 1;
    let m0 = 0;
    let m1 = 0;
    for (let s = 0; s < S; s++) {
      const av = arow[s];
      if (av === 0) continue;
      if (v !== 1) {
        const ns = t0[s];
        if (ns >= 0) m0 += av * w0 * browNext[ns];
      }
      if (v !== 0) {
        const ns = t1[s];
        if (ns >= 0) m1 += av * w1 * browNext[ns];
      }
    }
    const tot = m0 + m1;
    marg[i] = tot > 0 ? m1 / tot : 0.5;
    const browCur = B.subarray(i * S, (i + 1) * S);
    browCur.fill(0);
    for (let s = 0; s < S; s++) {
      let b = 0;
      if (v !== 1) {
        const ns = t0[s];
        if (ns >= 0) b += w0 * browNext[ns];
      }
      if (v !== 0) {
        const ns = t1[s];
        if (ns >= 0) b += w1 * browNext[ns];
      }
      browCur[s] = b;
    }
    let sum = 0;
    for (let s = 0; s < S; s++) sum += browCur[s];
    if (sum > 0) {
      const inv = 1 / sum;
      for (let s = 0; s < S; s++) browCur[s] *= inv;
    }
    browNext = browCur;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Min-cost feasible pattern (projection). Scratch is module-level, reused.
// xs: Float64Array(n) real values; out: Uint8Array(n) receives 0/1.
// Returns the minimal squared distance.
// ---------------------------------------------------------------------------

let _g = null;
let _choice = null;
let _p0 = null;
let _p1 = null;
let _gCap = 0;
let _pCap = 0;

function ensureProjScratch(n, k) {
  const need = (k + 1) * (n + 1);
  if (!_g || _gCap < need) {
    _g = new Float64Array(need);
    _choice = new Uint8Array(need);
    _gCap = need;
  }
  if (!_p0 || _pCap < n + 1) {
    _p0 = new Float64Array(n + 1);
    _p1 = new Float64Array(n + 1);
    _pCap = n + 1;
  }
}

export function projectLine(line, xs, out) {
  const { clue, k } = line;
  const n = xs.length;
  ensureProjScratch(n, k);
  const W = n + 1;
  const g = _g;
  const ch = _choice;
  const p0 = _p0;
  const p1 = _p1;
  p0[0] = 0;
  p1[0] = 0;
  for (let i = 0; i < n; i++) {
    const x = xs[i];
    p0[i + 1] = p0[i] + x * x;
    const d = 1 - x;
    p1[i + 1] = p1[i] + d * d;
  }
  const INF = Infinity;
  // g[0][i] = cost of all zeros in first i cells.
  for (let i = 0; i <= n; i++) {
    g[i] = p0[i];
    ch[i] = 0;
  }
  for (let j = 1; j <= k; j++) {
    const c = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    g[base] = INF;
    ch[base] = 0;
    for (let i = 1; i <= n; i++) {
      // Cell i-1 empty.
      let best = g[base + i - 1] + xs[i - 1] * xs[i - 1];
      let useBlock = 0;
      if (i >= c) {
        let bc;
        if (i - c === 0) {
          bc = g[prev] + (p1[i] - p1[0]);
        } else {
          const x0 = xs[i - c - 1];
          bc = g[prev + i - c - 1] + x0 * x0 + (p1[i] - p1[i - c]);
        }
        if (bc < best) {
          best = bc;
          useBlock = 1;
        }
      }
      g[base + i] = best;
      ch[base + i] = useBlock;
    }
  }
  out.fill(0);
  let j = k;
  let i = n;
  while (j > 0 && i > 0) {
    if (ch[j * W + i] === 1) {
      const c = clue[j - 1];
      for (let t = i - c; t < i; t++) out[t] = 1;
      i = i - c - 1;
      j--;
    } else {
      i--;
    }
  }
  return g[k * W + n];
}

// ---------------------------------------------------------------------------
// Exact check: does a binary pattern satisfy the clue?
// ---------------------------------------------------------------------------

export function checkPattern(clue, pat, n) {
  let j = 0;
  let i = 0;
  const k = clue.length;
  while (i < n) {
    if (pat[i] === 0) {
      i++;
      continue;
    }
    if (j >= k) return false;
    let len = 0;
    while (i < n && pat[i] === 1) {
      len++;
      i++;
    }
    if (len !== clue[j]) return false;
    j++;
  }
  return j === k;
}
