// reflect.mjs — Douglas-Rachford reflection-projection for nonograms.
//
// State is a real-valued grid x. Each round:
//   a = P_rows(x)      (nearest feasible row pattern, per row)
//   y = 2a - x         (reflect across the row set)
//   b = P_cols(y)      (nearest feasible column pattern, per column)
//   x <- x + lambda * (b - a)
// Divergence is the number of cells where the row and column projections
// disagree. Divergence 0 means a == b, a grid satisfying every clue.
// The best (lowest-divergence) pair of patterns seen is kept, because the
// near-solution completion stage starts from it.
//
// Cells fixed by root line propagation are clamped to their value every
// round; all other cells start at 0.5 (or from a supplied soft prior).

import { projectLine } from './line.mjs';

// Scratch, grown on demand. All calls are sequential.
let _x = null;
let _y = null;
let _rowPat = null;
let _colPat = null;
let _bestRow = null;
let _bestCol = null;
let _rowXs = null;
let _colXs = null;
let _colTmp = null;
let _capN = 0;
let _capL = 0;

function ensureScratch(N, L) {
  if (!_x || _capN < N) {
    _x = new Float64Array(N);
    _y = new Float64Array(N);
    _rowPat = new Uint8Array(N);
    _colPat = new Uint8Array(N);
    _bestRow = new Uint8Array(N);
    _bestCol = new Uint8Array(N);
    _capN = N;
  }
  if (!_rowXs || _capL < L) {
    _rowXs = new Float64Array(L);
    _colXs = new Float64Array(L);
    _colTmp = new Uint8Array(L);
    _capL = L;
  }
}

// Run the projection.
//   W, H, rowLines, colLines: as usual.
//   x0: Float64Array(N) initial real values.
//   fixed: Int8Array(N), -1 unknown / 0 / 1 (root-propagated cells).
//   opts: { rounds, lambda, stallRounds } — stallRounds stops the attempt
//     after that many rounds without improving the best divergence (0 to
//     disable).
// Returns { divergence, solved, rounds, rowPat, colPat } where rowPat and
// colPat are the best pair (Uint8Array(N), freshly copied); if solved,
// rowPat is the solution.
export function runProjection(W, H, rowLines, colLines, x0, fixed, opts) {
  const N = W * H;
  const L = W > H ? W : H;
  ensureScratch(N, L);
  const x = _x;
  const y = _y;
  const rowPat = _rowPat;
  const colPat = _colPat;
  const bestRow = _bestRow;
  const bestCol = _bestCol;
  const rowXs = _rowXs;
  const colXs = _colXs;
  const colTmp = _colTmp;

  x.set(x0);
  for (let i = 0; i < N; i++) {
    if (fixed[i] >= 0) x[i] = fixed[i];
  }

  const maxRounds = opts.rounds;
  const lambda = opts.lambda;
  const stallRounds = opts.stallRounds || 0;

  let bestDiv = Infinity;
  let sinceBest = 0;
  let solved = false;
  let rounds = 0;

  for (let r = 0; r < maxRounds; r++) {
    rounds = r + 1;
    // Row projection a = P_rows(x).
    for (let row = 0; row < H; row++) {
      const off = row * W;
      for (let c = 0; c < W; c++) rowXs[c] = x[off + c];
      projectLine(rowLines[row], rowXs.subarray(0, W), rowPat.subarray(off, off + W));
    }
    // Reflect: y = 2a - x.
    for (let i = 0; i < N; i++) y[i] = 2 * rowPat[i] - x[i];
    // Column projection b = P_cols(y).
    for (let col = 0; col < W; col++) {
      for (let row = 0; row < H; row++) colXs[row] = y[row * W + col];
      projectLine(colLines[col], colXs.subarray(0, H), colTmp);
      for (let row = 0; row < H; row++) colPat[row * W + col] = colTmp[row];
    }
    // Divergence: cells where the two projections disagree.
    let div = 0;
    for (let i = 0; i < N; i++) {
      if (rowPat[i] !== colPat[i]) div++;
    }
    if (div < bestDiv) {
      bestDiv = div;
      bestRow.set(rowPat);
      bestCol.set(colPat);
      sinceBest = 0;
    } else {
      sinceBest++;
    }
    if (div === 0) {
      solved = true;
      break;
    }
    if (stallRounds > 0 && sinceBest >= stallRounds) break;
    // Douglas-Rachford step with relaxation.
    for (let i = 0; i < N; i++) {
      x[i] = x[i] + lambda * (colPat[i] - rowPat[i]);
    }
    for (let i = 0; i < N; i++) {
      if (fixed[i] >= 0) x[i] = fixed[i];
    }
  }

  return {
    divergence: bestDiv,
    solved,
    rounds,
    rowPat: bestRow.slice(),
    colPat: bestCol.slice(),
  };
}

// Initial real values from a (partial) grid: determined cells get a soft
// prior near their value, unknown cells 0.5.
export function initFromGrid(grid, N) {
  const x0 = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const v = grid[i];
    x0[i] = v === 1 ? 0.9 : v === 0 ? 0.1 : 0.5;
  }
  return x0;
}

// Flat 0.5 start (only the fixed mask distinguishes cells).
export function initFlat(N) {
  const x0 = new Float64Array(N);
  x0.fill(0.5);
  return x0;
}
