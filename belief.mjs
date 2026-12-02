// belief.mjs — sum-product belief propagation over the grid.
//
// One message round: every row and every column runs the line
// forward-backward DP (line.mjs) with the current cell beliefs as priors,
// producing per-line marginals. A cell's new belief is the odds-product of
// its row and column marginals (the loopy belief-propagation combination).
// Repeating a few rounds lets row and column information mix; the result
// ranks unknown cells by confidence |p - 0.5| for branching.
//
// Fixed cells keep their value as belief. Priors are clamped away from
// exactly 0/1 so no line is ever starved of a feasible completion.

import { lineSolve } from './line.mjs';

const PRIOR_LO = 0.002;
const PRIOR_HI = 0.998;

function clampPrior(p) {
  if (p < PRIOR_LO) return PRIOR_LO;
  if (p > PRIOR_HI) return PRIOR_HI;
  return p;
}

// Scratch, grown on demand. All calls are sequential.
let _rowVals = null;
let _colVals = null;
let _rowPrior = null;
let _colPrior = null;
let _rowMarg = null;
let _colMarg = null;
let _cap = 0;

function ensureScratch(n) {
  if (!_rowVals || _cap < n) {
    _rowVals = new Int8Array(n);
    _colVals = new Int8Array(n);
    _rowPrior = new Float64Array(n);
    _colPrior = new Float64Array(n);
    _rowMarg = new Float64Array(n);
    _colMarg = new Float64Array(n);
    _cap = n;
  }
}

// Compute beliefs in place.
//   W, H: grid size; grid: Int8Array(W*H), -1/0/1.
//   rowLines[i]: line object for row i; colLines[j]: for column j.
//   rounds: message-passing rounds.
//   beliefs: Float64Array(W*H), initialised to 0.5 (or the previous
//     beliefs, to warm-start); on return holds the combined beliefs.
//     Fixed cells are set to their value (0 or 1).
// Returns total work charged (sum of line costs over all rounds).
export function computeBeliefs(W, H, grid, rowLines, colLines, rounds, beliefs) {
  const N = W * H;
  const maxLen = W > H ? W : H;
  ensureScratch(maxLen);
  const rowVals = _rowVals;
  const colVals = _colVals;
  const rowPrior = _rowPrior;
  const colPrior = _colPrior;
  const rowMarg = _rowMarg;
  const colMarg = _colMarg;
  let work = 0;

  for (let round = 0; round < rounds; round++) {
    // Row messages.
    for (let r = 0; r < H; r++) {
      const off = r * W;
      for (let c = 0; c < W; c++) {
        rowVals[c] = grid[off + c];
        rowPrior[c] = clampPrior(beliefs[off + c]);
      }
      const line = rowLines[r];
      work += W * line.S;
      if (lineSolve(line, rowVals, rowPrior, rowMarg)) {
        for (let c = 0; c < W; c++) beliefs[off + c] = rowMarg[c];
      } else {
        // Infeasible under current priors should not happen (priors are
        // soft); keep the previous belief.
      }
    }
    // Column messages, combined into the belief in place.
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        colVals[r] = grid[r * W + c];
        colPrior[r] = clampPrior(beliefs[r * W + c]);
      }
      const line = colLines[c];
      work += H * line.S;
      if (lineSolve(line, colVals, colPrior, colMarg)) {
        for (let r = 0; r < H; r++) {
          const idx = r * W + c;
          const pr = beliefs[idx]; // row marginal (already combined in)
          const pc = colMarg[r];
          // Odds product of the two marginals.
          const a = pr * pc;
          const b = (1 - pr) * (1 - pc);
          const s = a + b;
          beliefs[idx] = s > 0 ? a / s : 0.5;
        }
      }
    }
    // Fixed cells keep their exact value.
    for (let i = 0; i < N; i++) {
      const v = grid[i];
      if (v >= 0) beliefs[i] = v;
    }
  }
  return work;
}

// Order the unknown cells by confidence, most confident first.
//   beliefs: Float64Array(N); grid: Int8Array(N).
//   reversed: tie-break by descending index instead of ascending (used by
//     the alternate restart mode to diversify the search order).
//   activity: optional Float64Array(N) of conflict activity; cells that
//     took part in recent contradictions are preferred slightly.
// Returns an array of cell indices (unknown cells only).
export function orderCells(beliefs, grid, reversed, activity) {
  const cells = [];
  let maxAct = 0;
  if (activity) {
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] < 0 && activity[i] > maxAct) maxAct = activity[i];
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] < 0) cells.push(i);
  }
  cells.sort((a, b) => {
    let ca = Math.abs(beliefs[a] - 0.5);
    let cb = Math.abs(beliefs[b] - 0.5);
    if (activity && maxAct > 0) {
      ca += 0.05 * (activity[a] / maxAct);
      cb += 0.05 * (activity[b] / maxAct);
    }
    if (cb !== ca) return cb - ca;
    return reversed ? b - a : a - b;
  });
  return cells;
}
