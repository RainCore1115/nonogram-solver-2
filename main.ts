// main.ts — deterministic nonogram solver for make.fun.
//
// Pipeline per puzzle (all budgets counted in abstract work units, never
// wall-clock, so two runs are byte-identical):
//   1. Line propagation (DP forced cells) to a fixpoint.
//   2. Small residual -> belief-guided exact backtracking search.
//   3. Reflection-projection (Douglas-Rachford) to push a large puzzle
//      near a solution; if the row/column projections nearly agree,
//      complete the near-solution by fixing consistent cells and solving
//      each residual connected component exactly.
//   4. Belief-propagation-guided backtracking search, in batches; on
//      stage exhaustion, restart cold with different message rounds and
//      reversed tie-breaking (independent restart state).
//   5. Warm projection seeded from the deepest partial grid found.
// The whole set shares one global work budget; puzzles are first given a
// size-proportional share, and after the first pass the leftover budget is
// recycled into the puzzles that are still unsolved (each still capped
// per-puzzle), restarting them from the root fixpoint with fresh state.
//
// Usage: MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// Input dir holds i001..i010/puzzle.txt; output is <id>/solution.txt.

import { readFileSync, readdirSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { makeLine, lineSolve, projectLine, checkPattern } from './line.mjs';
import { computeBeliefs, orderCells } from './belief.mjs';
import { runProjection, initFromGrid, initFlat } from './reflect.mjs';

// ---------------------------------------------------------------------------
// Tunable constants (work units)
// ---------------------------------------------------------------------------
const GLOBAL_BUDGET = 63_000_000;
const PER_PUZZLE_CAP = 24_000_000;
const PROJ_ROUNDS_1 = 3000;
const PROJ_LAMBDA_1 = 1.0;
const PROJ_ROUNDS_2 = 3000;
const PROJ_LAMBDA_2 = 0.85;
const PROJ_STALL = 400; // stop a projection attempt after this many rounds
// without improving the best divergence
const COMPLETE_DIV_MAX = 200; // try completion when divergence <= this
const TRY_COMPLETE_CAP = 10_000_000; // max work spent on one completion attempt
const SKIP_PROJ2_DIV = 64; // skip 2nd projection when 1st divergence > this
const BP_ROUNDS = 4;
const BP_REFRESH = 12; // decisions between belief refreshes
const SMALL_UNKNOWN = 400; // residual at/below this goes straight to search
const RECYCLE_MIN_GRANT = 200_000;
const EPS_FORCED = 1e-9;
const DEBUG = process.env.NONO_DEBUG === '1';
function dbg(...args: unknown[]): void {
  if (DEBUG) console.error(...args);
}

// ---------------------------------------------------------------------------
// Work budget (deterministic: counted, never clocked)
// ---------------------------------------------------------------------------
class Work {
  limit: number;
  used = 0;
  constructor(limit: number) {
    this.limit = limit;
  }
  get remaining(): number {
    return this.limit - this.used;
  }
  get done(): boolean {
    return this.used >= this.limit;
  }
  charge(n: number): boolean {
    this.used += n;
    return this.used < this.limit;
  }
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------
interface Puzzle {
  id: string;
  W: number;
  H: number;
  N: number;
  rowClues: number[][];
  colClues: number[][];
  rowLines: any[];
  colLines: any[];
}

function parsePuzzle(id: string, path: string): Puzzle {
  const text = readFileSync(path, 'utf8');
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const rowClues: number[][] = [];
  const colClues: number[][] = [];
  let p = 1;
  for (let r = 0; r < H; r++) {
    const s = (lines[p++] ?? '').trim();
    rowClues.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  for (let c = 0; c < W; c++) {
    const s = (lines[p++] ?? '').trim();
    colClues.push(s === '' ? [] : s.split(/\s+/).map(Number));
  }
  const rowLines = rowClues.map(makeLine);
  const colLines = colClues.map(makeLine);
  return { id, W, H, N: W * H, rowClues, colClues, rowLines, colLines };
}

// ---------------------------------------------------------------------------
// Searcher: grid + trail + propagation queue.
// Line ids: 0..H-1 rows, H..H+W-1 columns. An optional lineMask restricts
// propagation to a subset of lines (component completion).
// ---------------------------------------------------------------------------
class Searcher {
  W: number;
  H: number;
  N: number;
  rowLines: any[];
  colLines: any[];
  grid: Int8Array;
  trail: number[] = [];
  decided = 0;
  queue: Int32Array;
  qCap: number;
  qHead = 0;
  qTail = 0;
  inQ: Uint8Array;
  lineMask: Uint8Array | null;
  marg: Float64Array;
  colVals: Int8Array;
  activity: Float64Array;
  // Work charged by one full belief-propagation round over all lines.
  lineCostTotal = 0;

  constructor(puz: Puzzle, grid: Int8Array, lineMask: Uint8Array | null) {
    this.W = puz.W;
    this.H = puz.H;
    this.N = puz.N;
    this.rowLines = puz.rowLines;
    this.colLines = puz.colLines;
    this.grid = grid;
    this.lineMask = lineMask;
    // Circular queue: at most H+W lines are ever queued at once (inQ
    // guarantees uniqueness), so H+W+1 slots suffice.
    this.qCap = this.H + this.W + 1;
    this.queue = new Int32Array(this.qCap);
    this.inQ = new Uint8Array(this.H + this.W);
    const L = Math.max(this.W, this.H);
    this.marg = new Float64Array(L);
    this.colVals = new Int8Array(this.H);
    this.activity = new Float64Array(this.N);
    for (let i = 0; i < this.N; i++) if (grid[i] >= 0) this.decided++;
    for (let r = 0; r < this.H; r++) this.lineCostTotal += this.W * this.rowLines[r].S;
    for (let c = 0; c < this.W; c++) this.lineCostTotal += this.H * this.colLines[c].S;
  }

  enqueueLine(id: number): void {
    if (this.lineMask && !this.lineMask[id]) return;
    if (this.inQ[id]) return;
    this.inQ[id] = 1;
    this.queue[this.qTail] = id;
    this.qTail = (this.qTail + 1) % this.qCap;
  }

  enqueueCell(cell: number): void {
    this.enqueueLine(Math.floor(cell / this.W));
    this.enqueueLine(this.H + (cell % this.W));
  }

  enqueueAll(): void {
    for (let id = 0; id < this.H + this.W; id++) this.enqueueLine(id);
  }

  assign(cell: number, v: number): void {
    this.grid[cell] = v;
    this.trail.push(cell);
    this.decided++;
    this.enqueueCell(cell);
  }

  undoTo(cp: number): void {
    // Every checkpoint is taken at a propagation fixpoint (the queue is
    // drained before a guess), so restoring one returns the grid to a
    // fixpoint: no line needs reprocessing, and the pending queue (which
    // holds lines of the abandoned branch) is simply dropped. Enqueuing
    // the undone cells' lines here would re-solve lines that are already
    // at their fixpoint — pure waste, and the dominant cost of search.
    while (this.trail.length > cp) {
      const cell = this.trail.pop()!;
      this.grid[cell] = -1;
      this.decided--;
    }
    this.qHead = 0;
    this.qTail = 0;
    this.inQ.fill(0);
  }

  // Back to a checkpoint and drop the pending queue (used only when the
  // grid is exactly the root fixpoint again, so no line needs work).
  resetTo(cp: number): void {
    this.undoTo(cp);
    this.qHead = 0;
    this.qTail = 0;
    this.inQ.fill(0);
  }

  // Process one line. Returns 0 ok, 1 contradiction, 2 budget.
  processLine(id: number, work: Work): number {
    const { W, H, grid } = this;
    if (id < H) {
      const line = this.rowLines[id];
      const off = id * W;
      const vals = grid.subarray(off, off + W);
      if (!lineSolve(line, vals, null, this.marg)) return 1;
      if (!work.charge(W * line.S)) return 2;
      for (let c = 0; c < W; c++) {
        if (vals[c] < 0) {
          const m = this.marg[c];
          if (m < EPS_FORCED) this.assign(off + c, 0);
          else if (m > 1 - EPS_FORCED) this.assign(off + c, 1);
        }
      }
      return 0;
    }
    const c = id - H;
    const line = this.colLines[c];
    const vals = this.colVals;
    for (let r = 0; r < H; r++) vals[r] = grid[r * W + c];
    if (!lineSolve(line, vals, null, this.marg)) return 1;
    if (!work.charge(H * line.S)) return 2;
    for (let r = 0; r < H; r++) {
      if (vals[r] < 0) {
        const m = this.marg[r];
        if (m < EPS_FORCED) this.assign(r * W + c, 0);
        else if (m > 1 - EPS_FORCED) this.assign(r * W + c, 1);
      }
    }
    return 0;
  }

  // Drain the queue. Returns 0 fixpoint, 1 contradiction, 2 budget.
  propagate(work: Work): number {
    while (this.qHead !== this.qTail) {
      if (work.done) return 2;
      const id = this.queue[this.qHead];
      this.qHead = (this.qHead + 1) % this.qCap;
      this.inQ[id] = 0;
      const st = this.processLine(id, work);
      if (st !== 0) return st;
    }
    return 0;
  }
}

// ---------------------------------------------------------------------------
// Belief-guided exact backtracking search (iterative, trail-based).
// ---------------------------------------------------------------------------
interface SearchOpts {
  bpRounds: number; // 0 = static order, no belief refresh
  reversed: boolean;
  stageWork: number;
  firstValue?: Int8Array | null; // preferred first value per cell
  branchCells?: number[] | null; // restrict branching to these cells
  probePerRefresh?: number; // cells to probe per belief refresh (0 = off)
  onDeepest?: (grid: Int8Array, determined: number) => void;
}

type SearchOutcome = 'solved' | 'budget' | 'exhausted';

function beliefSearch(s: Searcher, work: Work, opts: SearchOpts): SearchOutcome {
  const rootCp = s.trail.length;
  const N = s.N;
  const beliefs = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const v = s.grid[i];
    if (v === 1) beliefs[i] = 1;
    else if (v === 0) beliefs[i] = 0;
    else if (opts.firstValue) beliefs[i] = opts.firstValue[i] ? 0.85 : 0.15;
    else beliefs[i] = 0.5;
  }
  const branchMask = opts.branchCells
    ? (() => {
        const m = new Uint8Array(N);
        for (const c of opts.branchCells) m[c] = 1;
        return m;
      })()
    : null;
  const isDone = (): boolean => {
    if (branchMask) {
      for (const c of opts.branchCells!) if (s.grid[c] < 0) return false;
      return true;
    }
    return s.decided === N;
  };

  let deepestCount = s.decided;
  let deepestGrid = s.grid.slice();
  const updateDeepest = (): void => {
    if (s.decided > maxDecided) maxDecided = s.decided;
    if (s.decided > deepestCount) {
      deepestCount = s.decided;
      deepestGrid = s.grid.slice();
      if (opts.onDeepest) opts.onDeepest(deepestGrid, deepestCount);
    }
  };

  const stageEnd = work.used + opts.stageWork;
  let order: number[] | null = null;
  let orderIdx = 0;
  let sinceRefresh = 0;
  const refreshEvery = opts.bpRounds > 0 ? BP_REFRESH : Infinity;

  const refresh = (): void => {
    nRefresh++;
    if (opts.bpRounds > 0) {
      // Fit the message rounds into the remaining stage work; if none
      // fit, fall back to a static order without charging.
      const stageLeft = stageEnd - work.used;
      let rounds = opts.bpRounds;
      if (rounds * s.lineCostTotal > stageLeft) {
        rounds = Math.floor(stageLeft / s.lineCostTotal);
      }
      if (rounds > 0) {
        const w = computeBeliefs(s.W, s.H, s.grid, s.rowLines, s.colLines, rounds, beliefs);
        work.charge(w);
        order = orderCells(beliefs, s.grid, opts.reversed, s.activity);
      } else {
        order = [];
        for (let i = 0; i < N; i++) if (s.grid[i] < 0) order.push(i);
      }
    } else if (opts.branchCells) {
      // Static order: respect the caller's ordering of the branch cells
      // (used by component completion to branch on divergent cells first).
      order = opts.branchCells.filter((c) => s.grid[c] < 0);
    } else {
      order = [];
      for (let i = 0; i < N; i++) if (s.grid[i] < 0) order.push(i);
    }
    if (branchMask) order = order.filter((c) => branchMask[c]);
    orderIdx = 0;
    sinceRefresh = 0;
    // Probing: try both values of the most confident unknown cells; a
    // value that contradicts forces the other. Most effective once the
    // grid is largely determined (near-solution completion).
    if (opts.probePerRefresh && opts.probePerRefresh > 0 && !work.done) {
      const probeEnd = Math.min(stageEnd, work.used + 400_000);
      const nForced = probePass(s, work, beliefs, opts.probePerRefresh, probeEnd);
      if (nForced > 0) {
        updateDeepest();
        // The probe may have decided cells in the order; the loop skips them.
      }
    }
  };

  interface Decision {
    cell: number;
    cp: number;
    stage: number; // 0 = first value tried, 1 = second value tried
    v1: number;
  }
  const stack: Decision[] = [];
  // Diagnostics (only logged when NONO_DEBUG=1).
  let nDecide = 0;
  let nContra = 0;
  let nBacktrack = 0;
  let nRefresh = 0;
  let maxDecided = s.decided;
  const finish = (outcome: SearchOutcome): SearchOutcome => {
    dbg(
      `  search ${outcome}: decide=${nDecide} contra=${nContra} backtrack=${nBacktrack} refresh=${nRefresh} maxDecided=${maxDecided} work=${work.used}`,
    );
    return outcome;
  };

  while (true) {
    if (isDone()) return finish('solved');
    if (work.used >= stageEnd || work.done) {
      s.resetTo(rootCp);
      return finish('budget');
    }
    if (!order || sinceRefresh >= refreshEvery) {
      refresh();
      if (work.used >= stageEnd || work.done) {
        s.resetTo(rootCp);
        return finish('budget');
      }
    }
    // Next undecided cell in the order.
    let cell = -1;
    while (orderIdx < order!.length) {
      const c = order![orderIdx++];
      if (s.grid[c] < 0) {
        cell = c;
        break;
      }
    }
    if (cell < 0) {
      order = null; // order exhausted (backtracking undid cells); refresh
      continue;
    }
    const v1 = opts.firstValue
      ? opts.firstValue[cell]
      : beliefs[cell] >= 0.5
        ? 1
        : 0;
    const cp = s.trail.length;
    s.assign(cell, v1);
    let st = s.propagate(work);
    if (st === 2) {
      s.resetTo(rootCp);
      return finish('budget');
    }
    if (st === 0) {
      stack.push({ cell, cp, stage: 0, v1 });
      nDecide++;
      sinceRefresh++;
      updateDeepest();
      continue;
    }
    nContra++;
    // First value contradicts: bump activity of the failed trail segment,
    // undo, try the second value.
    for (let t = cp; t < s.trail.length; t++) s.activity[s.trail[t]] += 1;
    s.undoTo(cp);
    s.assign(cell, 1 - v1);
    st = s.propagate(work);
    if (st === 2) {
      s.resetTo(rootCp);
      return finish('budget');
    }
    if (st === 0) {
      stack.push({ cell, cp, stage: 1, v1 });
      nDecide++;
      sinceRefresh++;
      updateDeepest();
      continue;
    }
    nContra++;
    // Both values fail: backtrack to the nearest decision whose second
    // value is still untried.
    for (let t = cp; t < s.trail.length; t++) s.activity[s.trail[t]] += 1;
    s.undoTo(cp);
    let recovered = false;
    while (stack.length > 0) {
      const d = stack[stack.length - 1];
      if (d.stage === 1) {
        stack.pop();
        s.undoTo(d.cp);
        continue;
      }
      stack.pop();
      nBacktrack++;
      s.undoTo(d.cp);
      s.assign(d.cell, 1 - d.v1);
      const st2 = s.propagate(work);
      if (st2 === 2) {
        s.resetTo(rootCp);
        return finish('budget');
      }
      if (st2 === 0) {
        stack.push({ cell: d.cell, cp: d.cp, stage: 1, v1: d.v1 });
        nDecide++;
        sinceRefresh++;
        updateDeepest();
        recovered = true;
        break;
      }
      nContra++;
      for (let t = d.cp; t < s.trail.length; t++) s.activity[s.trail[t]] += 1;
      s.undoTo(d.cp);
    }
    if (!recovered) {
      s.resetTo(rootCp);
      return finish('exhausted');
    }
  }
}

// ---------------------------------------------------------------------------
// Probing: for a candidate cell, try both values with propagation. If one
// value contradicts, the other is forced. This finds forced cells that
// line propagation alone misses, and is the main way to strengthen a weak
// root fixpoint before projection/search. Deterministic: candidates are
// ordered by belief confidence, ties by index.
// ---------------------------------------------------------------------------
function probePass(
  s: Searcher,
  work: Work,
  beliefs: Float64Array,
  maxProbes: number,
  spendEnd: number,
): number {
  const order = orderCells(beliefs, s.grid, false, null);
  let forced = 0;
  let probed = 0;
  for (const cell of order) {
    if (probed >= maxProbes) break;
    if (s.grid[cell] >= 0) continue;
    if (work.done || work.used >= spendEnd) break;
    probed++;
    const cp = s.trail.length;
    s.assign(cell, 0);
    let st = s.propagate(work);
    const contra0 = st === 1;
    s.undoTo(cp);
    if (st === 2) break;
    s.assign(cell, 1);
    st = s.propagate(work);
    const contra1 = st === 1;
    s.undoTo(cp);
    if (st === 2) break;
    if (contra0 && !contra1) {
      s.assign(cell, 1);
      s.propagate(work);
      forced++;
    } else if (contra1 && !contra0) {
      s.assign(cell, 0);
      s.propagate(work);
      forced++;
    }
  }
  return forced;
}

// ---------------------------------------------------------------------------
// Connected components of the unknown cells (cells sharing a row or column
// are linked). Used by near-solution completion.
// ---------------------------------------------------------------------------
function componentsOf(grid: Int8Array, W: number, H: number): number[][] {
  const N = W * H;
  const parent = new Int32Array(N).fill(-1);
  const find = (x: number): number => {
    let r = x;
    while (parent[r] !== r) r = parent[r];
    while (parent[x] !== x) {
      const nxt = parent[x];
      parent[x] = r;
      x = nxt;
    }
    return r;
  };
  const union = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };
  for (let i = 0; i < N; i++) if (grid[i] < 0) parent[i] = i;
  for (let r = 0; r < H; r++) {
    let first = -1;
    for (let c = 0; c < W; c++) {
      const i = r * W + c;
      if (grid[i] < 0) {
        if (first < 0) first = i;
        else union(first, i);
      }
    }
  }
  for (let c = 0; c < W; c++) {
    let first = -1;
    for (let r = 0; r < H; r++) {
      const i = r * W + c;
      if (grid[i] < 0) {
        if (first < 0) first = i;
        else union(first, i);
      }
    }
  }
  const groups = new Map<number, number[]>();
  for (let i = 0; i < N; i++) {
    if (grid[i] < 0) {
      const root = find(i);
      let g = groups.get(root);
      if (!g) {
        g = [];
        groups.set(root, g);
      }
      g.push(i);
    }
  }
  return [...groups.values()];
}

// ---------------------------------------------------------------------------
// Near-solution completion: fix the cells where the row and column
// projections agree (outside a radius-r neighbourhood of the divergent
// cells), propagate, then solve each residual component exactly.
// Returns the completed grid, or null.
// ---------------------------------------------------------------------------
function tryComplete(
  puz: Puzzle,
  baseGrid: Int8Array,
  rowPat: Uint8Array,
  colPat: Uint8Array,
  work: Work,
  radii: number[],
  onDeepest?: (grid: Int8Array, determined: number) => void,
): Int8Array | null {
  const { W, H, N } = puz;
  const spendEnd = work.used + Math.min(work.remaining, TRY_COMPLETE_CAP);
  const divCells: number[] = [];
  for (let i = 0; i < N; i++) {
    if (rowPat[i] !== colPat[i]) divCells.push(i);
  }
  for (const r of radii) {
    if (work.done || work.used >= spendEnd) return null;
    const near = new Uint8Array(N);
    for (const d of divCells) {
      const dr = Math.floor(d / W);
      const dc = d % W;
      const r0 = Math.max(0, dr - r);
      const r1 = Math.min(H - 1, dr + r);
      const c0 = Math.max(0, dc - r);
      const c1 = Math.min(W - 1, dc + r);
      for (let rr = r0; rr <= r1; rr++) {
        for (let cc = c0; cc <= c1; cc++) near[rr * W + cc] = 1;
      }
    }
    const grid2 = baseGrid.slice();
    let nFixed = 0;
    for (let i = 0; i < N; i++) {
      if (grid2[i] < 0 && !near[i] && rowPat[i] === colPat[i]) {
        grid2[i] = rowPat[i];
        nFixed++;
      }
    }
    const s2 = new Searcher(puz, grid2, null);
    s2.enqueueAll();
    const st = s2.propagate(work);
    dbg(`  complete r=${r} fixed=${nFixed} propagate=${st} decided=${s2.decided}/${N} work=${work.used}`);
    if (st === 1) continue; // a "consistent" cell was wrong; widen radius
    if (st === 2) return null;
    if (s2.decided === N) return grid2;
    const comps = componentsOf(grid2, W, H);
    dbg(`  complete r=${r} components=${comps.length} sizes=[${comps.map((c) => c.length).sort((a, b) => b - a).slice(0, 8).join(',')}]`);
    let allOk = true;
    for (const comp of comps) {
      if (work.done || work.used >= spendEnd) return null;
      const mask = new Uint8Array(H + W);
      for (const cell of comp) {
        mask[Math.floor(cell / W)] = 1;
        mask[H + (cell % W)] = 1;
      }
      const s3 = new Searcher(puz, grid2, mask);
      for (let id = 0; id < H + W; id++) if (mask[id]) s3.enqueueLine(id);
      const st3 = s3.propagate(work);
      if (st3 === 1) {
        allOk = false;
        break;
      }
      if (st3 === 2) return null;
      // Branch with belief ordering; the projection pattern is the
      // preferred first value. Probe a few cells per refresh to catch
      // forced values the line propagation misses.
      const res = beliefSearch(s3, work, {
        bpRounds: 2,
        reversed: false,
        stageWork: Math.min(spendEnd - work.used, 8_000_000),
        firstValue: rowPat,
        branchCells: comp,
        probePerRefresh: 4,
        onDeepest,
      });
      dbg(`  complete r=${r} comp size=${comp.length} -> ${res} work=${work.used}`);
      if (res !== 'solved') {
        allOk = false;
        break;
      }
    }
    if (allOk) return grid2;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Verify a full grid against every clue.
// ---------------------------------------------------------------------------
function verifyGrid(puz: Puzzle, grid: Int8Array): boolean {
  const { W, H } = puz;
  const pat = new Uint8Array(Math.max(W, H));
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) pat[c] = grid[r * W + c];
    if (!checkPattern(puz.rowClues[r], pat, W)) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) pat[r] = grid[r * W + c];
    if (!checkPattern(puz.colClues[c], pat, H)) return false;
  }
  return true;
}

// Fill undecided cells from a pattern (or 0) so the grid is always
// output-shaped, even when unsolved.
function finishGrid(grid: Int8Array, fill: Uint8Array | Int8Array | null): Int8Array {
  const out = grid.slice();
  for (let i = 0; i < out.length; i++) {
    if (out[i] < 0) out[i] = fill ? fill[i] : 0;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Solve one puzzle with a work share.
// ---------------------------------------------------------------------------
interface PuzzleResult {
  solved: boolean;
  grid: Int8Array; // complete grid (best effort when unsolved)
  used: number;
  deepestGrid: Int8Array | null;
  deepestCount: number;
}

function solvePuzzle(
  puz: Puzzle,
  share: number,
  mode: 'first' | 'recycle',
  seedDeepest: Int8Array | null,
): PuzzleResult {
  const work = new Work(share);
  const { W, H, N } = puz;
  let deepestGrid: Int8Array | null = seedDeepest ? seedDeepest.slice() : null;
  let deepestCount = seedDeepest ? countDecided(seedDeepest) : 0;
  const onDeepest = (g: Int8Array, d: number): void => {
    if (d > deepestCount) {
      deepestCount = d;
      deepestGrid = g.slice();
    }
  };

  const grid = new Int8Array(N).fill(-1);
  const s = new Searcher(puz, grid, null);
  s.enqueueAll();
  let st = s.propagate(work);
  if (st === 1) {
    // Contradiction at the root cannot happen for a generated puzzle;
    // fall through with an empty grid rather than crash.
    console.error(`[${puz.id}] root contradiction (unexpected)`);
  }
  let rootGrid = grid.slice();
  let rootUnknown = N - s.decided;
  dbg(`[${puz.id}] root decided=${s.decided}/${N} unknown=${rootUnknown} work=${work.used}`);
  if (s.decided === N) {
    return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
  }

  // Beliefs for the projection warm start (computed once, reused).
  let beliefs0: Float64Array | null = null;
  if (rootUnknown > SMALL_UNKNOWN) {
    beliefs0 = new Float64Array(N).fill(0.5);
    for (let i = 0; i < N; i++) beliefs0[i] = grid[i] === 1 ? 1 : grid[i] === 0 ? 0 : 0.5;
    const bw = computeBeliefs(W, H, grid, puz.rowLines, puz.colLines, BP_ROUNDS, beliefs0);
    work.charge(bw);
  }

  // Small residual: straight to exact search.
  if (rootUnknown <= SMALL_UNKNOWN) {
    const res = beliefSearch(s, work, {
      bpRounds: BP_ROUNDS,
      reversed: false,
      stageWork: work.remaining,
      onDeepest,
    });
    dbg(`[${puz.id}] small-DFS -> ${res} deepest=${deepestCount} work=${work.used}`);
    if (res === 'solved') {
      return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
    }
    if (res === 'exhausted') {
      // A complete search proved nothing: fall through to projection
      // anyway (defensive; should not happen on generated puzzles).
    }
  }

  const tryProjCompletion = (
    proj: {
      divergence: number;
      solved: boolean;
      rowPat: Uint8Array;
      colPat: Uint8Array;
    },
    baseGrid?: Int8Array,
  ): Int8Array | null => {
    if (proj.solved) return proj.rowPat.slice() as unknown as Int8Array;
    if (proj.divergence <= COMPLETE_DIV_MAX) {
      return tryComplete(puz, baseGrid ?? rootGrid, proj.rowPat, proj.colPat, work, [2, 4, 5, 8], onDeepest);
    }
    return null;
  };

  if (mode === 'first') {
    // Projection attempt 1: warm-started from sum-product beliefs (a flat
    // 0.5 start converges to a far worse fixed point). The beliefs were
    // computed for probing above; recompute only if probing was skipped.
    if (!beliefs0) {
      beliefs0 = new Float64Array(N).fill(0.5);
      for (let i = 0; i < N; i++) beliefs0[i] = rootGrid[i] === 1 ? 1 : rootGrid[i] === 0 ? 0 : 0.5;
      const bw = computeBeliefs(W, H, rootGrid, puz.rowLines, puz.colLines, BP_ROUNDS, beliefs0);
      work.charge(bw);
    }
    let bestProj: {
      divergence: number;
      solved: boolean;
      rowPat: Uint8Array;
      colPat: Uint8Array;
    } | null = null;
    // The relaxation that produced bestProj: iterating with the same
    // lambda keeps the projection on its convergent track (a small
    // lambda that is converging well should not be switched back to
    // the large one for the iteration step).
    let bestLambda = 0.4;
    const maxR1 = Math.min(PROJ_ROUNDS_1, Math.floor(work.remaining / N));
    if (maxR1 > 0) {
      const proj1 = runProjection(W, H, puz.rowLines, puz.colLines, beliefs0, rootGrid, {
        rounds: maxR1,
        lambda: 0.4,
        stallRounds: PROJ_STALL,
      });
      work.charge(proj1.rounds * N);
      dbg(`[${puz.id}] proj1(belief) rounds=${proj1.rounds} div=${proj1.divergence} solved=${proj1.solved} work=${work.used}`);
      if (proj1.solved) {
        return { solved: true, grid: proj1.rowPat.slice() as unknown as Int8Array, used: work.used, deepestGrid, deepestCount };
      }
      bestProj = proj1;
      // A small relaxation (lambda=0.1) converges to a far better fixed
      // point on large puzzles, where lambda=0.4 stalls at high
      // divergence — but it can make the near-solution completion
      // unreliable on medium puzzles, so only try it when the first
      // attempt's divergence is high.
      if (proj1.divergence > 150 && work.remaining > N * 500) {
        const maxR1b = Math.min(PROJ_ROUNDS_1, Math.floor(work.remaining / N));
        if (maxR1b > 0) {
          const proj1b = runProjection(W, H, puz.rowLines, puz.colLines, beliefs0, rootGrid, {
            rounds: maxR1b,
            lambda: 0.1,
            stallRounds: PROJ_STALL,
          });
          work.charge(proj1b.rounds * N);
          dbg(`[${puz.id}] proj1b(lambda0.1) rounds=${proj1b.rounds} div=${proj1b.divergence} solved=${proj1b.solved} work=${work.used}`);
          if (proj1b.solved) {
            return { solved: true, grid: proj1b.rowPat.slice() as unknown as Int8Array, used: work.used, deepestGrid, deepestCount };
          }
          if (proj1b.divergence < bestProj.divergence) {
            bestProj = proj1b;
            bestLambda = 0.1;
          }
        }
      }
      // Projection attempt 2: iterate from the best first attempt's row
      // pattern; this often halves the remaining divergence.
      if (work.remaining > N * 500) {
        const maxR2 = Math.min(PROJ_ROUNDS_2, Math.floor(work.remaining / N));
        if (maxR2 > 0) {
          const x0b = new Float64Array(N);
          for (let i = 0; i < N; i++) x0b[i] = bestProj.rowPat[i];
          const proj2 = runProjection(W, H, puz.rowLines, puz.colLines, x0b, rootGrid, {
            rounds: maxR2,
            lambda: bestLambda,
            stallRounds: PROJ_STALL,
          });
          work.charge(proj2.rounds * N);
          dbg(`[${puz.id}] proj2(iter) rounds=${proj2.rounds} div=${proj2.divergence} solved=${proj2.solved} work=${work.used}`);
          if (proj2.solved) {
            return { solved: true, grid: proj2.rowPat.slice() as unknown as Int8Array, used: work.used, deepestGrid, deepestCount };
          }
          if (proj2.divergence < bestProj.divergence) bestProj = proj2;
        }
      }
    }
    // Complete the best near-solution once (not once per attempt: the
    // component search is the expensive part). The component search also
    // harvests a deepest grid, which the warm projection below uses.
    if (bestProj && bestProj.divergence <= COMPLETE_DIV_MAX) {
      const done = tryComplete(puz, rootGrid, bestProj.rowPat, bestProj.colPat, work, [2, 4, 5, 8], onDeepest);
      if (done) {
        return { solved: true, grid: done, used: work.used, deepestGrid, deepestCount };
      }
    }
    // Warm projection from the deepest partial grid found so far (the
    // component search may have determined most of the grid): a warm
    // start from a nearly-complete grid reaches very low divergence,
    // and its completion often finishes the puzzle. Do this before the
    // belief stages, while budget remains.
    if (deepestGrid && deepestCount > N - rootUnknown && work.remaining > N * 200) {
      const maxR3 = Math.min(3000, Math.floor(work.remaining / N));
      if (maxR3 > 0) {
        const proj3 = runProjection(W, H, puz.rowLines, puz.colLines, initFromGrid(deepestGrid, N), rootGrid, {
          rounds: maxR3,
          lambda: 0.4,
          stallRounds: PROJ_STALL,
        });
        work.charge(proj3.rounds * N);
        dbg(`[${puz.id}] proj3(warm) rounds=${proj3.rounds} div=${proj3.divergence} solved=${proj3.solved} work=${work.used}`);
        // Complete from the root grid (certain cells only): the deepest
        // grid may hold wrong guesses, which a fixed base cannot repair.
        const done3 = tryProjCompletion(proj3);
        if (done3) {
          return { solved: true, grid: done3, used: work.used, deepestGrid, deepestCount };
        }
      }
    }
    // Belief search, guided by the projection pattern as the preferred
    // first value (the pattern is mostly right; the search only has to
    // repair where it is wrong). Stage 1.
    if (work.remaining > 0) {
      const res = beliefSearch(s, work, {
        bpRounds: BP_ROUNDS,
        reversed: false,
        stageWork: Math.floor(work.remaining * 0.5),
        firstValue: bestProj ? bestProj.rowPat : null,
        probePerRefresh: 4,
        onDeepest,
      });
      dbg(`[${puz.id}] belief1 -> ${res} deepest=${deepestCount} work=${work.used}`);
      if (res === 'solved') {
        return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
      }
    }
    // Belief search, stage 2: independent restart (fresh activity and
    // fresh beliefs, different message rounds, reversed tie-break).
    if (work.remaining > 0) {
      s.activity.fill(0);
      const res = beliefSearch(s, work, {
        bpRounds: 3,
        reversed: true,
        stageWork: work.remaining,
        firstValue: bestProj ? bestProj.rowPat : null,
        probePerRefresh: 4,
        onDeepest,
      });
      dbg(`[${puz.id}] belief2 -> ${res} deepest=${deepestCount} work=${work.used}`);
      if (res === 'solved') {
        return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
      }
    }
  } else {
    // Recycle mode: warm projection from the deepest grid first, then two
    // independent belief restarts. The plain projection attempts were
    // already spent in the first pass.
    if (deepestGrid && work.remaining > N * 200) {
      const maxR = Math.min(3000, Math.floor(work.remaining / N));
      if (maxR > 0) {
        const proj = runProjection(W, H, puz.rowLines, puz.colLines, initFromGrid(deepestGrid, N), rootGrid, {
          rounds: maxR,
          lambda: 0.4,
          stallRounds: PROJ_STALL,
        });
        work.charge(proj.rounds * N);
        dbg(`[${puz.id}] recycle-proj rounds=${proj.rounds} div=${proj.divergence} solved=${proj.solved} work=${work.used}`);
        const done = tryProjCompletion(proj);
        if (done) {
          return { solved: true, grid: done, used: work.used, deepestGrid, deepestCount };
        }
      }
    }
    if (work.remaining > 0) {
      s.activity.fill(0);
      const res = beliefSearch(s, work, {
        bpRounds: 5,
        reversed: true,
        stageWork: Math.floor(work.remaining * 0.5),
        onDeepest,
      });
      dbg(`[${puz.id}] recycle-belief1 -> ${res} deepest=${deepestCount} work=${work.used}`);
      if (res === 'solved') {
        return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
      }
    }
    if (work.remaining > 0) {
      s.activity.fill(0);
      const res = beliefSearch(s, work, {
        bpRounds: 3,
        reversed: false,
        stageWork: work.remaining,
        onDeepest,
      });
      dbg(`[${puz.id}] recycle-belief2 -> ${res} deepest=${deepestCount} work=${work.used}`);
      if (res === 'solved') {
        return { solved: true, grid: grid.slice(), used: work.used, deepestGrid, deepestCount };
      }
    }
  }

  // Unsolved: best effort — deepest partial grid, filled with the root
  // grid's values where known, else 0.
  const best = deepestGrid ? finishGrid(deepestGrid, null) : finishGrid(rootGrid, null);
  return { solved: false, grid: best, used: work.used, deepestGrid, deepestCount };
}

function countDecided(grid: Int8Array): number {
  let d = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] >= 0) d++;
  return d;
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I)
    .sort()
    .filter((id) => id.startsWith('i'));
  const puzzles = ids.map((id) => parsePuzzle(id, join(I, id, 'puzzle.txt')));

  let globalRemaining = GLOBAL_BUDGET;
  const solved: boolean[] = puzzles.map(() => false);
  const usedPer: number[] = puzzles.map(() => 0);
  const deepestPer: (Int8Array | null)[] = puzzles.map(() => null);
  const grids: Int8Array[] = puzzles.map((p) => new Int8Array(p.N));

  // First pass: concentrated shares. A size-proportional split spreads
  // the budget so thin that no hard puzzle gets enough to finish (each
  // needs ~18M, but a proportional share is only ~6-14M). Instead each
  // puzzle may take up to half the remaining global budget (capped at
  // 24M); easy puzzles solve cheaply and return the unused budget, so
  // the concentration only bites on hard puzzles — and lets the early
  // hard ones actually finish instead of all of them failing.
  for (let i = 0; i < puzzles.length; i++) {
    const p = puzzles[i];
    const share = Math.min(
      PER_PUZZLE_CAP - usedPer[i],
      Math.floor(globalRemaining * 0.5),
    );
    const r = solvePuzzle(p, Math.max(0, share), 'first', null);
    solved[i] = r.solved;
    usedPer[i] = r.used;
    deepestPer[i] = r.deepestGrid;
    grids[i] = r.grid;
    globalRemaining -= r.used;
    console.error(
      `[${p.id}] ${p.W}x${p.H} first: ${r.solved ? 'SOLVED' : 'unsolved'} used=${r.used} globalLeft=${globalRemaining}`,
    );
  }

  // Recycle pass: leftover global budget into unsolved puzzles, restarted
  // from the root fixpoint with fresh state.
  for (let i = 0; i < puzzles.length; i++) {
    if (solved[i]) continue;
    const grant = Math.min(PER_PUZZLE_CAP - usedPer[i], globalRemaining);
    if (grant < RECYCLE_MIN_GRANT) continue;
    const r = solvePuzzle(puzzles[i], grant, 'recycle', deepestPer[i]);
    if (r.solved) {
      solved[i] = true;
      grids[i] = r.grid;
    } else if (r.deepestGrid) {
      deepestPer[i] = r.deepestGrid;
      grids[i] = r.grid;
    }
    usedPer[i] += r.used;
    globalRemaining -= r.used;
    console.error(
      `[${puzzles[i].id}] recycle: ${r.solved ? 'SOLVED' : 'unsolved'} used=${r.used} globalLeft=${globalRemaining}`,
    );
  }

  // Write outputs (always complete, format-valid grids).
  for (let i = 0; i < puzzles.length; i++) {
    const p = puzzles[i];
    const g = grids[i];
    const rows: string[] = [];
    for (let r = 0; r < p.H; r++) {
      let line = '';
      for (let c = 0; c < p.W; c++) line += g[r * p.W + c] === 1 ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), rows.join('\n') + '\n');
    if (solved[i] && !verifyGrid(p, g)) {
      console.error(`[${p.id}] INTERNAL ERROR: reported solved but grid fails verification`);
    }
  }
  const nSolved = solved.filter(Boolean).length;
  console.error(`TOTAL solved=${nSolved}/10 globalLeft=${globalRemaining}`);
}

main();
