// Exact line support using slack-position bitsets. Every legal placement is
// represented as a choice of extra spaces between runs and at both ends.
const WORD = 32;
function window(words, pos) {
  const k = pos >>> 5, shift = pos & 31;
  return shift ? (words[k] >>> shift) | (words[k + 1] << (WORD - shift)) : words[k];
}
function add(words, pos, mask) {
  if (!mask) return;
  const k = pos >>> 5, shift = pos & 31;
  words[k] |= mask << shift;
  if (shift) words[k + 1] |= mask >>> (WORD - shift);
}
function forward(reach, skips, slack) {
  for (let d = 1; d <= slack; d *= 2) {
    reach |= (reach & skips) << d;
    skips &= skips >>> d;
  }
  return reach;
}
function backward(reach, skips, slack) {
  for (let d = 1; d <= slack; d *= 2) {
    reach |= (reach >>> d) & skips;
    skips &= skips >>> d;
  }
  return reach;
}
export class ExactLine {
  constructor(length, clues) {
    this.length = length;
    this.clues = clues;
    let base = 0;
    this.base = clues.map(n => { const p = base; base += n + 1; return p; });
    this.base.push(base);
    this.slack = length + 1 - base;
    this.black = new Int32Array(4); this.white = new Int32Array(4);
    this.mask = new Int32Array(3);
    for (let p = 0; p < length; p++) this.mask[p >>> 5] |= 1 << (p & 31);
    this.canBlack = new Int32Array(4); this.canWhite = new Int32Array(4);
    this.skip = new Int32Array(clues.length + 1);
    this.place = new Int32Array(clues.length); this.prefix = new Int32Array(clues.length + 1);
    this.knownBlack = 0; this.knownWhite = 0;
    this.totalBlack = clues.reduce((a, b) => a + b, 0);
  }
  toggle(pos, value, delta) {
    const word = pos >>> 5, bit = 1 << (pos & 31);
    if (value === 2) { this.black[word] ^= bit; this.knownBlack += delta; }
    else { this.white[word] ^= bit; this.knownWhite += delta; }
  }
  validFilledMask(filled) {
    let run = 0, block = 0;
    for (let i = 0; i <= this.length; i++) {
      if (i < this.length && (filled[i >>> 5] & (1 << (i & 31)))) run++;
      else if (run) { if (run !== this.clues[block++]) return false; run = 0; }
    }
    return block === this.clues.length;
  }
  support() {
    const { length, clues, slack, base, black, white, mask, canBlack, canWhite,
      skip, place, prefix, knownBlack, knownWhite, totalBlack } = this;
    if (slack < 0 || knownBlack > totalBlack || knownWhite > length - totalBlack) return false;
    if (knownBlack === totalBlack || knownWhite === length - totalBlack) {
      for (let k = 0; k < 3; k++) {
        canBlack[k] = knownBlack === totalBlack ? black[k] : mask[k] & ~white[k];
        canWhite[k] = mask[k] & ~canBlack[k];
      }
      return this.validFilledMask(canBlack);
    }
    if (slack >= 32) return this.wideSupport();
    const end = 1 << slack, lower = end - 1, active = lower | end, k = clues.length;
    let reach = 1;
    for (let j = 0; j <= k; j++) {
      const p = base[j];
      skip[j] = ~window(black, p) & lower;
      reach = forward(reach, skip[j], slack); prefix[j] = reach;
      if (j === k) break;
      const len = clues[j], empty = window(white, p);
      let obstructed = empty;
      for (let covered = 1; covered < len;) { const extra = Math.min(covered, len - covered); obstructed |= obstructed >>> extra; covered += extra; }
      if (slack + len > 32) for (let d = 1; d < len; d++) obstructed |= window(white, p + d);
      place[j] = ~(obstructed | window(black, p + len)) & active;
      reach &= place[j]; if (!reach) return false;
    }
    if (!(reach & end)) return false;
    canBlack.fill(0); canWhite.fill(0); reach = end;
    for (let j = k; j >= 0; j--) {
      const p = base[j];
      if (j !== k) {
        reach &= place[j]; const starts = prefix[j] & reach, len = clues[j];
        add(canWhite, p + len, starts);
        if (slack + len <= 32) { let covered = starts; for (let d = 1; d < len;) { const extra = Math.min(d, len - d); covered |= covered << extra; d += extra; } add(canBlack, p, covered); }
        else for (let d = 0; d < len; d++) add(canBlack, p + d, starts);
      }
      reach = backward(reach, skip[j], slack);
      add(canWhite, p, prefix[j] & (reach >>> 1) & skip[j]);
    }
    return true;
  }
  wideSupport() {
    const { clues, slack, base, black, white, canBlack, canWhite } = this;
    const b = BigInt(black[0] >>> 0) | (BigInt(black[1] >>> 0) << 32n) | (BigInt(black[2]) << 64n);
    const w = BigInt(white[0] >>> 0) | (BigInt(white[1] >>> 0) << 32n) | (BigInt(white[2]) << 64n);
    const end = 1n << BigInt(slack), lower = end - 1n, active = lower | end, k = clues.length;
    const skips = this.wideSkip ??= Array(k + 1), places = this.widePlace ??= Array(k), pref = this.widePrefix ??= Array(k + 1);
    let reach = 1n;
    for (let j = 0; j <= k; j++) {
      const p = BigInt(base[j]); let s = skips[j] = ~(b >> p) & lower;
      for (let d = 1n; d <= slack; d *= 2n) { reach |= (reach & s) << d; s &= s >> d; }
      pref[j] = reach; if (j === k) break;
      const len = BigInt(clues[j]); let blocked = w >> p;
      for (let d = 1n; d < len;) { const extra = d < len - d ? d : len - d; blocked |= blocked >> extra; d += extra; }
      places[j] = ~(blocked | (b >> (p + len))) & active; reach &= places[j]; if (!reach) return false;
    }
    if (!(reach & end)) return false;
    let fills = 0n, empties = 0n; reach = end;
    for (let j = k; j >= 0; j--) {
      const p = BigInt(base[j]);
      if (j !== k) {
        reach &= places[j]; let starts = pref[j] & reach; const len = BigInt(clues[j]);
        empties |= starts << (p + len);
        for (let d = 1n; d < len;) { const extra = d < len - d ? d : len - d; starts |= starts << extra; d += extra; }
        fills |= starts << p;
      }
      let s = skips[j]; for (let d = 1n; d <= slack; d *= 2n) { reach |= (reach >> d) & s; s &= s >> d; }
      empties |= (pref[j] & (reach >> 1n) & skips[j]) << p;
    }
    for (let i = 0; i < 3; i++) { canBlack[i] = Number(fills & 0xffffffffn); canWhite[i] = Number(empties & 0xffffffffn); fills >>= 32n; empties >>= 32n; }
    return true;
  }
}
