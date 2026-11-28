// diff-speed-01: a faster drop-in for makefun-diff 1.0.0's diffPatch. run({ old, new }) returns the same patch string,
// byte for byte, by the same rule (makefun-diff's index.js header): lines cut after every "\n", the common prefix and
// then the common suffix kept, Myers's greedy search between them with the deletion taken on a tie, and the same hunks.
//
// What makes it faster, with the same edit script:
// - every line is interned to a small integer once, so the search compares integers, not strings;
// - the search keeps only each diagonal's furthest old position per edit count, in one flat Int32Array (no path
//   objects), and the script is read back from those rows after the end is reached, by re-deciding each step with the
//   same rule the search used;
// - only the diagonals the end can still be reached from are searched, given an upper bound on the edit count taken
//   from a cheap common subsequence (lines unique to both texts, in order); every point the end depends on is kept;
// - the patch is written straight from the text's line slices.

/** The kept lines a hunk shows before and after each change run. */
const CONTEXT = 3;

/** The lines of a text: its parts between "\n"s, how many lines it has, and whether its last line has no "\n". */
function linesOf(text) {
  const parts = text.split('\n');
  const bare = parts[parts.length - 1] !== '';
  return { parts, count: bare ? parts.length : parts.length - 1, bare };
}

/** Interns each line of a text (a bare last line under its own key, part + "\n", which no other line can be). */
function intern(lines, map, ids) {
  const { parts, count, bare } = lines;
  const out = new Int32Array(count);
  const plain = bare ? count - 1 : count;
  let next = ids.next;
  for (let i = 0; i < plain; i++) {
    const s = parts[i];
    let id = map.get(s);
    if (id === undefined) {
      id = next++;
      map.set(s, id);
    }
    out[i] = id;
  }
  if (bare) {
    const s = parts[count - 1] + '\n';
    let id = map.get(s);
    if (id === undefined) {
      id = next++;
      map.set(s, id);
    }
    out[count - 1] = id;
  }
  ids.next = next;
  return out;
}

/**
 * An upper bound on the edit count of A0[lo..lo+N) into B0[lo..lo+M): N + M less twice the length of a common
 * subsequence, lines unique to both texts matched in their longest increasing order and, between two such anchors, the
 * equal lines at the start and end of the gap. Any common subsequence bounds the shortest script from above.
 */
function upperBound(A0, B0, lo, N, M, idCount) {
  const cntA = new Int32Array(idCount);
  const cntB = new Int32Array(idCount);
  const posB = new Int32Array(idCount);
  for (let i = 0; i < N; i++) cntA[A0[lo + i]]++;
  for (let i = 0; i < M; i++) {
    const id = B0[lo + i];
    cntB[id]++;
    posB[id] = i;
  }
  // The anchors' positions, (ax, ay), in old order, then their longest increasing run in new order (patience).
  const ax = [];
  const ay = [];
  for (let i = 0; i < N; i++) {
    const id = A0[lo + i];
    if (cntA[id] === 1 && cntB[id] === 1) {
      ax.push(i);
      ay.push(posB[id]);
    }
  }
  const K = ax.length;
  const tails = new Int32Array(K + 1);
  const prev = new Int32Array(K);
  let len = 0;
  for (let i = 0; i < K; i++) {
    const v = ay[i];
    let l = 0;
    let h = len;
    while (l < h) {
      const mid = (l + h) >> 1;
      if (ay[tails[mid]] < v) l = mid + 1;
      else h = mid;
    }
    prev[i] = l > 0 ? tails[l - 1] : -1;
    tails[l] = i;
    if (l === len) len++;
  }
  const chain = new Int32Array(len);
  for (let i = len > 0 ? tails[len - 1] : -1, c = len - 1; i >= 0; i = prev[i], c--) chain[c] = i;
  let common = len;
  let x0 = 0;
  let y0 = 0;
  for (let c = 0; c <= len; c++) {
    const x1 = c < len ? ax[chain[c]] : N;
    const y1 = c < len ? ay[chain[c]] : M;
    let x = x0;
    let y = y0;
    while (x < x1 && y < y1 && A0[lo + x] === B0[lo + y]) {
      x++;
      y++;
    }
    let u = x1;
    let v = y1;
    while (u > x && v > y && A0[lo + u - 1] === B0[lo + v - 1]) {
      u--;
      v--;
    }
    common += x - x0 + (x1 - u);
    x0 = x1 + 1;
    y0 = y1 + 1;
  }
  return N + M - 2 * common;
}

/**
 * The edit script of A0[lo..lo+N) into B0[lo..lo+M), as two arrays indexed by edit count d: kind[d] (1 deletion,
 * 2 insertion; d = 0 has none) and keep[d] (the equal lines followed after it). Returns { D, kind, keep }.
 *
 * The search is makefun-diff's, diagonal for diagonal. Only the diagonals the end can still be reached from are
 * computed: with an upper bound U on the edit count, a point at d edits on diagonal k lies on a script of at most U
 * edits only when |k - (N - M)| <= U - d, and every point the end depends on lies in that cone, as do both points each
 * of them is made from. If no script of at most U edits were found, the full search runs instead.
 */
function search(A0, B0, lo, N, M, U) {
  // The lines with a sentinel past each end (-1 and -2, which no line is), so a snake stops at either end by itself.
  const A = new Int32Array(N + 1);
  const B = new Int32Array(M + 1);
  A.set(A0.subarray(lo, lo + N));
  B.set(B0.subarray(lo, lo + M));
  A[N] = -1;
  B[M] = -2;
  const kEnd = N - M;
  // Row d holds the furthest x (old lines consumed) on diagonals k = -d, -d+2, ..., d at index (k + d) / 2, or -1.
  // Sized for every row up to U at once (the rows past it are never made), within a cap that growing doubles past.
  const tri = ((U + 1) * (U + 2)) / 2 + 1;
  let cap = tri < 1 << 16 ? 1 << 16 : tri > 1 << 26 ? 1 << 26 : tri;
  let rows = new Int32Array(cap);
  let x = 0;
  while (A[x] === B[x]) x++;
  rows[0] = x;
  let endD = -1;
  let endJ = 0;
  if (x >= N && x >= M) endD = 0;
  const maxEdit = N + M;
  const limit = U < maxEdit ? U : maxEdit;
  for (let d = 1; endD < 0 && d <= limit; d++) {
    const prevBase = (d * (d - 1)) >> 1;
    const base = prevBase + d;
    if (base + d + 1 > cap) {
      while (base + d + 1 > cap) cap *= 2;
      const grown = new Int32Array(cap);
      grown.set(rows.subarray(0, base));
      rows = grown;
    }
    // The cone: k from kEnd - (U - d) to kEnd + (U - d), within -d..d, of d's parity.
    const r = U - d;
    let kLo = kEnd - r;
    let kHi = kEnd + r;
    if (kLo < -d) kLo = -d;
    if (kHi > d) kHi = d;
    if (((kLo + d) & 1) !== 0) kLo++;
    if (((kHi + d) & 1) !== 0) kHi--;
    if (kLo > kHi) break;
    const jLo = (kLo + d) >> 1;
    const jHi = (kHi + d) >> 1;
    let xr = jLo > 0 ? rows[prevBase + jLo - 1] : -1;
    for (let j = jLo; j <= jHi; j++) {
      const k = 2 * j - d;
      const xa = j < d ? rows[prevBase + j] : -1;
      const canRemove = xr >= 0 && xr < N;
      const canAdd = xa >= 0 && xa - k <= M;
      if (canRemove && (!canAdd || xr + 1 >= xa)) x = xr + 1;
      else if (canAdd) x = xa;
      else {
        rows[base + j] = -1;
        xr = xa;
        continue;
      }
      xr = xa;
      let y = x - k;
      while (A[x] === B[y]) {
        x++;
        y++;
      }
      rows[base + j] = x;
      if (x >= N && y >= M) {
        endD = d;
        endJ = j;
        break;
      }
    }
  }
  if (endD < 0) {
    if (U < maxEdit) return search(A0, B0, lo, N, M, maxEdit);
    throw new Error('makefun-diff: the search ended without reaching both ends');
  }
  // Read the script back: at each d, the same rule says which move made the point, and the rest is its snake.
  const kind = new Uint8Array(endD + 1);
  const keep = new Int32Array(endD + 1);
  let j = endJ;
  for (let d = endD; d > 0; d--) {
    const prevBase = (d * (d - 1)) >> 1;
    const base = prevBase + d;
    const k = 2 * j - d;
    const xr = j > 0 ? rows[prevBase + j - 1] : -1;
    const xa = j < d ? rows[prevBase + j] : -1;
    const canRemove = xr >= 0 && xr < N;
    const canAdd = xa >= 0 && xa - k <= M;
    const xEnd = rows[base + j];
    if (canRemove && (!canAdd || xr + 1 >= xa)) {
      kind[d] = 1;
      keep[d] = xEnd - (xr + 1);
      j = j - 1;
    } else {
      kind[d] = 2;
      keep[d] = xEnd - xa;
    }
  }
  keep[0] = rows[0];
  return { D: endD, kind, keep };
}

/** A line as the patch writes it. */
function written(op, parts, i, bareAt) {
  return i === bareAt ? op + parts[i] + '\n%\n' : op + parts[i] + '\n';
}

/** make.fun's own patch of input.old into input.new, as makefun-diff 1.0.0's diffPatch returns it. */
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const la = linesOf(input.old);
  const lb = linesOf(input.new);
  const n = la.count;
  const m = lb.count;
  const aParts = la.parts;
  const bParts = lb.parts;
  const aBare = la.bare ? n - 1 : -1;
  const bBare = lb.bare ? m - 1 : -1;

  const map = new Map();
  const ids = { next: 0 };
  const A = intern(la, map, ids);
  const B = intern(lb, map, ids);

  let prefix = 0;
  while (prefix < n && prefix < m && A[prefix] === B[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && A[n - 1 - suffix] === B[m - 1 - suffix]) suffix++;

  // The change runs, at old line o and new line p: co, cp, cd (deletions), ci (insertions).
  const co = [];
  const cp = [];
  const cd = [];
  const ci = [];
  let deleted = 0;
  let inserted = 0;
  const N = n - prefix - suffix;
  const M = m - prefix - suffix;
  if (N > 0 || M > 0) {
    const { D, kind, keep } = search(A, B, prefix, N, M, upperBound(A, B, prefix, N, M, ids.next));
    let o = prefix + keep[0];
    let p = prefix + keep[0];
    let last = -1;
    for (let d = 1; d <= D; d++) {
      if (last < 0 || co[last] + cd[last] !== o || cp[last] + ci[last] !== p) {
        last = co.length;
        co.push(o);
        cp.push(p);
        cd.push(0);
        ci.push(0);
      }
      if (kind[d] === 1) {
        cd[last]++;
        o++;
        deleted++;
      } else {
        ci[last]++;
        p++;
        inserted++;
      }
      o += keep[d];
      p += keep[d];
    }
  }

  // The hunks: change runs at most 2 * CONTEXT kept lines apart share one. hs[h] is a hunk's first change run.
  const nc = co.length;
  const hs = [];
  for (let c = 0; c < nc; c++) {
    if (c === 0 || co[c] - (co[c - 1] + cd[c - 1]) > 2 * CONTEXT) hs.push(c);
  }
  const H = hs.length;
  let out = `makefun-diff/1 old=${n} new=${m} hunks=${H} deleted=${deleted} inserted=${inserted}\n`;
  for (let h = 0; h < H; h++) {
    const f = hs[h];
    const l = (h + 1 < H ? hs[h + 1] : nc) - 1;
    const oldStart = Math.max(0, co[f] - CONTEXT);
    const newStart = cp[f] - (co[f] - oldStart);
    const lastEnd = co[l] + cd[l];
    const after = Math.min(CONTEXT, n - lastEnd);
    const oldEnd = lastEnd + after;
    const newEnd = cp[l] + ci[l] + after;
    out += `@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`;
    let at = oldStart;
    for (let c = f; c <= l; c++) {
      const o = co[c];
      for (; at < o; at++) out += written('=', aParts, at, aBare);
      const de = o + cd[c];
      for (let i = o; i < de; i++) out += written('-', aParts, i, aBare);
      const p = cp[c];
      const ie = p + ci[c];
      for (let i = p; i < ie; i++) out += written('+', bParts, i, bBare);
      at = de;
    }
    for (; at < oldEnd; at++) out += written('=', aParts, at, aBare);
  }
  return out;
}
