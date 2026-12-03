import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// puzzle.txt: "<width> <height>", then one clue line per row, then one per column; "0" means no blocks.
function readPuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const parse = (s) => {
    const t = (s ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [], cols = [];
  for (let r = 0; r < height; r++) rows.push(parse(lines[1 + r]));
  for (let c = 0; c < width; c++) cols.push(parse(lines[1 + height + c]));
  return { width, height, rows, cols };
}

// Exact line analysis by automaton DP. A state is (j, t): j blocks closed, t cells filled in the open block.
// fwd[i] / bwd[i] hold the states at cell i that sit on some full placement consistent with the known cells.
// Returns null when no placement fits, else the tables plus per-cell possibilities.
function analyseLine(cells, clue) {
  const n = cells.length, k = clue.length, span = n + 1;
  const enc = (j, t) => j * span + t;
  const step = (j, t, v) => {
    if (v === EMPTY) {
      if (t === 0) return enc(j, 0);
      if (j < k && t === clue[j]) return enc(j + 1, 0);
      return -1;
    }
    return j < k && t < clue[j] ? enc(j, t + 1) : -1;
  };
  const accept = (j, t) => (j === k && t === 0) || (k > 0 && j === k - 1 && t === clue[j]);
  const fwd = [new Set([enc(0, 0)])];
  for (let i = 0; i < n; i++) {
    const next = new Set();
    for (const s of fwd[i]) {
      const j = Math.floor(s / span), t = s % span;
      if (cells[i] !== FILLED) { const u = step(j, t, EMPTY); if (u >= 0) next.add(u); }
      if (cells[i] !== EMPTY) { const u = step(j, t, FILLED); if (u >= 0) next.add(u); }
    }
    if (next.size === 0) return null;
    fwd.push(next);
  }
  const bwd = new Array(n + 1);
  bwd[n] = new Set([...fwd[n]].filter((s) => accept(Math.floor(s / span), s % span)));
  if (bwd[n].size === 0) return null;
  for (let i = n - 1; i >= 0; i--) {
    const set = new Set();
    for (const s of fwd[i]) {
      const j = Math.floor(s / span), t = s % span;
      if (cells[i] !== FILLED && bwd[i + 1].has(step(j, t, EMPTY))) set.add(s);
      else if (cells[i] !== EMPTY && bwd[i + 1].has(step(j, t, FILLED))) set.add(s);
    }
    if (set.size === 0) return null;
    bwd[i] = set;
  }
  const canFill = new Uint8Array(n), canEmpty = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    for (const s of bwd[i]) {
      const j = Math.floor(s / span), t = s % span;
      if (cells[i] !== EMPTY && bwd[i + 1].has(step(j, t, FILLED))) canFill[i] = 1;
      if (cells[i] !== FILLED && bwd[i + 1].has(step(j, t, EMPTY))) canEmpty[i] = 1;
      if (canFill[i] && canEmpty[i]) break;
    }
  }
  return { n, k, clue, cells, bwd, step, canFill, canEmpty };
}

// Line solving to a fixed point: a queue of lines re-analysed whenever a crossing cell changes.
// With seeds, only those lines start queued (the rest of the grid is already at a fixed point);
// without, every line is. Returns 1 when the grid is full, 0 when stuck, -1 on contradiction.
function propagate(p, grid, seeds) {
  const W = p.width, H = p.height, lines = W + H;
  const queue = [], inq = new Uint8Array(lines);
  const start = seeds ?? Array.from({ length: lines }, (_, l) => l);
  for (const l of start) if (!inq[l]) { inq[l] = 1; queue.push(l); }
  const buf = new Int8Array(Math.max(W, H));
  for (let head = 0; head < queue.length; head++) {
    const line = queue[head];
    inq[line] = 0;
    const isRow = line < H, len = isRow ? W : H;
    const clue = isRow ? p.rows[line] : p.cols[line - H];
    for (let i = 0; i < len; i++) buf[i] = isRow ? grid[line * W + i] : grid[i * W + (line - H)];
    const a = analyseLine(buf.subarray(0, len), clue);
    if (!a) return -1;
    for (let i = 0; i < len; i++) {
      const idx = isRow ? line * W + i : i * W + (line - H);
      if (grid[idx] !== UNKNOWN) continue;
      let v = UNKNOWN;
      if (a.canFill[i] && !a.canEmpty[i]) v = FILLED;
      else if (a.canEmpty[i] && !a.canFill[i]) v = EMPTY;
      if (v !== UNKNOWN) {
        grid[idx] = v;
        const cross = isRow ? H + i : i;
        if (!inq[cross]) { inq[cross] = 1; queue.push(cross); }
      }
    }
  }
  return grid.includes(UNKNOWN) ? 0 : 1;
}

// Profile search: fill the grid one row at a time. Each column carries its clue automaton state
// (blocks closed, open run length) plus an exact table of which states can still complete in the
// rows left. For the current row, every column yields an allowed-value mask; a placement is a path
// through the row's own automaton DP under those masks, so a row with no placement fails at once
// and each placement tried is column-feasible. Depth-first over rows; the budget counts row nodes,
// never the clock, so two runs agree byte for byte.
function profileSolve(p, known, budget) {
  const W = p.width, H = p.height;
  const cols = [];
  for (let c = 0; c < W; c++) {
    const clue = p.cols[c], k = clue.length;
    const offs = [0];
    for (let j = 0; j < k; j++) offs.push(offs[j] + clue[j] + 1);
    const S = offs[k] + 1;
    const stepF = new Int32Array(S).fill(-1), stepE = new Int32Array(S).fill(-1);
    for (let j = 0; j <= k; j++) {
      for (let t = 0; t <= (j < k ? clue[j] : 0); t++) {
        const s = offs[j] + t;
        if (j < k && t < clue[j]) stepF[s] = s + 1;
        if (t === 0) stepE[s] = s;
        else if (t === clue[j]) stepE[s] = offs[j + 1];
      }
    }
    const ok = new Uint8Array((H + 1) * S);
    for (let s = 0; s < S; s++) ok[H * S + s] = s === offs[k] || (k > 0 && s === offs[k - 1] + clue[k - 1]) ? 1 : 0;
    for (let r = H - 1; r >= 0; r--) {
      const kv = known[r * W + c];
      for (let s = 0; s < S; s++) {
        ok[r * S + s] =
          (kv !== FILLED && stepE[s] >= 0 && ok[(r + 1) * S + stepE[s]]) ||
          (kv !== EMPTY && stepF[s] >= 0 && ok[(r + 1) * S + stepF[s]])
            ? 1
            : 0;
      }
    }
    if (!ok[0]) return null;
    cols.push({ S, stepF, stepE, ok });
  }
  const colState = new Int32Array(W);
  const solution = new Int8Array(W * H);
  const placement = new Int8Array(W);
  function dfsRow(r) {
    if (r === H) return true;
    if (budget.nodes-- <= 0) return false;
    const clue = p.rows[r], k = clue.length, span = W + 1;
    // Allowed values per column from its automaton state, its completion table and any known cell.
    const maskF = new Uint8Array(W), maskE = new Uint8Array(W);
    for (let c = 0; c < W; c++) {
      const col = cols[c], s = colState[c], kv = known[r * W + c];
      const nf = col.stepF[s], ne = col.stepE[s];
      maskF[c] = kv !== EMPTY && nf >= 0 && col.ok[(r + 1) * col.S + nf] ? 1 : 0;
      maskE[c] = kv !== FILLED && ne >= 0 && col.ok[(r + 1) * col.S + ne] ? 1 : 0;
      if (!maskF[c] && !maskE[c]) return false;
    }
    // Row automaton DP under the masks: can[c] = states at cell c that reach an accepting end.
    const stepR = (j, t, v) => {
      if (v === EMPTY) {
        if (t === 0) return j * span;
        if (j < k && t === clue[j]) return (j + 1) * span;
        return -1;
      }
      return j < k && t < clue[j] ? j * span + t + 1 : -1;
    };
    const can = new Array(W + 1);
    can[W] = new Set();
    for (let j = 0; j <= k; j++)
      for (let t = 0; t <= (j < k ? clue[j] : 0); t++)
        if ((j === k && t === 0) || (k > 0 && j === k - 1 && t === clue[j])) can[W].add(j * span + t);
    for (let c = W - 1; c >= 0; c--) {
      const set = new Set();
      for (let j = 0; j <= k; j++) {
        for (let t = 0; t <= (j < k ? clue[j] : 0); t++) {
          const s = j * span + t;
          if (maskF[c] && can[c + 1].has(stepR(j, t, FILLED))) set.add(s);
          else if (maskE[c] && can[c + 1].has(stepR(j, t, EMPTY))) set.add(s);
        }
      }
      if (set.size === 0) return false;
      can[c] = set;
    }
    if (!can[0].has(0)) return false;
    // Enumerate placements by walking the DP, never entering a dead state.
    const walk = (c, s) => {
      if (budget.nodes <= 0) return false;
      if (c === W) {
        const saved = colState.slice();
        for (let i = 0; i < W; i++) {
          solution[r * W + i] = placement[i];
          colState[i] = placement[i] === FILLED ? cols[i].stepF[colState[i]] : cols[i].stepE[colState[i]];
        }
        if (dfsRow(r + 1)) return true;
        colState.set(saved);
        return false;
      }
      const j = Math.floor(s / span), t = s % span;
      if (maskF[c]) {
        const u = stepR(j, t, FILLED);
        if (u >= 0 && can[c + 1].has(u)) {
          placement[c] = FILLED;
          if (walk(c + 1, u)) return true;
        }
      }
      if (maskE[c]) {
        const u = stepR(j, t, EMPTY);
        if (u >= 0 && can[c + 1].has(u)) {
          placement[c] = EMPTY;
          if (walk(c + 1, u)) return true;
        }
      }
      return false;
    };
    return walk(0, 0);
  }
  if (!dfsRow(0)) return null;
  return solution;
}

// Solves one puzzle; on search failure returns the propagated partial grid (unknowns written empty).
// A taller-than-wide puzzle is transposed first, so the profile search takes the fewer steps.
function solve(p, budget) {
  const flip = p.width < p.height;
  const q = flip ? { width: p.height, height: p.width, rows: p.cols, cols: p.rows } : p;
  const grid = new Int8Array(q.width * q.height);
  const st = propagate(q, grid);
  let out = grid;
  if (st === 0) {
    const solved = profileSolve(q, grid, budget);
    if (solved) out = solved;
  }
  if (!flip) return out;
  const back = new Int8Array(p.width * p.height);
  for (let qr = 0; qr < q.height; qr++)
    for (let qc = 0; qc < q.width; qc++) back[qc * p.width + qr] = out[qr * q.width + qc];
  return back;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solve(p, { nodes: 15000 });
  const out = [];
  for (let r = 0; r < p.height; r++) {
    let line = '';
    for (let c = 0; c < p.width; c++) line += grid[r * p.width + c] === FILLED ? '#' : '.';
    out.push(line);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
