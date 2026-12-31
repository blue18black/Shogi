// AI の思考。強い段階は学習したニューラルネットワーク + MCTS（学習と同じ PUCT 探索）、弱い段階は駒の損得だけを見る αβ 探索。
// ニューラルネットワークの計算は net.evaluate(入力, 局面数) → {policy, winrate}（brain.js が用意する）に任せる。
import { Position, encode, moveLabel, N_PLANES, N_ACTIONS, typeOf, moveTo, moveFrom, isDrop, isPromotion, BLACK, OU } from './shogi.js';

export const LEVELS = [
  { name: '入門', note: '1手先の駒の損得だけ見て、ときどき適当に指す' },
  { name: '初級', note: '駒の取り合いを少し先まで読む' },
  { name: '中級', note: 'AIの直感で指す。たまに緩む' },
  { name: '上級', note: 'AIの直感でいちばん良い手を指す（読まない）' },
  { name: '最強', note: '直感に加えて、1手に3秒読む' },
];
export const MAX_PLIES = 512; // これだけ指して終わらなければ引き分け
const C_PUCT = 1.5, FPU_REDUCTION = 0.2;

/* ---------- MCTS ---------- */
class Node {
  constructor() { this.moves = null; this.labels = null; this.prior = null; this.N = null; this.W = null; this.children = null; this.visits = 0; this.terminal = null; this.value = 0; }
}
/** 合法手を求め、終端（詰み・入玉宣言・1 手詰め）かどうかを判定する。 */
function prepare(node, pos) {
  if (node.moves || node.terminal !== null) return;
  const moves = pos.legalMoves(true);
  if (!moves.length) node.terminal = -1;
  else if (pos.canDeclare()) node.terminal = 1;
  else if (!pos.inCheck() && pos.mateIn1()) node.terminal = 1;
  else { node.moves = moves; node.labels = moves.map((m) => moveLabel(m, pos.turn)); }
}
function puct(node) {
  const sq = C_PUCT * Math.sqrt(node.visits + 1), fpu = node.value - FPU_REDUCTION;
  let best = 0, bestScore = -Infinity;
  for (let i = 0; i < node.prior.length; i++) {
    const n = node.N[i], q = n > 0 ? node.W[i] / n : fpu, s = q + (sq * node.prior[i]) / (1 + n);
    if (s > bestScore) { bestScore = s; best = i; }
  }
  return best;
}
function backup(path, value) { // value は葉の手番から見た値。1 段上がるごとに符号が替わる。仮想損失（-1）を取り消す
  let v = value;
  for (let k = path.length - 1; k >= 0; k--) { v = -v; const [node, i] = path[k]; node.W[i] += v + 1; }
}

export class Search {
  constructor(pos, net) {
    this.pos = pos; this.net = net;
    this.root = new Node();
    prepare(this.root, pos);
  }
  selectLeaf(planes, slot) {
    const pos = this.pos, path = [];
    let node = this.root, value = null;
    for (;;) {
      if (node.terminal !== null) { value = node.terminal; break; }
      if (!node.prior) break;
      const i = puct(node);
      const child = node.children[i] ?? (node.children[i] = new Node());
      node.N[i]++; node.W[i]--; node.visits++; // 仮想損失
      path.push([node, i]);
      pos.push(node.moves[i]);
      node = child;
      const rep = pos.repetition(16);
      if (rep !== null) { value = rep; break; }
      if (pos.moveCount >= MAX_PLIES) { value = 0; break; }
      prepare(node, pos);
    }
    if (value === null) encode(pos, planes, slot * N_PLANES * 81);
    for (let k = 0; k < path.length; k++) pos.pop();
    if (value !== null) { backup(path, value); return null; }
    return { node, path };
  }
  expand(leaf, logits, at, winrate) {
    const node = leaf.node;
    if (!node.prior) {
      const n = node.labels.length, p = new Float32Array(n);
      let max = -Infinity, sum = 0;
      for (let i = 0; i < n; i++) max = Math.max(max, logits[at + node.labels[i]]);
      for (let i = 0; i < n; i++) sum += p[i] = Math.exp(logits[at + node.labels[i]] - max);
      for (let i = 0; i < n; i++) p[i] /= sum;
      node.prior = p; node.N = new Float32Array(n); node.W = new Float32Array(n); node.children = new Array(n).fill(null);
      node.value = 2 * winrate - 1;
    }
    backup(leaf.path, 2 * winrate - 1);
  }
  /** simulations 回か timeMs ミリ秒まで読む。onInfo は読みの途中経過（およそ 0.5 秒ごと） */
  async run({ simulations = 400, timeMs = Infinity, batch = 8, onInfo = null, signal = null } = {}) {
    const root = this.root;
    if (root.terminal !== null) return this;
    const planes = new Float32Array(batch * N_PLANES * 81), start = performance.now();
    let told = start;
    while (root.visits < simulations && performance.now() - start < timeMs && !signal?.stop) {
      const leaves = [];
      for (let k = 0; k < Math.min(batch, Math.max(1, simulations - root.visits)); k++) {
        const leaf = this.selectLeaf(planes, leaves.length);
        if (!leaf) continue;
        const collided = leaves.some((l) => l.node === leaf.node);
        leaves.push(leaf);
        if (collided) break; // 同じ葉をもう一度選んだ（未展開の根など）。ここで締め切る
      }
      if (leaves.length) {
        const out = await this.net.evaluate(planes, leaves.length);
        leaves.forEach((leaf, k) => this.expand(leaf, out.policy, k * N_ACTIONS, out.winrate[k]));
      }
      if (onInfo && performance.now() - told > 500) { told = performance.now(); onInfo(this.info()); }
    }
    return this;
  }
  best() {
    const r = this.root;
    let best = 0;
    for (let i = 1; i < r.N.length; i++) if (r.N[i] > r.N[best] || (r.N[i] === r.N[best] && r.prior[i] > r.prior[best])) best = i;
    return r.moves[best];
  }
  /** 根の手番から見た勝率（0〜1） */
  winrate() {
    const r = this.root;
    if (r.terminal !== null) return (r.terminal + 1) / 2;
    if (!r.visits) return (r.value + 1) / 2;
    let w = 0;
    for (let i = 0; i < r.W.length; i++) w += r.W[i];
    return (w / r.visits + 1) / 2;
  }
  pv(max = 12) {
    const out = [];
    let node = this.root;
    while (node?.prior && node.visits > 0 && out.length < max) {
      let i = 0;
      for (let k = 1; k < node.N.length; k++) if (node.N[k] > node.N[i]) i = k;
      out.push(node.moves[i]);
      node = node.children[i];
    }
    return out;
  }
  info() {
    const pos = this.pos, pv = this.pv(), usi = [];
    for (const m of pv) { usi.push(pos.usi(m)); pos.push(m, true); }
    for (let k = 0; k < pv.length; k++) pos.pop();
    return { winrate: this.winrate(), pv: usi, visits: this.root.visits };
  }
}

/* ---------- 駒の損得だけを見る αβ 探索（弱い段階用） ---------- */
const PIECE_VALUE = [0, 90, 315, 405, 495, 855, 990, 540, 0, 540, 540, 540, 540, 945, 1395];
const UNPROMOTED = [0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6];
const HAND_VALUE = [90, 315, 405, 495, 540, 855, 990];
const MATE = 32000, INF = 1 << 20, QS_MAX = 6;

function material(pos) {
  let s = 0;
  for (let i = 0; i < 81; i++) { const p = pos.board[i]; if (p) s += (p >> 4 ? -1 : 1) * PIECE_VALUE[p & 15]; }
  for (let i = 0; i < 7; i++) s += HAND_VALUE[i] * (pos.hands[0][i] - pos.hands[1][i]);
  return pos.turn === BLACK ? s : -s;
}
function gain(pos, m) {
  if (isDrop(m)) return 0;
  let g = 0;
  const cap = typeOf(pos.board[moveTo(m)]);
  if (cap) g += PIECE_VALUE[cap] + PIECE_VALUE[UNPROMOTED[cap]];
  if (isPromotion(m)) { const t = typeOf(pos.board[moveFrom(m)]); g += PIECE_VALUE[t + 8] - PIECE_VALUE[t]; }
  return g;
}
function orderKey(pos, m) {
  if (isDrop(m)) return 0;
  const cap = typeOf(pos.board[moveTo(m)]), t = typeOf(pos.board[moveFrom(m)]);
  return (cap ? 100000 + 10 * PIECE_VALUE[cap] - PIECE_VALUE[t] : 0) + (isPromotion(m) ? 1000 + PIECE_VALUE[t + 8] - PIECE_VALUE[t] : 0);
}
const ordered = (pos, moves) => moves.map((m) => [orderKey(pos, m), m]).sort((a, b) => b[0] - a[0]).map((x) => x[1]);

function quiesce(pos, alpha, beta, mat, ply, q) {
  const check = pos.inCheck();
  let best, moves;
  if (check) {
    moves = pos.legalMoves(false);
    if (!moves.length) return -(MATE - ply);
    best = -INF;
  } else {
    best = mat;
    if (best >= beta || q >= QS_MAX) return best;
    alpha = Math.max(alpha, best);
    moves = pos.legalMoves(false).filter((m) => !isDrop(m) && pos.board[moveTo(m)]);
  }
  if (q >= QS_MAX) return mat;
  for (const m of ordered(pos, moves)) {
    const g = gain(pos, m);
    pos.push(m);
    const v = -quiesce(pos, -beta, -alpha, -(mat + g), ply + 1, q + 1);
    pos.pop();
    if (v > best) { best = v; if (v > alpha) { alpha = v; if (alpha >= beta) break; } }
  }
  return best;
}
function negamax(pos, depth, alpha, beta, mat, ply) {
  const rep = pos.repetition(16);
  if (rep !== null) return rep === 0 ? 0 : rep * (MATE - ply);
  if (depth <= 0) return quiesce(pos, alpha, beta, mat, ply, 0);
  const moves = pos.legalMoves(false);
  if (!moves.length) return -(MATE - ply);
  let best = -INF;
  for (const m of ordered(pos, moves)) {
    const g = gain(pos, m);
    pos.push(m);
    const v = -negamax(pos, depth - 1, -beta, -alpha, -(mat + g), ply + 1);
    pos.pop();
    if (v > best) { best = v; if (v > alpha) { alpha = v; if (alpha >= beta) break; } }
  }
  return best;
}
/** 深さ depth まで読んで最善手を返す（同じ点の手が複数あれば、その中から選ぶ）。 */
export function alphabeta(pos, depth, random = Math.random) {
  const m1 = pos.inCheck() ? 0 : pos.mateIn1();
  if (m1) return m1;
  const mat = material(pos);
  const scored = ordered(pos, pos.legalMoves(false)).map((m) => {
    const g = gain(pos, m);
    pos.push(m);
    const v = -negamax(pos, depth - 1, -INF, INF, -(mat + g), 1);
    pos.pop();
    return [v, m];
  });
  const top = Math.max(...scored.map((x) => x[0]));
  const best = scored.filter((x) => x[0] >= top - 10);
  return best[Math.floor(random() * best.length)][1];
}

/* ---------- 段階ごとの指し方 ---------- */
/** 1 局面をニューラルネットワークで評価し、合法手ごとの事前確率と手番側の勝率を返す。 */
async function intuition(pos, net) {
  const planes = new Float32Array(N_PLANES * 81);
  encode(pos, planes);
  const { policy, winrate } = await net.evaluate(planes, 1);
  const moves = pos.legalMoves(true), logits = moves.map((m) => policy[moveLabel(m, pos.turn)]);
  const max = Math.max(...logits), e = logits.map((l) => Math.exp(l - max)), sum = e.reduce((a, b) => a + b, 0);
  return { moves, prior: e.map((x) => x / sum), winrate: winrate[0] };
}

/**
 * 段階 level（1〜5）で 1 手考える。返り値 {move: USI か 'declare'（入玉宣言）, info: {winrate, pv, visits} | null}
 * winrate は手番側から見た値。net が要らない段階（1, 2）では net を使わない。
 */
export async function think(pos, level, net, { timeMs = 3000, onInfo = null, signal = null, random = Math.random } = {}) {
  if (pos.canDeclare()) return { move: 'declare', info: { winrate: 1, pv: [], visits: 0 } };
  const legal = pos.legalMoves(true);
  if (legal.length === 1) return { move: pos.usi(legal[0]), info: null };
  if (level <= 2) {
    const m = level === 1 && random() < 0.3 ? legal[Math.floor(random() * legal.length)] : alphabeta(pos, level, random);
    return { move: pos.usi(m), info: null };
  }
  const m1 = pos.inCheck() ? 0 : pos.mateIn1();
  if (m1) return { move: pos.usi(m1), info: { winrate: 1, pv: [pos.usi(m1)], visits: 0 } };
  if (level <= 4) {
    const { moves, prior, winrate } = await intuition(pos, net);
    let i = prior.indexOf(Math.max(...prior));
    if (level === 3) { // 確率の高い 4 手の中から、確率に応じて選ぶ（温度を上げて少し散らす）
      const top = prior.map((p, k) => [p ** 0.7, k]).sort((a, b) => b[0] - a[0]).slice(0, 4);
      let r = random() * top.reduce((s, x) => s + x[0], 0);
      for (const [p, k] of top) { if ((r -= p) <= 0) { i = k; break; } }
    }
    return { move: pos.usi(moves[i]), info: { winrate, pv: [pos.usi(moves[i])], visits: 1 } };
  }
  const search = await new Search(pos, net).run({ simulations: 50000, timeMs, batch: net.batch ?? 8, onInfo, signal });
  return { move: pos.usi(search.best()), info: search.info() };
}

/** 形勢を見るための読み（評価値と読み筋の表示用）。手番側から見た勝率を返す */
export async function analyze(pos, net, { timeMs = 400, simulations = 200, signal = null } = {}) {
  if (pos.canDeclare()) return { winrate: 1, pv: [], visits: 0 };
  const search = await new Search(pos, net).run({ simulations, timeMs, batch: net.batch ?? 8, signal });
  return search.info();
}

export { Position, OU };
