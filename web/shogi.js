// 将棋のルール（盤・合法手・王手・打ち歩詰め・千日手・入玉宣言）と、AI に渡す入力特徴量・指し手番号。
// 画面と AI（Worker）の両方で使う。番号の付け方は学習に使った cshogi と同じにしてある（test/ で照合）。
//
// マス番号 = 筋×9 + 段（1筋=0 … 9筋=8、一段=0 … 九段=8）。先手は段の小さい方へ進む。
// 駒 = 種類 | 手番<<4（後手の駒は +16）。種類の番号も cshogi と同じ。
// 指し手 = 行き先 | 元<<7 | 成り<<14。駒打ちの「元」は 81 + 持ち駒の番号。

export const BLACK = 0, WHITE = 1;
export const FU = 1, KY = 2, KE = 3, GI = 4, KA = 5, HI = 6, KI = 7, OU = 8;
export const TO = 9, NY = 10, NK = 11, NG = 12, UM = 13, RY = 14;
/** 持ち駒の並び（cshogi の HAND_PIECES と同じ: 歩香桂銀金角飛） */
export const HAND = [FU, KY, KE, GI, KI, KA, HI];
const HAND_INDEX = [-1, 0, 1, 2, 3, 5, 6, 4];
export const N_PLANES = 119;
export const N_ACTIONS = 27 * 81;
export const START = 'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1';

export const colorOf = (p) => p >> 4;
export const typeOf = (p) => p & 15;
export const fileOf = (s) => (s / 9) | 0;
export const rankOf = (s) => s % 9;
export const moveTo = (m) => m & 127;
export const moveFrom = (m) => (m >> 7) & 127;
export const isDrop = (m) => moveFrom(m) >= 81;
export const isPromotion = (m) => (m >> 14) & 1;
export const dropType = (m) => HAND[moveFrom(m) - 81];
const makeMove = (from, to, promote = 0) => to | (from << 7) | (promote << 14);
export const canPromoteType = (t) => t >= FU && t <= HI;
const inZone = (c, s) => (c === BLACK ? rankOf(s) <= 2 : rankOf(s) >= 6);

/* ---------- 駒の動き（先手から見た向き。段の -1 が前） ---------- */
const KING = [[0, -1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1], [1, 1], [-1, 1]];
const GOLD = [[0, -1], [1, -1], [-1, -1], [1, 0], [-1, 0], [0, 1]];
const DIAG = [[1, -1], [-1, -1], [1, 1], [-1, 1]];
const ORTH = [[0, -1], [1, 0], [-1, 0], [0, 1]];
const STEP = {
  [FU]: [[0, -1]], [KE]: [[1, -2], [-1, -2]], [GI]: [[0, -1], [1, -1], [-1, -1], [1, 1], [-1, 1]],
  [KI]: GOLD, [OU]: KING, [TO]: GOLD, [NY]: GOLD, [NK]: GOLD, [NG]: GOLD, [UM]: ORTH, [RY]: DIAG,
};
const SLIDE = { [KY]: [[0, -1]], [KA]: DIAG, [HI]: ORTH, [UM]: DIAG, [RY]: ORTH };

// 表: STEPS[手番][種類][マス] = 1 歩で行けるマス、RAYS[手番][種類][マス] = 走る方向ごとのマスの並び
const STEPS = [[], []], RAYS = [[], []];
for (const c of [BLACK, WHITE]) {
  const sign = c === BLACK ? 1 : -1;
  for (let t = 1; t <= 14; t++) {
    STEPS[c][t] = []; RAYS[c][t] = [];
    for (let s = 0; s < 81; s++) {
      const f = fileOf(s), r = rankOf(s);
      STEPS[c][t][s] = (STEP[t] ?? []).map(([df, dr]) => [f + df * sign, r + dr * sign])
        .filter(([x, y]) => x >= 0 && x < 9 && y >= 0 && y < 9).map(([x, y]) => x * 9 + y);
      RAYS[c][t][s] = (SLIDE[t] ?? []).map(([df, dr]) => {
        const ray = [];
        for (let x = f + df * sign, y = r + dr * sign; x >= 0 && x < 9 && y >= 0 && y < 9; x += df * sign, y += dr * sign) ray.push(x * 9 + y);
        return ray;
      }).filter((ray) => ray.length);
    }
  }
}
const STEP_TYPES = [FU, KE, GI, KI, OU, TO, NY, NK, NG, UM, RY];

/* ---------- 局面の同一判定用のハッシュ（再現できるよう、決まった種から作る） ---------- */
function random32(seed) {
  return () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t ^= t + Math.imul(t ^ (t >>> 7), 61 | t); return (t ^ (t >>> 14)) >>> 0; };
}
const rnd = random32(20261231);
const Z_BOARD = Array.from({ length: 32 * 81 }, () => [rnd(), rnd()]);
const Z_HAND = Array.from({ length: 2 * 7 * 19 }, () => [rnd(), rnd()]);
const Z_TURN = [rnd(), rnd()];

/* ---------- 文字との変換 ---------- */
const SFEN_PIECE = { P: FU, L: KY, N: KE, S: GI, B: KA, R: HI, G: KI, K: OU };
const PIECE_SFEN = ['', 'P', 'L', 'N', 'S', 'B', 'R', 'G', 'K'];
export const squareUsi = (s) => `${fileOf(s) + 1}${String.fromCharCode(97 + rankOf(s))}`;
export const parseSquare = (u) => (u.charCodeAt(0) - 49) * 9 + (u.charCodeAt(1) - 97);

export class Position {
  constructor(sfen = START) {
    this.board = new Int8Array(81);
    this.hands = [new Int8Array(7), new Int8Array(7)];
    this.turn = BLACK;
    this.king = [-1, -1];
    this.stack = []; // 戻すための記録 {m, captured}
    this.keys = []; // 局面ごとのハッシュ（千日手の判定）
    this.checks = []; // 局面ごとの「手番側が王手されているか」
    this.setSfen(sfen);
  }

  copy() {
    const p = Object.create(Position.prototype);
    p.board = this.board.slice(); p.hands = [this.hands[0].slice(), this.hands[1].slice()];
    p.turn = this.turn; p.king = [...this.king]; p.startPly = this.startPly;
    p.stack = this.stack.slice(); p.keys = this.keys.slice(); p.checks = this.checks.slice();
    return p;
  }

  setSfen(sfen) {
    const [board, turn, hands, ply] = sfen.trim().split(/\s+/);
    this.board.fill(0); this.hands[0].fill(0); this.hands[1].fill(0);
    const rows = board.split('/');
    if (rows.length !== 9) throw new Error(`SFEN が読めません: ${sfen}`);
    rows.forEach((row, r) => {
      let f = 8, plus = false;
      for (const ch of row) {
        if (ch === '+') { plus = true; continue; }
        if (ch >= '1' && ch <= '9') { f -= +ch; continue; }
        const t = SFEN_PIECE[ch.toUpperCase()];
        if (!t || f < 0) throw new Error(`SFEN が読めません: ${sfen}`);
        const c = ch === ch.toUpperCase() ? BLACK : WHITE;
        this.board[f * 9 + r] = (plus ? t + 8 : t) | (c << 4);
        f--; plus = false;
      }
    });
    if (hands && hands !== '-') {
      let n = 0;
      for (const ch of hands) {
        if (ch >= '0' && ch <= '9') { n = n * 10 + +ch; continue; }
        const c = ch === ch.toUpperCase() ? BLACK : WHITE;
        this.hands[c][HAND_INDEX[SFEN_PIECE[ch.toUpperCase()]]] += n || 1;
        n = 0;
      }
    }
    this.turn = turn === 'w' ? WHITE : BLACK;
    this.startPly = +(ply ?? 1) || 1;
    this.king = [-1, -1];
    for (let s = 0; s < 81; s++) if (typeOf(this.board[s]) === OU) this.king[colorOf(this.board[s])] = s;
    this.stack = []; this.keys = [this.hash()]; this.checks = [this.inCheck()];
  }

  sfen() {
    const rows = [];
    for (let r = 0; r < 9; r++) {
      let row = '', empty = 0;
      for (let f = 8; f >= 0; f--) {
        const p = this.board[f * 9 + r];
        if (!p) { empty++; continue; }
        if (empty) { row += empty; empty = 0; }
        const t = typeOf(p), base = t > OU ? t - 8 : t, ch = PIECE_SFEN[base];
        row += (t > OU ? '+' : '') + (colorOf(p) === BLACK ? ch : ch.toLowerCase());
      }
      rows.push(row + (empty || ''));
    }
    let hands = '';
    for (const c of [BLACK, WHITE]) for (const t of [HI, KA, KI, GI, KE, KY, FU]) {
      const n = this.hands[c][HAND_INDEX[t]], ch = c === BLACK ? PIECE_SFEN[t] : PIECE_SFEN[t].toLowerCase();
      if (n) hands += (n > 1 ? n : '') + ch;
    }
    return `${rows.join('/')} ${this.turn === BLACK ? 'b' : 'w'} ${hands || '-'} ${this.ply + 1}`;
  }

  get ply() { return this.startPly - 1 + this.stack.length; }
  /** 対局の始めからの手数（0 から） */
  get moveCount() { return this.stack.length; }

  hash() {
    let a = this.turn ? Z_TURN[0] : 0, b = this.turn ? Z_TURN[1] : 0;
    for (let s = 0; s < 81; s++) if (this.board[s]) { const z = Z_BOARD[this.board[s] * 81 + s]; a ^= z[0]; b ^= z[1]; }
    for (let c = 0; c < 2; c++) for (let i = 0; i < 7; i++) { const z = Z_HAND[(c * 7 + i) * 19 + this.hands[c][i]]; a ^= z[0]; b ^= z[1]; }
    return (a >>> 0) * 2097152 + (b >>> 11); // 53 ビットに収める
  }

  /** 色 c の駒がマス s に利いているか。 */
  attacked(s, c) {
    const b = this.board, o = 1 - c, hi = c << 4;
    for (const t of STEP_TYPES) for (const a of STEPS[o][t][s]) if (b[a] === (t | hi)) return true;
    for (const ray of RAYS[o][HI][s]) for (const a of ray) { const p = b[a]; if (!p) continue; if (colorOf(p) === c && (typeOf(p) === HI || typeOf(p) === RY)) return true; break; }
    for (const ray of RAYS[o][KA][s]) for (const a of ray) { const p = b[a]; if (!p) continue; if (colorOf(p) === c && (typeOf(p) === KA || typeOf(p) === UM)) return true; break; }
    for (const a of RAYS[o][KY][s][0] ?? []) { const p = b[a]; if (!p) continue; if (p === (KY | hi)) return true; break; }
    return false;
  }
  inCheck(c = this.turn) { return this.king[c] >= 0 && this.attacked(this.king[c], 1 - c); }

  /** 駒 p（マス s）が利いているマスを f に渡す（自分の駒のマスも含む）。 */
  eachAttack(s, p, f) {
    const c = colorOf(p), t = typeOf(p);
    for (const a of STEPS[c][t][s]) f(a);
    for (const ray of RAYS[c][t][s]) for (const a of ray) { f(a); if (this.board[a]) break; }
  }

  /** 王の安全を確かめる前の指し手。all=false なら歩・角・飛の不成を除く（AI が学習した手と同じ） */
  pseudoMoves(all = true) {
    const out = [], b = this.board, c = this.turn;
    for (let s = 0; s < 81; s++) {
      const p = b[s];
      if (!p || colorOf(p) !== c) continue;
      const t = typeOf(p);
      const add = (to) => {
        const q = b[to];
        if (q && colorOf(q) === c) return false;
        if (canPromoteType(t) && (inZone(c, s) || inZone(c, to))) {
          out.push(makeMove(s, to, 1));
          const r = c === BLACK ? rankOf(to) : 8 - rankOf(to);
          const must = ((t === FU || t === KY) && r === 0) || (t === KE && r <= 1);
          if (!must && (all || t === GI || t === KE || t === KY)) out.push(makeMove(s, to, 0));
        } else out.push(makeMove(s, to, 0));
        return !q;
      };
      for (const to of STEPS[c][t][s]) add(to);
      for (const ray of RAYS[c][t][s]) for (const to of ray) if (!add(to) || b[to]) break;
    }
    const h = this.hands[c];
    let pawnFiles = 0;
    if (h[0]) for (let s = 0; s < 81; s++) if (b[s] === (FU | (c << 4))) pawnFiles |= 1 << fileOf(s);
    for (let i = 0; i < 7; i++) {
      if (!h[i]) continue;
      const t = HAND[i];
      for (let to = 0; to < 81; to++) {
        if (b[to]) continue;
        const r = c === BLACK ? rankOf(to) : 8 - rankOf(to);
        if ((t === FU || t === KY) && r === 0) continue;
        if (t === KE && r <= 1) continue;
        if (t === FU && pawnFiles & (1 << fileOf(to))) continue;
        out.push(makeMove(81 + i, to));
      }
    }
    return out;
  }

  /** 合法手か（王手放置・打ち歩詰めを除く）。m は pseudoMoves の手。 */
  isLegal(m) {
    const c = this.turn;
    this.push(m, true);
    let ok = !this.inCheck(c);
    // 打ち歩詰め: 歩を打って王手をかけ、相手に合法手がなければ反則
    if (ok && isDrop(m) && dropType(m) === FU && this.inCheck()) ok = this.hasLegalMove();
    this.pop();
    return ok;
  }
  legalMoves(all = true) { return this.pseudoMoves(all).filter((m) => this.isLegal(m)); }
  hasLegalMove() { for (const m of this.pseudoMoves(false)) if (this.isLegal(m)) return true; return false; }

  /** 指す。quick=true なら千日手用の記録を省く（合法手の確認用） */
  push(m, quick = false) {
    const b = this.board, c = this.turn, to = moveTo(m), from = moveFrom(m);
    const captured = b[to];
    if (from >= 81) {
      const i = from - 81;
      b[to] = HAND[i] | (c << 4);
      this.hands[c][i]--;
    } else {
      const p = b[from];
      b[from] = 0;
      b[to] = isPromotion(m) ? p + 8 : p;
      if (typeOf(p) === OU) this.king[c] = to;
      if (captured) {
        const t = typeOf(captured), base = t > OU ? t - 8 : t;
        if (base === OU) this.king[1 - c] = -1;
        else this.hands[c][HAND_INDEX[base]]++;
      }
    }
    this.turn = 1 - c;
    this.stack.push({ m, captured, quick });
    if (!quick) { this.keys.push(this.hash()); this.checks.push(this.inCheck()); }
  }

  pop() {
    const { m, captured, quick } = this.stack.pop();
    if (!quick) { this.keys.pop(); this.checks.pop(); }
    const b = this.board, c = 1 - this.turn, to = moveTo(m), from = moveFrom(m);
    this.turn = c;
    if (from >= 81) {
      b[to] = 0;
      this.hands[c][from - 81]++;
    } else {
      const p = b[to];
      b[from] = isPromotion(m) ? p - 8 : p;
      b[to] = captured;
      if (typeOf(p) === OU) this.king[c] = from;
      if (captured) {
        const t = typeOf(captured), base = t > OU ? t - 8 : t;
        if (base === OU) this.king[1 - c] = to;
        else this.hands[c][HAND_INDEX[base]]--;
      }
    }
    return m;
  }

  /** 1 手詰めの手（なければ 0）。王手されていないときに使う */
  mateIn1() {
    const c = this.turn;
    for (const m of this.legalMoves(false)) {
      this.push(m, true);
      const mate = this.inCheck() && !this.hasLegalMove();
      this.pop();
      if (mate) return m;
    }
    return 0;
  }

  /** 入玉宣言できるか（27 点法: 先手 28 点・後手 27 点以上、敵陣に玉と 10 枚以上、王手されていない）。 */
  canDeclare() {
    const c = this.turn, k = this.king[c];
    if (k < 0 || !inZone(c, k) || this.inCheck()) return false;
    let count = 0, points = 0;
    for (let s = 0; s < 81; s++) {
      const p = this.board[s];
      if (!p || colorOf(p) !== c || s === k || !inZone(c, s)) continue;
      const t = typeOf(p);
      count++;
      points += t === KA || t === HI || t === UM || t === RY ? 5 : 1;
    }
    const h = this.hands[c];
    points += h[0] + h[1] + h[2] + h[3] + h[4] + 5 * (h[5] + h[6]);
    return count >= 10 && points >= (c === BLACK ? 28 : 27);
  }

  /** 探索用の千日手判定（cshogi の is_draw(16) と同じ考え方）。
   *  同じ局面が 16 手以内にあれば、手番側から見た値（0 = 引き分け、+1 = 相手が王手をかけ続けた、-1 = 自分がかけ続けた）。なければ null */
  repetition(limit = 16) {
    const n = this.keys.length - 1, key = this.keys[n];
    for (let i = n - 4; i >= 0 && i >= n - limit; i -= 2) {
      if (this.keys[i] !== key) continue;
      let theyCheck = true, weCheck = true;
      for (let j = n; j > i; j -= 2) if (!this.checks[j]) theyCheck = false;
      for (let j = n - 1; j > i; j -= 2) if (!this.checks[j]) weCheck = false;
      return theyCheck ? 1 : weCheck ? -1 : 0;
    }
    return null;
  }

  /** 対局の千日手（同じ局面 4 回）。{draw} か {loser}（王手をかけ続けた側）か null */
  sennichite() {
    const n = this.keys.length - 1, key = this.keys[n], seen = [];
    for (let i = n; i >= 0; i -= 2) if (this.keys[i] === key) seen.push(i);
    if (seen.length < 4) return null;
    const first = seen[seen.length - 1];
    let theyCheck = true, weCheck = true;
    for (let j = n; j > first; j -= 2) if (!this.checks[j]) theyCheck = false;
    for (let j = n - 1; j > first; j -= 2) if (!this.checks[j]) weCheck = false;
    if (theyCheck) return { loser: 1 - this.turn };
    if (weCheck) return { loser: this.turn };
    return { draw: true };
  }

  usi(m) {
    const to = squareUsi(moveTo(m));
    if (isDrop(m)) return `${PIECE_SFEN[dropType(m)]}*${to}`;
    return squareUsi(moveFrom(m)) + to + (isPromotion(m) ? '+' : '');
  }
  /** USI の文字列 → 合法手（合法でなければ 0） */
  parseUsi(u) {
    return this.legalMoves(true).find((m) => this.usi(m) === u) ?? 0;
  }
}

/* ---------- AI の入力特徴量（cshogi.dlshogi.make_input_features と同じ 119 枚） ---------- */
// 手番側・相手の順に、駒の位置 14 枚・駒の種類ごとの利き 14 枚・利きの数（1/2/3 以上）3 枚 = 31 枚ずつ、
// 持ち駒（歩 8・香 4・桂 4・銀 4・金 4・角 2・飛 2 = 28 枚）ずつ、最後に王手 1 枚。後手番は盤を 180 度回す。
const HAND_MAX = [8, 4, 4, 4, 4, 2, 2];
const HAND_OFFSET = [0, 8, 12, 16, 20, 24, 26];
const counts = new Int8Array(2 * 81);
/** out: Float32Array(119×81) に書く（0 で埋めてから）。 */
export function encode(pos, out, at = 0) {
  out.fill(0, at, at + N_PLANES * 81);
  counts.fill(0);
  const c = pos.turn, rot = c === WHITE ? (s) => 80 - s : (s) => s;
  for (let s = 0; s < 81; s++) {
    const p = pos.board[s];
    if (!p) continue;
    const rel = colorOf(p) === c ? 0 : 1, t = typeOf(p), base = at + rel * 31 * 81;
    out[base + (t - 1) * 81 + rot(s)] = 1;
    pos.eachAttack(s, p, (a) => { out[base + (13 + t) * 81 + rot(a)] = 1; counts[rel * 81 + rot(a)]++; });
  }
  for (let rel = 0; rel < 2; rel++) for (let s = 0; s < 81; s++) {
    const n = counts[rel * 81 + s], base = at + (rel * 31 + 28) * 81 + s;
    if (n >= 1) out[base] = 1;
    if (n >= 2) out[base + 81] = 1;
    if (n >= 3) out[base + 162] = 1;
  }
  for (let rel = 0; rel < 2; rel++) {
    const h = pos.hands[rel === 0 ? c : 1 - c];
    for (let i = 0; i < 7; i++) for (let k = 0; k < Math.min(h[i], HAND_MAX[i]); k++)
      out.fill(1, at + (62 + rel * 28 + HAND_OFFSET[i] + k) * 81, at + (63 + rel * 28 + HAND_OFFSET[i] + k) * 81);
  }
  if (pos.inCheck()) out.fill(1, at + 118 * 81, at + 119 * 81);
  return out;
}

/** 指し手 → 方策の番号（cshogi.dlshogi.make_move_label と同じ。方向 × 81 + 行き先、後手番は盤を回す） */
export function moveLabel(m, c) {
  let to = moveTo(m), from = moveFrom(m);
  if (c === WHITE) to = 80 - to;
  if (from >= 81) return (19 + HAND[from - 81]) * 81 + to;
  if (c === WHITE) from = 80 - from;
  const dx = fileOf(to) - fileOf(from), dy = rankOf(to) - rankOf(from);
  let dir;
  if (dy === -2 && dx === 1) dir = 8; else if (dy === -2 && dx === -1) dir = 9;
  else if (dy < 0) dir = dx === 0 ? 0 : dx > 0 ? 1 : 2;
  else if (dy === 0) dir = dx > 0 ? 3 : 4;
  else dir = dx === 0 ? 5 : dx > 0 ? 6 : 7;
  return (dir + (isPromotion(m) ? 10 : 0)) * 81 + to;
}
