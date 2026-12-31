// 棋譜の書き方（「▲７六歩」のような日本語の表記と、KIF 形式の書き出し）。
import { BLACK, OU, KI, GI, TO, NY, NK, NG, typeOf, colorOf, fileOf, rankOf, moveTo, moveFrom, isDrop, isPromotion, dropType, canPromoteType } from './shogi.js';
import { NAMES } from './pieces.js';

const DIGIT = '０１２３４５６７８９';
const RANK = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];
const inZone = (c, s) => (c === BLACK ? rankOf(s) <= 2 : rankOf(s) >= 6);
export const squareName = (s) => DIGIT[fileOf(s) + 1] + RANK[rankOf(s)];

/** 手番側から見た動きの向き: 上（前へ）・引（後ろへ）・寄（横へ） */
function direction(c, from, to) {
  const dy = (rankOf(from) - rankOf(to)) * (c === BLACK ? 1 : -1);
  return dy > 0 ? '上' : dy < 0 ? '引' : '寄';
}

/** 指す前の局面 pos で、手 m の名前（「７六歩」「同　銀右」「５五角打」「２二角成」など。先後の記号は付けない） */
export function moveName(pos, m, prevTo = -1) {
  const to = moveTo(m), c = pos.turn;
  const where = to === prevTo ? '同　' : squareName(to);
  if (isDrop(m)) {
    const t = dropType(m);
    // 盤上の同じ駒も同じマスに動けるときだけ「打」を付ける
    const also = pos.legalMoves(true).some((x) => !isDrop(x) && moveTo(x) === to && typeOf(pos.board[moveFrom(x)]) === t);
    return where + NAMES[t] + (also ? '打' : '');
  }
  const from = moveFrom(m), p = pos.board[from], t = typeOf(p);
  let name = t === OU && c !== BLACK ? '王' : NAMES[t];
  // 同じ種類の駒がほかにも同じマスへ動けるときは、どの駒かを書き添える
  const rivals = [...new Set(pos.legalMoves(true).filter((x) => !isDrop(x) && moveTo(x) === to && moveFrom(x) !== from && pos.board[moveFrom(x)] === p).map(moveFrom))];
  if (rivals.length) {
    const dir = direction(c, from, to), same = rivals.filter((r) => direction(c, r, to) === dir);
    if (!same.length) name += dir;
    else {
      // 手番側から見て右（先手なら 1筋の側）にあるか
      const right = (s) => (c === BLACK ? -fileOf(s) : fileOf(s));
      const straight = fileOf(from) === fileOf(to) && dir === '上';
      const goldLike = [KI, GI, TO, NY, NK, NG].includes(t);
      if (straight && goldLike) name += '直';
      else if (same.every((r) => right(from) > right(r))) name += '右' + (rivals.length > same.length ? dir : '');
      else if (same.every((r) => right(from) < right(r))) name += '左' + (rivals.length > same.length ? dir : '');
      else name += dir;
    }
  }
  if (isPromotion(m)) name += '成';
  else if (canPromoteType(t) && (inZone(c, from) || inZone(c, to))) name += '不成';
  return where + name;
}

/** 棋譜の 1 手を KIF の書き方で（「７六歩(77)」「５五角打」） */
function kifMove(pos, m, prevTo) {
  const name = moveName(pos, m, prevTo).replace('　', '　');
  return isDrop(m) ? name : `${name}(${fileOf(moveFrom(m)) + 1}${rankOf(moveFrom(m)) + 1})`;
}

/**
 * KIF 形式の棋譜。moves は USI の手の列、players = {black, white}、end = {text, winner} は終局の書き方
 * （end.text は「投了」「詰み」「千日手」「入玉宣言」「持将棋」など。winner は 0/1/null）
 */
export function kif(Position, moves, players, end) {
  const d = new Date(), pad = (n) => String(n).padStart(2, '0');
  const lines = [
    '# ---- 将棋 自作AIと対戦 ----',
    `開始日時：${d.getFullYear()}/${pad(d.getMonth() + 1)}/${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:00`,
    '手合割：平手',
    `先手：${players.black}`,
    `後手：${players.white}`,
    '手数----指手---------消費時間--',
  ];
  const pos = new Position();
  let prev = -1;
  moves.forEach((u, i) => {
    const m = pos.parseUsi(u);
    lines.push(`${String(i + 1).padStart(4)} ${kifMove(pos, m, prev)}`);
    prev = moveTo(m);
    pos.push(m);
  });
  if (end) {
    lines.push(`${String(moves.length + 1).padStart(4)} ${end.text}`);
    const who = end.winner === null || end.winner === undefined ? null : end.winner === BLACK ? '先手' : '後手';
    lines.push(who ? `まで${moves.length}手で${who}の勝ち` : `まで${moves.length}手で引き分け`);
  }
  return lines.join('\n') + '\n';
}

/** 手の列を「▲７六歩 △３四歩 …」に（読み筋の表示用）。pos は指す前の局面（終わったら元に戻す） */
export function lineNames(pos, usis, prevTo = -1) {
  const out = [];
  let n = 0;
  for (const u of usis) {
    const m = pos.parseUsi(u);
    if (!m) break;
    out.push((pos.turn === BLACK ? '▲' : '△') + moveName(pos, m, prevTo));
    prevTo = moveTo(m);
    pos.push(m);
    n++;
  }
  for (let i = 0; i < n; i++) pos.pop();
  return out;
}

export { colorOf };
