// 駒の絵（自作）。100×100 の枠に五角形の駒と文字を描く。後手の駒は逆さに描く。
import { BLACK, OU, typeOf, colorOf } from './shogi.js';

/** 駒の上の文字（成り駒は 1 文字の書き方） */
export const KANJI = ['', '歩', '香', '桂', '銀', '角', '飛', '金', '玉', 'と', '杏', '圭', '全', '馬', '龍'];
/** 読み上げ・棋譜用の名前 */
export const NAMES = ['', '歩', '香', '桂', '銀', '角', '飛', '金', '玉', 'と', '成香', '成桂', '成銀', '馬', '龍'];
/** 駒の大きさ（玉がいちばん大きく、歩がいちばん小さい） */
export const SCALE = [0, 0.8, 0.83, 0.86, 0.9, 0.95, 0.95, 0.9, 1, 0.8, 0.83, 0.86, 0.9, 0.95, 0.95];
export const kanjiOf = (p) => (typeOf(p) === OU && colorOf(p) !== BLACK ? '王' : KANJI[typeOf(p)]);

/** 五角形の頂点（中心 cx, cy、幅 w・高さ h）。上がとがっている */
export function outline(w, h, cx = 50, cy = 52) {
  const t = cy - h / 2, b = cy + h / 2;
  return [[cx, t], [cx + w * 0.4, t + h * 0.2], [cx + w / 2, b], [cx - w / 2, b], [cx - w * 0.4, t + h * 0.2]];
}

/** 駒のコード（shogi.js の番号）から駒の絵を作る */
export function pieceSvg(p) {
  const t = typeOf(p), s = SCALE[t], w = 74 * s, h = 88 * s;
  const pts = outline(w, h).map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const flip = colorOf(p) !== BLACK ? ' transform="rotate(180 50 50)"' : '';
  return `<svg viewBox="0 0 100 100" class="koma${t > OU ? ' promoted' : ''}" aria-hidden="true"><g${flip}>` +
    `<polygon points="${pts}"/><text x="50" y="${(56 + 6 * s).toFixed(1)}" font-size="${(50 * s).toFixed(1)}">${kanjiOf(p)}</text></g></svg>`;
}
