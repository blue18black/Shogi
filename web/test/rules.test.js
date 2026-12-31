// ルール・入力特徴量・指し手番号を、cshogi で作った正解データ（tools/make_reference.py）と照合する。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Position, START, encode, moveLabel, N_PLANES } from '../shogi.js';

const REF = JSON.parse(readFileSync(new URL('./reference.json', import.meta.url)));

test('合法手と方策番号が cshogi と同じ', () => {
  for (const r of REF) {
    const pos = new Position(r.sfen);
    const mine = Object.fromEntries(pos.legalMoves(true).map((m) => [pos.usi(m), moveLabel(m, pos.turn)]));
    assert.deepEqual(Object.keys(mine).sort(), Object.keys(r.legal).sort(), r.sfen);
    assert.deepEqual(mine, r.legal, r.sfen);
  }
});

test('王手・入玉宣言・1 手詰め', () => {
  for (const r of REF) {
    const pos = new Position(r.sfen);
    assert.equal(pos.inCheck(), r.check, r.sfen);
    assert.equal(pos.canDeclare(), r.nyugyoku, r.sfen);
    if (r.check) continue;
    const m = pos.mateIn1();
    if (r.mate1) assert.ok(m, `1 手詰めを見落とした: ${r.sfen}`);
    if (m) { // 見つけた手は本当に詰み
      pos.push(m);
      assert.ok(pos.inCheck() && !pos.hasLegalMove(), r.sfen);
    }
  }
});

test('入力特徴量が cshogi と同じ', () => {
  const out = new Float32Array(N_PLANES * 81);
  for (const r of REF) {
    encode(new Position(r.sfen), out);
    const nz = [];
    out.forEach((v, i) => { if (v) nz.push(i); });
    assert.deepEqual(nz, r.features, r.sfen);
  }
});

test('SFEN の読み書きと、指して戻すと元に戻る', () => {
  for (const r of REF) {
    const pos = new Position(r.sfen), key = pos.hash();
    assert.equal(pos.sfen().split(' ').slice(0, 3).join(' '), r.sfen.split(' ').slice(0, 3).join(' '));
    for (const m of pos.legalMoves()) { pos.push(m); pos.pop(); }
    assert.equal(pos.hash(), key);
    assert.equal(pos.sfen().split(' ').slice(0, 3).join(' '), r.sfen.split(' ').slice(0, 3).join(' '));
  }
});

test('perft（初期局面から 3 手）', () => {
  const pos = new Position(START);
  const perft = (d) => { if (!d) return 1; let n = 0; for (const m of pos.legalMoves()) { pos.push(m, true); n += perft(d - 1); pos.pop(); } return n; };
  assert.deepEqual([1, 2, 3].map(perft), [30, 900, 25470]);
});

test('千日手: 同じ局面 4 回で引き分け、探索用は 1 回で判定', () => {
  const pos = new Position(START);
  const loop = ['5i5h', '5a5b', '5h5i', '5b5a'];
  for (const u of loop) pos.push(pos.parseUsi(u));
  assert.equal(pos.repetition(), 0);
  assert.equal(pos.sennichite(), null);
  for (let i = 0; i < 2; i++) for (const u of loop) pos.push(pos.parseUsi(u));
  assert.deepEqual(pos.sennichite(), { draw: true });
});

test('連続王手の千日手は王手をかけた側の負け', () => {
  // 後手玉が 5一と 4一を往復し、先手の飛車が 5筋と 4筋を往復して毎回王手をかける
  const pos = new Position('4k4/9/9/9/9/9/9/9/K3R4 w - 1');
  for (let i = 0; i < 3; i++) for (const u of ['5a4a', '5i4i', '4a5a', '4i5i']) { const m = pos.parseUsi(u); assert.ok(m, u); pos.push(m); }
  assert.equal(pos.repetition(), 1); // 後手番から見て、相手（先手）が王手をかけ続けた
  assert.deepEqual(pos.sennichite(), { loser: 0 });
});
