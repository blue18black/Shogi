// AI の検査: ブラウザと同じ経路（入力特徴量 → onnxruntime-web）で PyTorch と同じ答えになるか、探索が詰みを見つけるか。
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import * as ort from 'onnxruntime-web';
import { Position, encode, moveLabel, N_PLANES, N_ACTIONS } from '../shogi.js';
import { Search, alphabeta, think, analyze } from '../ai.js';
import { createNet } from '../net.js';

const REF = JSON.parse(readFileSync(new URL('./model_reference.json', import.meta.url)));
const net = await createNet(ort, readFileSync(new URL('../model.onnx', import.meta.url)));

// どの手も同じ確率・勝率 5 割と答える偽物（探索の仕組みだけを調べる）
const flat = { batch: 8, async evaluate(planes, n) { return { policy: new Float32Array(n * N_ACTIONS), winrate: new Float32Array(n).fill(0.5) }; } };

test('ブラウザ版のネットワークが PyTorch と同じ答えを出す', async () => {
  const planes = new Float32Array(N_PLANES * 81);
  for (const r of REF.positions) {
    const pos = new Position(r.sfen);
    encode(pos, planes);
    const { policy, winrate } = await net.evaluate(planes, 1);
    assert.ok(Math.abs(winrate[0] - r.winrate) < 2e-3, `${r.sfen}: ${winrate[0]} vs ${r.winrate}`);
    const moves = pos.legalMoves(true);
    const best = moves.reduce((a, b) => (policy[moveLabel(b, pos.turn)] > policy[moveLabel(a, pos.turn)] ? b : a));
    assert.equal(pos.usi(best), r.best, r.sfen);
  }
});

test('MCTS が 3 手で勝ちになる手を見つける', async () => {
  const pos = new Position('8k/9/8P/9/9/9/9/9/4K4 b RS 1');
  const s = await new Search(pos, flat).run({ simulations: 3000 });
  const best = pos.usi(s.best());
  pos.push(pos.parseUsi(best));
  // 選んだ手のあと、相手のどの応手にも 1 手詰めが残る（王手でなくても、受けのない手なら勝ち）
  for (const m of pos.legalMoves()) { pos.push(m); assert.ok(pos.mateIn1(), `${best} ${pos.usi(m)}`); pos.pop(); }
  assert.ok(s.winrate() > 0.9);
});

test('MCTS は探索後に局面を元に戻す', async () => {
  const pos = new Position();
  const before = pos.sfen();
  await new Search(pos, flat).run({ simulations: 300 });
  assert.equal(pos.sfen(), before);
});

test('αβ はただで取れる駒を取る', () => {
  const pos = new Position('4k4/9/9/9/4r4/9/9/4R4/4K4 b - 1'); // 5五の飛車をただで取れる（取り返しなし）
  assert.equal(pos.usi(alphabeta(pos, 2)), '5h5e');
});

test('段階 1〜5 がどれも合法手を返す', async () => {
  const pos = new Position();
  for (const u of ['7g7f', '3c3d', '2g2f']) pos.push(pos.parseUsi(u));
  for (let level = 1; level <= 5; level++) {
    const { move } = await think(pos, level, net, { timeMs: 300 });
    assert.ok(pos.parseUsi(move), `段階 ${level}: ${move}`);
  }
  const a = await analyze(pos, net, { timeMs: 200 });
  assert.ok(a.winrate > 0 && a.winrate < 1 && a.pv.length > 0);
});

test('入玉宣言できる局面では宣言する', async () => {
  const pos = new Position('+R+B2K2+R+B/GGGSSSSNN/9/9/9/9/9/9/4k4 b GLPPPPPPPP 1');
  assert.equal((await think(pos, 5, net)).move, 'declare');
});
