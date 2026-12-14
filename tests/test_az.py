"""学習データ・ネットワーク・MCTS・モデルのプレイヤーのテスト。"""
import numpy as np
import pytest
import torch

import cshogi
from cshogi import BLACK, WHITE

from shogi_ai import Game, move_label
from shogi_ai.az.dataset import RandomBatches, fixed_batches, make_batch, open_hcpe
from shogi_ai.az.encode import N_PLANES, encode_board, eval_to_winrate, value_target
from shogi_ai.az.mcts import MCTS, search
from shogi_ai.az.network import Evaluator, ShogiNet, save_model
from shogi_ai.kifu import ConvertStats, KifuFilter, csa_to_hcpe
from shogi_ai.match import play_game
from shogi_ai.players import RandomPlayer, make_player

USI = "7g7f 3c3d 2g2f 4c4d 2f2e 2b3c 3i4h 3a4b 5i6h".split()
SCORES = [40, -35, 60, -50, 70, -80, 55, -60, 90]  # 指した側から見た評価値


def _csa(result="%TORYO", black_rate=4000, white_rate=3900):
    """USI の手順から CSA 形式の棋譜を作る（最後の手を指した側の勝ち）。"""
    b = cshogi.Board()
    lines = ["V2", "N+A", "N-B", f"'black_rate:A:{black_rate}.0", f"'white_rate:B:{white_rate}.0", "PI", "+"]
    for u, s in zip(USI, SCORES):
        m = b.move_from_usi(u)
        lines.append(("+" if b.turn == BLACK else "-") + cshogi.move_to_csa(m))
        lines.append(f"'** {s}")
        b.push(m)
    lines.append(result)
    return "\n".join(lines) + "\n"


def test_csa_to_hcpe_roundtrip():
    st = ConvertStats()
    hcpe = csa_to_hcpe(_csa(), KifuFilter(min_moves=0), st)
    assert len(hcpe) == len(USI) and st.used == 1
    # 9 手目（先手）を指して後手が投了 → 先手勝ち
    assert (hcpe["gameResult"] == 1).all()
    assert hcpe["eval"].tolist() == SCORES
    b = cshogi.Board()
    for rec, u in zip(hcpe, USI):
        bb = cshogi.Board()
        bb.set_hcp(rec["hcp"])
        assert bb.sfen().rsplit(" ", 1)[0] == b.sfen().rsplit(" ", 1)[0]  # 手数以外が一致
        assert cshogi.move_to_usi(bb.move_from_move16(int(rec["bestMove16"]) & 0xFFFF)) == u
        b.push_usi(u)


def test_kifu_filter():
    flt = KifuFilter(min_moves=0, min_rating=3950)
    st = ConvertStats()
    assert csa_to_hcpe(_csa(), flt, st) is None and st.skipped["rating"] == 1  # 後手 3900 < 3950
    assert csa_to_hcpe(_csa("%TIME_UP"), KifuFilter(min_moves=0), st) is None
    assert csa_to_hcpe(_csa(), KifuFilter(min_moves=50), st) is None


def test_make_batch_targets():
    hcpe = csa_to_hcpe(_csa(), KifuFilter(min_moves=0), ConvertStats())
    x, y, v, r = make_batch(hcpe, val_lambda=0.5)
    assert x.dtype == np.uint8 and x.shape == (len(USI), N_PLANES, 9, 9)
    b = cshogi.Board()
    for i, u in enumerate(USI):
        m = b.move_from_usi(u)
        assert y[i] == move_label(m, b.turn)
        # 先手勝ち: 先手番の局面は 1、後手番は 0
        assert r[i] == (1.0 if b.turn == BLACK else 0.0)
        assert v[i] == pytest.approx(0.5 * r[i] + 0.5 * float(eval_to_winrate(SCORES[i])), abs=1e-6)
        b.push(m)


def test_value_target_without_eval():
    t = value_target(np.array([1.0, 0.0, 0.5], np.float32), np.array([0, 0, 300], np.float32), 0.5)
    assert t[0] == 1.0 and t[1] == 0.0 and 0.5 < t[2] < 1.0


def test_random_batches_from_file(tmp_path):
    hcpe = csa_to_hcpe(_csa(), KifuFilter(min_moves=0), ConvertStats())
    path = str(tmp_path / "a.hcpe")
    hcpe.tofile(path)
    assert len(open_hcpe(path)) == len(USI)
    ds = RandomBatches(path, batch_size=4, n_batches=3, val_lambda=0.5, seed=0)
    x, y, v, r = ds[1]
    assert x.shape == (4, N_PLANES, 9, 9) and y.shape == (4,)
    assert torch.equal(ds[1][1], y)  # 同じステップは同じバッチ（再開しても同じ）
    test = fixed_batches(path, 100, 4, 0.5)
    assert sum(len(b[1]) for b in test) == len(USI)


def test_network_shapes():
    net = ShogiNet(blocks=1, channels=16, fc=32)
    p, v = net(torch.zeros(3, N_PLANES, 9, 9))
    assert p.shape == (3, 2187) and v.shape == (3,)


def test_policy_channels_match_labels():
    """方策の出力 [27, 9, 9] を平らにした番号と、指し手の番号（方向×81+マス）が同じ並びであること。

    入力の駒の配置プレーンと同じマスの並びで方策を出せば、移動先のマスの位置が一致する。
    1 手で駒がいる位置 → 移動先の関係を、入力プレーン上のマス番号で確かめる。
    """
    b = cshogi.Board()
    m = b.move_from_usi("7g7f")
    label = move_label(m, BLACK)
    to_sq = label % 81
    x = np.zeros((N_PLANES, 9, 9), np.float32)
    b.push(m)
    b.push_usi("1c1d")  # 先手番に戻す
    encode_board(b, x)
    # 先手の歩のプレーン（0 番）の to_sq の位置に歩がある
    assert x[0].reshape(81)[to_sq] == 1.0


class UniformEvaluator:
    """方策は一様、勝率は 0.5（テスト用）。"""

    def __init__(self):
        self.n_evals = 0

    def evaluate(self, planes):
        self.n_evals += len(planes)
        return np.zeros((len(planes), 2187), np.float32), np.full(len(planes), 0.5, np.float32)


def test_mcts_finds_mate_in_three():
    b = cshogi.Board("8k/9/8P/9/9/9/9/9/4K4 b RS 1")
    tree = search(UniformEvaluator(), b, 3000, batch=8)
    m = tree.choose_move()
    assert tree.root_value() > 0.5
    b.push(m)
    for reply in list(b.legal_moves):
        b.push(reply)
        assert b.mate_move_in_1ply(), cshogi.move_to_usi(m)
        b.pop()


def test_mcts_bookkeeping():
    b = cshogi.Board()
    b.push_usi("7g7f")
    sfen, hist = b.sfen(), len(b.history)
    tree = search(UniformEvaluator(), b, 500, batch=8, ply=1)
    assert b.sfen() == sfen and len(b.history) == hist  # 渡した盤面は変わらない
    assert tree.board.sfen() == sfen  # 木の盤面も根に戻っている
    r = tree.root
    assert r.visits == r.N.sum() and tree.pending == 0
    assert (np.abs(r.W) <= r.N + 1e-4).all()  # 仮想損失は全部取り消されている
    pi = tree.policy()
    assert pi.sum() == pytest.approx(1.0) and (pi[r.labels] > 0).sum() > 1
    m = tree.choose_move()
    tree.advance(m)
    assert tree.board.sfen() != sfen and tree.ply == 2


def test_search_small_budget_expands_children():
    # 少ない探索回数でも、根だけでなく子まで評価される（未展開の根を何度も選んで数を使い切らない）
    tree = search(UniformEvaluator(), cshogi.Board(), 8, batch=8)
    assert tree.root.visits == 8 and (tree.root.N > 0).sum() >= 2


def test_mcts_repetition_is_draw():
    # 千日手になる手を指すと引き分け（0）として扱う。履歴ごと複製しているので判定できる
    g = Game()
    for u in ["5i5h", "5a5b", "5h5i"]:
        g.play_usi(u)
    tree = MCTS(g.board, ply=g.ply)
    planes = np.zeros((N_PLANES, 9, 9), np.float32)
    leaf = tree.select_leaf(planes, encode_board)  # 根を展開
    tree.expand_backup(leaf, tree.take_path(), np.zeros(2187, np.float32), 0.5)
    idx = int(np.flatnonzero(tree.root.moves == g.board.move_from_usi("5b5a"))[0])
    tree.root.prior[:] = 0
    tree.root.prior[idx] = 1.0  # 千日手になる手を必ず選ばせる
    assert tree.select_leaf(planes, encode_board) is None  # 終端として即バックアップ
    assert tree.root.W[idx] == 0.0 and tree.root.N[idx] == 1


def test_az_player_plays(tmp_path):
    path = str(tmp_path / "m.pt")
    save_model(ShogiNet(blocks=1, channels=16, fc=32), path)
    for spec in (f"az:{path}@0", f"az:{path}@16"):
        p = make_player(spec)
        p.evaluator = Evaluator(p.evaluator.model, device="cpu")
        r = play_game(p, RandomPlayer(0), max_plies=30)
        assert r.reason in ("max_plies", "mate", "repetition", "perpetual_check", "nyugyoku")
        assert len(r.moves) <= 30
