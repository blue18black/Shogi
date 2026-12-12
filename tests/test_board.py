"""盤面・勝敗判定・指し手番号のテスト。"""
import numpy as np
import pytest

import cshogi
from cshogi import BLACK, WHITE

from shogi_ai import N_ACTIONS, Game, legal_moves_and_labels, move_label, perft


# ---- 合法手生成
@pytest.mark.parametrize("depth, expected", [(1, 30), (2, 900), (3, 25470)])
def test_perft_startpos(depth, expected):
    assert perft(cshogi.Board(), depth) == expected


def test_max_legal_moves_position():
    # 合法手が最多（593 手）として知られる局面
    b = cshogi.Board("R8/2K1S1SSk/4B4/9/9/9/9/9/1L1L1L3 b RBGSNLP3g3n17p 1")
    assert len(b.legal_moves) == 593


def test_uchifuzume_is_illegal():
    # 1一玉。1三金に支えられた▲1二歩打は 2一・2二 も 3二金が利いていて詰み → 打ち歩詰めで反則
    b = cshogi.Board("8k/6G2/8G/9/9/9/9/9/4K4 b P 1")
    usi = {cshogi.move_to_usi(m) for m in b.legal_moves}
    assert "P*1b" not in usi
    assert "P*2b" in usi  # 他の歩打ちは指せる
    # 1三金が無ければ玉で取れるので詰みではなく、打てる
    b = cshogi.Board("8k/6G2/9/9/9/9/9/9/4K4 b P 1")
    assert "P*1b" in {cshogi.move_to_usi(m) for m in b.legal_moves}


def test_nifu_is_illegal():
    b = cshogi.Board()
    assert "P*5e" not in {cshogi.move_to_usi(m) for m in b.legal_moves}


# ---- 勝敗判定
def test_mate():
    # 頭金: ▲5二金打で詰み
    g = Game("4k4/9/4P4/9/9/9/9/9/4K4 b G 1")
    assert g.result() is None
    g.play_usi("G*5b")
    r = g.result()
    assert r.winner == BLACK and r.reason == "mate"
    assert r.value_for(BLACK) == 1 and r.value_for(WHITE) == -1


def test_repetition_draw():
    g = Game()
    for _ in range(3):
        for u in ["5i5h", "5a5b", "5h5i", "5b5a"]:
            assert g.result() is None
            g.play_usi(u)
    # 開始局面が 4 回目
    r = g.result()
    assert r.winner is None and r.reason == "repetition" and g.ply == 12


def test_perpetual_check_loses():
    # ▲4五飛 → 5五飛（王手）△4一玉 ▲4五飛（王手）△5一玉 … を繰り返す。王手をかけ続けた先手の負け
    g = Game("4k4/9/9/9/5R3/9/9/9/K8 b - 1")
    for _ in range(3):
        for u in ["4e5e", "5a4a", "5e4e", "4a5a"]:
            assert g.result() is None
            g.play_usi(u)
    r = g.result()
    assert r.winner == WHITE and r.reason == "perpetual_check"


def test_perpetual_check_from_white_start():
    # 後手番から始まる局面でも、王手をかけ続けた側を正しく判定する
    g = Game("k8/9/9/9/3r5/9/9/9/4K4 w - 1")
    for _ in range(3):
        for u in ["6e5e", "5i6i", "5e6e", "6i5i"]:
            g.play_usi(u)
    r = g.result()
    assert r.winner == BLACK and r.reason == "perpetual_check"


def test_nyugyoku_declaration():
    # 先手玉が敵陣に入り、敵陣に 10 枚（歩 9 + 金）、持ち駒の飛角 2 枚ずつで 30 点 ≥ 28 点
    g = Game("9/4K3G/PPPPPPPPP/9/9/9/9/9/k8 b 2R2B 1")
    r = g.result()
    assert r.winner == BLACK and r.reason == "nyugyoku"
    # 点数が足りなければ宣言できない
    g = Game("9/4K3G/PPPPPPPPP/9/9/9/9/9/k8 b 2R 1")
    assert g.result() is None


def test_max_plies_draw():
    g = Game(max_plies=4)
    for u in ["7g7f", "3c3d", "2g2f", "8c8d"]:
        assert g.result() is None
        g.play_usi(u)
    r = g.result()
    assert r.winner is None and r.reason == "max_plies"


def test_resign():
    g = Game()
    g.play_usi("7g7f")
    g.resign()  # 後手が投了
    assert g.result().winner == BLACK and g.result().reason == "resign"


def test_illegal_usi_raises():
    g = Game()
    with pytest.raises(ValueError):
        g.play_usi("5i5g")


def test_position_command():
    g = Game()
    assert g.position_command() == "position startpos"
    g.play_usi("7g7f")
    g.play_usi("3c3d")
    assert g.position_command() == "position startpos moves 7g7f 3c3d"
    g = Game("4k4/9/4P4/9/9/9/9/9/4K4 b G 1")
    assert g.position_command().startswith("position sfen 4k4/9/4P4/9/9/9/9/9/4K4 b G 1")


# ---- 指し手の番号
def _random_positions(n=200, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b = cshogi.Board()
        for _ in range(rng.integers(0, 120)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[rng.integers(len(ms))])
        if len(b.legal_moves):
            out.append(b)
    return out


def test_labels_unique_and_in_range():
    for b in _random_positions():
        moves, labels = legal_moves_and_labels(b)
        assert len(moves) == len(labels) == len(b.legal_moves)
        assert labels.min() >= 0 and labels.max() < N_ACTIONS
        assert len(set(labels.tolist())) == len(labels)


def test_labels_symmetric_between_colors():
    # 後手番の局面と、それを 180 度回した先手番の局面で、合法手の番号の集合が一致する
    n = 0
    for b in _random_positions():
        if b.turn != WHITE:
            continue
        rb = cshogi.Board(cshogi.rotate_sfen(b.sfen()))
        assert rb.turn == BLACK
        assert {move_label(m, WHITE) for m in b.legal_moves} == {move_label(m, BLACK) for m in rb.legal_moves}
        n += 1
    assert n > 20
