"""評価関数・αβ探索・対戦のテスト。"""
import cshogi
import pytest

from shogi_ai import Game
from shogi_ai.evaluate import MATE_THRESHOLD, gain, material
from shogi_ai.match import play_game, random_openings, run_match
from shogi_ai.players import AlphaBetaPlayer, RandomPlayer, make_player
from shogi_ai.search import Searcher


def _move(board, usi):
    m = board.move_from_usi(usi)
    assert board.is_legal(m)
    return m


def test_material_startpos_is_zero():
    assert material(cshogi.Board()) == 0


def test_gain_matches_material_difference():
    # 増分計算と、局面全体を数え直した値が一致する（取る・成る・打つ・成って取る）
    seq = "7g7f 3c3d 8h2b+ 3a2b B*4e 2b3c 4e3d 3c3d".split()
    b = cshogi.Board()
    mat = material(b)
    for u in seq:
        m = _move(b, u)
        mat = -(mat + gain(m))
        b.push(m)
        assert mat == material(b), u


def test_finds_mate_in_one():
    b = cshogi.Board("4k4/9/4P4/9/9/9/9/9/4K4 b G 1")
    m, v = Searcher().search(b, 1)
    assert cshogi.move_to_usi(m) == "G*5b" and v >= MATE_THRESHOLD


def test_finds_mate_in_three():
    # 3 手詰め（例: ▲1二飛打 △2一玉 ▲3二銀打）。1 手詰めは無い（df-pn で確認した局面）
    b = cshogi.Board("8k/9/8P/9/9/9/9/9/4K4 b RS 1")
    assert not b.mate_move_in_1ply()
    m, v = Searcher().search(b.copy(), 3)
    assert v >= MATE_THRESHOLD
    # 実際にその手から 3 手で詰むことを確かめる（相手は全応手を試す）
    b.push(m)
    for reply in list(b.legal_moves):
        b.push(reply)
        assert b.mate_move_in_1ply(), cshogi.move_to_usi(reply)
        b.pop()


def test_takes_free_rook():
    # 角で只の飛車を取る
    b = cshogi.Board("4k4/9/9/9/4r4/9/9/1B7/4K4 b - 1")
    m, _ = Searcher().search(b, 2)
    assert cshogi.move_to_usi(m) == "8h5e"


def test_search_restores_board():
    b = cshogi.Board("ln1g3nl/1r3kg2/p2pppsp1/2ps2p1p/1p7/2P1P1P2/PPSP1P2P/2G1K2R1/LN3G1NL b Bb 1")
    sfen = b.sfen()
    Searcher().search(b, 3)
    assert b.sfen() == sfen


def test_make_player():
    assert isinstance(make_player("random"), RandomPlayer)
    p = make_player("ab:2")
    assert isinstance(p, AlphaBetaPlayer) and p.depth == 2
    with pytest.raises(ValueError):
        make_player("nope")


def test_play_game_and_openings():
    ops = random_openings(5, 4, seed=1)
    assert len(ops) == 5 and len(set(ops)) == 5 and all(len(o) == 4 for o in ops)
    r = play_game(RandomPlayer(0), RandomPlayer(1), ops[0], seed=0)
    assert r.moves[:4] == list(ops[0])
    assert r.reason in ("mate", "max_plies", "repetition", "perpetual_check", "nyugyoku")
    # 最後まで再生でき、同じ結果になる
    g = Game()
    for u in r.moves:
        g.play_usi(u)
    assert g.result().winner == r.winner and g.result().reason == r.reason


def test_alphabeta_beats_random():
    res = run_match("ab:1", "random", n_games=6, workers=1, progress=False)
    assert res.games == 6
    assert res.wins == 6
