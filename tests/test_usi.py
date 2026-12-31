"""フェーズ5: 詰み探索・USI エンジン・外部 USI エンジンの Player のテスト。"""
import io
import os
import sys
import time

import cshogi
import pytest

from shogi_ai.az.mcts import MCTS, search
from shogi_ai.az.network import ShogiNet, save_model
from shogi_ai.board import Game
from shogi_ai.mate import MateSearcher
from shogi_ai.usi_engine import UsiEngine, think_time_ms, winrate_to_cp

from test_az import UniformEvaluator

MATE3 = "6k2/9/9/5+B3/9/9/9/9/4K4 b RG 1"  # 1 手詰めは無く、3 手で詰む
MATE13 = "6g2/6k2/9/7+R1/9/9/9/9/4K4 b R 1"  # 13 手詰め（3 手・5 手の詰み判定では見つからない）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _is_mate_sequence(sfen: str, pv: list[int]) -> bool:
    """攻め方の手順 pv を指し終えた局面が詰みになっているか（受け方の応手も pv の通り）。"""
    b = cshogi.Board(sfen)
    for m in pv:
        if not b.is_legal(m):
            return False
        b.push(m)
    return len(pv) % 2 == 1 and b.is_check() and len(b.legal_moves) == 0


# ---------------------------------------------------------------- 詰み探索
def test_mate_searcher_finds_mates():
    s = MateSearcher(max_nodes=200_000)
    for sfen, n in ((MATE3, 3), (MATE13, 13)):
        pv = s.find(cshogi.Board(sfen))
        assert pv is not None and len(pv) == n and _is_mate_sequence(sfen, pv)
    assert s.find(cshogi.Board()) is None  # 初期局面は詰まない


def test_mate_searcher_after_stop():
    # stop() した後でも、次の探索はちゃんと詰みを見つける
    s = MateSearcher()
    s.stop()
    assert s.find(cshogi.Board(MATE3)) is not None


def test_mate_searcher_disabled_and_in_check():
    assert MateSearcher(max_nodes=0).find(cshogi.Board(MATE3)) is None
    # 王手をかけられている側は攻めの詰み探索をしない
    b = cshogi.Board("4k4/9/9/9/9/9/9/4r4/4K4 b - 1")
    assert b.is_check() and MateSearcher().find(b) is None


def test_leaf_mate_ply_marks_terminal():
    b = cshogi.Board(MATE3)
    assert MCTS(b, leaf_mate_ply=1).root.terminal is None  # 1 手詰めは無い
    assert MCTS(b, leaf_mate_ply=3).root.terminal == 1.0
    # 13 手詰めの局面では、葉で 5 手詰めまで調べる探索は、詰めろの手順を一様な方策より早く見つけて高く評価する
    b = cshogi.Board(MATE13)
    v1 = search(UniformEvaluator(), b, 400, batch=8, leaf_mate_ply=1).root_value()
    v5 = search(UniformEvaluator(), b, 400, batch=8, leaf_mate_ply=5).root_value()
    assert v5 > v1


# ---------------------------------------------------------------- 時間の使い方・評価値
def test_think_time():
    # 秒読みだけ: 秒読みから遅れの分を引いた時間
    assert think_time_ms({"btime": 0, "wtime": 0, "byoyomi": 1000}, cshogi.BLACK, 0, 300, 100) == 700
    # 持ち時間 + 加算: 持ち時間の一部 + 加算。上限（持ち時間 - 遅れ）を超えない
    t = think_time_ms({"btime": 60000, "wtime": 1000, "binc": 1000, "winc": 1000}, cshogi.BLACK, 0, 300, 100)
    assert 1000 < t < 60000 - 300
    t = think_time_ms({"btime": 60000, "wtime": 1000, "binc": 0, "winc": 0}, cshogi.WHITE, 0, 300, 100)
    assert t <= 1000 - 300
    assert think_time_ms({"movetime": 500}, cshogi.BLACK, 0, 100, 100) == 400
    assert think_time_ms({"nodes": 100}, cshogi.BLACK, 0, 300, 100) is None
    assert think_time_ms({}, cshogi.BLACK, 0, 300, 100) is None


def test_winrate_to_cp():
    assert winrate_to_cp(0.0) == 0
    assert winrate_to_cp(0.5) > 500 and winrate_to_cp(-0.5) == -winrate_to_cp(0.5)
    assert winrate_to_cp(1.0) > 5000  # 勝ち確定でも無限大にならない


# ---------------------------------------------------------------- USI エンジン
@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("usi") / "tiny.pt")
    save_model(ShogiNet(blocks=1, channels=16, fc=32), path)
    return path


class _Session:
    """UsiEngine に 1 行ずつ命令を送り、出力を読む。"""

    def __init__(self, model):
        self.out = io.StringIO()
        self.engine = UsiEngine(out=self.out)
        self.pos = 0
        for line in ("usi", f"setoption name ModelPath value {model}", "setoption name Device value cpu",
                     "setoption name BatchSize value 4", "setoption name NetworkDelay value 0", "isready"):
            self.engine.handle(line)

    def lines(self) -> list[str]:
        return self.out.getvalue().splitlines()

    def wait(self, word: str, timeout: float = 60.0) -> str:
        """word で始まる新しい行が出るまで待つ。"""
        t = time.time()
        while time.time() - t < timeout:
            new = self.lines()[self.pos:]
            for i, line in enumerate(new):
                if line.startswith(word):
                    self.pos += i + 1
                    return line
            time.sleep(0.01)
        raise TimeoutError(word)


def test_usi_handshake(tiny_model):
    s = _Session(tiny_model)
    out = s.lines()
    assert out[0].startswith("id name ") and "usiok" in out and out[-1] == "readyok"
    assert any(line.startswith("option name MateNodes type spin") for line in out)


def test_usi_go_returns_legal_move(tiny_model):
    s = _Session(tiny_model)
    s.engine.handle("usinewgame")
    s.engine.handle("position startpos moves 7g7f 3c3d")
    s.engine.handle("go nodes 64")
    best = s.wait("bestmove").split()[1]
    b = cshogi.Board()
    b.push_usi("7g7f")
    b.push_usi("3c3d")
    assert b.is_legal(b.move_from_usi(best))
    assert any(line.startswith("info ") and " pv " in line for line in s.lines())


def test_usi_plays_mate_and_declares(tiny_model):
    s = _Session(tiny_model)
    s.engine.handle(f"position sfen {MATE13}")
    s.engine.handle("go infinite")
    time.sleep(0.2)
    s.engine.handle("stop")
    assert s.wait("bestmove") == "bestmove R*6b"  # 13 手詰めの初手
    assert any("score mate 13" in line for line in s.lines())
    s.engine.handle(f"position sfen {MATE13}")
    s.engine.handle("go mate 5000")
    pv = s.wait("checkmate").split()[1:]
    assert len(pv) == 13
    s.engine.handle("position startpos")
    s.engine.handle("go mate 100")
    assert s.wait("checkmate") == "checkmate nomate"


def test_usi_stop_infinite(tiny_model):
    s = _Session(tiny_model)
    s.engine.handle("position startpos")
    s.engine.handle("go infinite")
    time.sleep(0.3)
    assert not any(line.startswith("bestmove") for line in s.lines())  # stop までは答えない
    s.engine.handle("stop")
    assert s.wait("bestmove", timeout=5).startswith("bestmove ")


def test_usi_reuses_tree(tiny_model):
    s = _Session(tiny_model)
    s.engine.handle("position startpos")
    s.engine.handle("go nodes 200")
    best = s.wait("bestmove").split()[1]
    tree = s.engine.tree
    s.engine.handle(f"position startpos moves {best}")
    s.engine.handle("go nodes 10")
    s.wait("bestmove")
    assert s.engine.tree is tree and tree.ply == 1  # 同じ木の根を 1 手進めて使い回している


def test_usi_byoyomi_time(tiny_model):
    s = _Session(tiny_model)
    s.engine.handle("position startpos")
    t = time.time()
    s.engine.handle("go btime 0 wtime 0 byoyomi 500")
    s.wait("bestmove")
    assert 0.3 < time.time() - t < 2.0


# ---------------------------------------------------------------- 外部 USI エンジンの Player
@pytest.mark.skipif(sys.platform != "win32", reason="usi_engine.bat は Windows 用")
def test_usi_player_with_own_engine(tiny_model):
    from shogi_ai.usi_player import UsiPlayer

    p = UsiPlayer(os.path.join(ROOT, "usi_engine.bat"),
                  {"nodes": "32", "ModelPath": tiny_model, "Device": "cpu", "BatchSize": "4"})
    try:
        p.reset()
        assert p.engine_name.startswith("ShogiAZ")
        g = Game(max_plies=6)
        while not g.is_over():
            m = p.select_move(g)
            assert m and g.board.is_legal(m)
            g.play(m)
        assert g.result().reason == "max_plies"
    finally:
        p.close()
