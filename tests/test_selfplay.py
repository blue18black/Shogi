"""自己対局ランナー・リプレイバッファ・ワーカー（フェーズ4）のテスト。"""
import numpy as np
import pytest

import cshogi
from cshogi import BLACK

from shogi_ai.az import worker
from shogi_ai.az.games import MCTSAgent, outcome_targets, run_games
from shogi_ai.az.network import ShogiNet, save_model
from shogi_ai.az.replay_buffer import K, ReplayBuffer
from shogi_ai.match import book_openings, make_openings
from shogi_ai.players import RandomPlayer


class ConstEvaluator:
    """方策は一様、勝率は一定（テスト用）。"""

    def __init__(self, winrate=0.5):
        self.winrate = winrate
        self.n_evals = 0

    def evaluate(self, planes):
        self.n_evals += len(planes)
        return np.zeros((len(planes), 2187), np.float32), np.full(len(planes), self.winrate, np.float32)


def test_selfplay_records_samples():
    agent = MCTSAgent("m", simulations=16, add_noise=True, temperature_moves=10, record=True)
    res = run_games(lambda i: (agent, agent, ("7g7f", "3c3d"), i), 4, {"m": ConstEvaluator()}, concurrent=4,
                    seed=0, max_plies=40)
    assert len(res) == 4 and sorted(r.tag for r in res) == [0, 1, 2, 3]
    for r in res:
        assert r.plies <= 40 and r.reason in ("max_plies", "mate", "repetition", "perpetual_check", "nyugyoku")
        # 1 手詰め・合法手 1 つの局面は記録しないので、記録数は手数以下
        assert 0 < len(r.samples) <= r.plies - 2
        hcp, labels, probs, z, q = outcome_targets(r)
        assert hcp.shape == (len(r.samples), 32) and labels.shape == (len(r.samples), K)
        assert np.allclose(probs.astype(np.float32).sum(1), 1.0, atol=1e-2)
        assert ((z == 0) | (z == 0.5) | (z == 1)).all() and ((q >= 0) & (q <= 1)).all()
        # 最初の記録は序盤 2 手の後の局面（先手番）
        b = cshogi.Board()
        b.set_hcp(hcp[0])
        assert b.turn == BLACK and b.sfen().startswith("lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP")


class CountingEvaluator(ConstEvaluator):
    """推論した局面数を数える。"""

    def __init__(self):
        super().__init__()
        self.n = 0

    def evaluate(self, planes):
        self.n += len(planes)
        return super().evaluate(planes)


def _selfplay(full_prob, fast=4, games=6, seed=1):
    ev = CountingEvaluator()
    agent = MCTSAgent("m", simulations=32, add_noise=True, temperature_moves=10, record=True,
                      full_prob=full_prob, fast_simulations=fast)
    res = run_games(lambda i: (agent, agent, (), i), games, {"m": ev}, concurrent=games, seed=seed, max_plies=30)
    return res, ev.n


def test_playout_cap_randomization():
    # 全部深い探索（既定）と比べ、浅い探索を混ぜると推論が減り、記録する局面も深い探索の手だけになる
    full, n_full = _selfplay(1.0)
    mixed, n_mixed = _selfplay(0.25)
    plies_full = sum(r.plies for r in full)
    plies_mixed = sum(r.plies for r in mixed)
    rec_full = sum(len(r.samples) for r in full)
    rec_mixed = sum(len(r.samples) for r in mixed)
    assert n_mixed / plies_mixed < 0.6 * n_full / plies_full  # 1 手あたりの推論が減る
    assert rec_mixed < 0.5 * plies_mixed and rec_full > 0.7 * plies_full
    assert 0 < rec_mixed
    # 深い探索を一度もしなければ、何も記録しない（浅い探索 1 回でも手は指せる）
    none, _ = _selfplay(0.0, fast=1, games=2)
    assert all(len(r.samples) == 0 and r.plies > 0 for r in none)


def test_outcome_targets_values():
    agent = MCTSAgent("m", simulations=8, record=True)
    r = run_games(lambda i: (agent, RandomPlayer(i), (), i), 1, {"m": ConstEvaluator()}, seed=1, max_plies=60)[0]
    hcp, labels, probs, z, q = outcome_targets(r)
    expected = 0.5 if r.winner is None else float(r.winner == BLACK)  # 記録は先手（MCTS 側）の手番だけ
    assert (z == expected).all()


def test_resign_and_false_rate():
    # 投了の閾値を 1 より大きくすると、どちらの側も必ず「投了したい」状態になる。
    # 投了ありの局は最初に探索した側が投了し、投了なしの局は最後まで指して「誤投了」に数えられる
    agent = MCTSAgent("m", simulations=8, resign_winrate=1.01)
    res = run_games(lambda i: (agent, agent, (), i), 20, {"m": ConstEvaluator()}, concurrent=20, seed=0,
                    max_plies=30, resign_disable_frac=0.5)
    resigned = [r for r in res if not r.resign_disabled]
    assert resigned and all(r.reason == "resign" and r.plies == 0 for r in resigned)
    assert all(r.winner == cshogi.WHITE for r in resigned)  # 先手が初手で投了
    full = [r for r in res if r.resign_disabled]
    assert full and all(r.reason != "resign" for r in full)
    assert all(r.resign_wrong for r in full)  # 両者とも投了したかったので、どちらかは負けていない
    assert all(max(r.min_winrate) < 1.0 for r in full)  # 両者の最小勝率が記録されている


def test_adjust_resign():
    # 誤投了率が 5% 以下で、設定の上限（2%）以下の最大の閾値を選ぶ
    from types import SimpleNamespace
    from shogi_ai.az.trainer import Trainer
    from shogi_ai.az.worker import RESIGN_THRESHOLDS

    t = Trainer.__new__(Trainer)
    t.cfg = SimpleNamespace(selfplay=SimpleNamespace(resign_winrate=0.02, resign_auto=True))
    t.sp_cfg = {"resign_winrate": 0.02}
    assert RESIGN_THRESHOLDS == (0.002, 0.005, 0.01, 0.02, 0.03, 0.05)
    msg = t._adjust_resign([40, 50, 60, 70, 80, 90], [1, 2, 3, 20, 30, 40])
    assert t.sp_cfg["resign_winrate"] == 0.01 and "1%" in msg
    t._adjust_resign([40, 50, 60, 70, 80, 90], [10, 20, 30, 40, 50, 60])
    assert t.sp_cfg["resign_winrate"] == 0.0  # どの閾値でも誤投了が多いので投了しない
    t._adjust_resign([5, 5, 5, 5, 5, 5], [0, 0, 0, 0, 0, 0])
    assert t.sp_cfg["resign_winrate"] == 0.0  # 局数が足りないので据え置き


def test_replay_buffer_ring_and_save(tmp_path):
    agent = MCTSAgent("m", simulations=8, record=True)
    res = run_games(lambda i: (agent, agent, (), i), 2, {"m": ConstEvaluator()}, seed=0, max_plies=20)
    parts = [outcome_targets(r) for r in res]
    data = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    n = len(data[0])
    buf = ReplayBuffer(capacity=n - 3)
    buf.add(*data)
    assert len(buf) == n - 3 and buf.total_added == n
    x, pi, v = buf.sample(16, np.random.default_rng(0), val_lambda=0.5)
    assert x.shape == (16, 119, 9, 9) and pi.shape == (16, 2187)
    assert np.allclose(pi.sum(1), 1.0, atol=1e-2) and ((v >= 0) & (v <= 1)).all()
    path = str(tmp_path / "b.npz")
    buf.save(path)
    b2 = ReplayBuffer(capacity=n)
    b2.load(path)
    assert len(b2) == n - 3 and b2.total_added == n
    assert (b2.hcp[:len(b2)] == data[0][3:]).all()  # 新しい方 n-3 個が順に残る


def test_book_openings(tmp_path):
    path = tmp_path / "book.txt"
    path.write_text("7g7f 3c3d 2g2f\n7g7f 3c3d 6g6f\n2g2f 8c8d 2f2e\n", encoding="utf-8")
    ops = book_openings(str(path), 3, seed=0)
    assert sorted(ops) == sorted([("7g7f", "3c3d", "2g2f"), ("7g7f", "3c3d", "6g6f"), ("2g2f", "8c8d", "2f2e")])
    ops = book_openings(str(path), 2, seed=0, plies=2)  # 2 手で切ると重複が消える
    assert sorted(ops) == [("2g2f", "8c8d"), ("7g7f", "3c3d")]
    assert len(make_openings(5, 4, 0)) == 5  # 定跡なしならランダム


def test_selfplay_task(tmp_path, monkeypatch):
    path = str(tmp_path / "m.pt")
    save_model(ShogiNet(blocks=1, channels=16, fc=32), path)
    book = tmp_path / "book.txt"
    book.write_text("7g7f 3c3d 2g2f 8c8d\n", encoding="utf-8")
    import torch

    monkeypatch.setattr(worker, "_device", torch.device("cpu"))
    mcts = {"simulations": 8, "c_puct": 1.5, "fpu_reduction": 0.2, "dirichlet_alpha": 0.15, "dirichlet_eps": 0.25}
    sp = {"concurrent_games": 3, "temperature_moves": 10, "book": str(book), "book_plies": 4, "max_plies": 24,
          "resign_winrate": 0.0}
    hcp, labels, probs, z, q, st = worker.selfplay_task((path, mcts, sp, 3, 0))
    assert st["games"] == 3 and len(hcp) == len(z) > 0 and st["evals"] > 0
    assert st["black_wins"] + st["white_wins"] + st["draws"] == 3
    assert len(st["resign_hits"]) == len(st["resign_misses"]) == len(worker.RESIGN_THRESHOLDS)


def test_throttle_sleeps_in_proportion():
    # duty=0.5 なら推論と同じだけ休む。duty=1 なら何もしない
    import time

    class Slow:
        def evaluate(self, planes):
            time.sleep(0.05)
            return planes

    assert worker.throttle(Slow(), 1.0).evaluate(1) == 1
    ev = worker.throttle(Slow(), 0.5)
    t = time.perf_counter()
    assert ev.evaluate(2) == 2
    assert time.perf_counter() - t >= 0.095
