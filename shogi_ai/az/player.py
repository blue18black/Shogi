"""学習済みモデル + MCTS の Player（arena.py などから 'az:<モデルのパス>@<シミュレーション数>' で使う）。

'@0' なら探索せず、方策の最も高い手を指す（モデルそのものの「直感」の強さを測る用）。
どちらの場合も 1 手詰めがあれば必ず指す。
"""
from __future__ import annotations

import os

import numpy as np

from ..players import Player
from .encode import N_PLANES, encode_board
from .mcts import search
from .network import Evaluator, load_model, resolve_device


class AZPlayer(Player):
    def __init__(self, path: str, simulations: int = 400, batch: int = 8, device: str = "auto", **mcts_kw):
        self.evaluator = Evaluator(load_model(path, resolve_device(device)))
        self.simulations = simulations
        self.batch = batch
        self.mcts_kw = mcts_kw
        self.name = f"az({os.path.basename(path)}@{simulations})"
        self.last_value = 0.0  # 直前の探索での評価（手番視点 -1..1）
        self.last_pv: list[int] = []
        self._planes = np.zeros((1, N_PLANES, 9, 9), dtype=np.float32)

    def select_move(self, game):
        board = game.board
        m1 = 0 if board.is_check() else board.mate_move_in_1ply()
        if m1:
            self.last_value, self.last_pv = 1.0, [m1]
            return m1
        legal = game.legal_moves()
        if len(legal) == 1:
            return legal[0]
        if self.simulations <= 0:
            return self._policy_move(game)
        tree = search(self.evaluator, board, self.simulations, self.batch, ply=game.ply,
                      max_plies=game.max_plies, **self.mcts_kw)
        self.last_value = tree.root_value()
        self.last_pv = tree.pv()
        return tree.choose_move()

    def _policy_move(self, game) -> int:
        from ..moves import legal_moves_and_labels

        encode_board(game.board, self._planes[0])
        logits, v = self.evaluator.evaluate(self._planes)
        moves, labels = legal_moves_and_labels(game.board)
        self.last_value = 2.0 * float(v[0]) - 1.0
        return int(moves[np.argmax(logits[0][labels])])


def from_spec(arg: str) -> AZPlayer:
    """'path' / 'path@400' から作る。"""
    path, sep, sims = arg.rpartition("@")
    return AZPlayer(path, int(sims)) if sep else AZPlayer(arg)
