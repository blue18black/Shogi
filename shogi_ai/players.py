"""AI プレイヤーの共通インターフェースと、文字列指定からの生成。

プレイヤー指定の例（arena.py などで使う）:
  random        ランダム
  ab:3          αβ探索 深さ 3（alphabeta:3 も可）
  az:<モデルのパス>@400   学習済みモデル + MCTS（400 シミュレーション、@0 なら探索なしで方策の最善手）
  usi:<実行ファイル>@nodes=100000,Threads=1   外部の USI エンジン（やねうら王など。usi_player.py）
"""
from __future__ import annotations

import random
from typing import Callable

from .board import Game


class Player:
    """すべての AI の基底クラス。"""

    name = "player"

    def reset(self, seed: int | None = None) -> None:
        """対局開始時に呼ばれる（乱数の種の設定など）。"""

    def select_move(self, game: Game) -> int:
        """合法手（cshogi の指し手）を返す。投了なら 0。終局局面では呼ばれない。

        game は読むだけにすること（局面を進めるのは呼び出し側）。
        千日手の判定や外部エンジンへの送信のため、局面ではなく対局全体を渡す。
        """
        raise NotImplementedError


class RandomPlayer(Player):
    """合法手から一様ランダムに選ぶ。"""

    def __init__(self, seed: int | None = None):
        self.name = "random"
        self.rng = random.Random(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng.seed(seed)

    def select_move(self, game):
        return self.rng.choice(game.legal_moves())


class AlphaBetaPlayer(Player):
    """駒割り評価＋αβ探索。last_score / last_nodes に直前の探索結果を残す。"""

    def __init__(self, depth: int = 3):
        from .search import Searcher

        self.searcher = Searcher()
        self.depth = depth
        self.name = f"ab{depth}"
        self.last_score = 0
        self.last_nodes = 0

    def select_move(self, game):
        board = game.board.copy()  # 履歴ごと複製（探索中の千日手判定に使う）
        move, score = self.searcher.search(board, self.depth)
        self.last_score, self.last_nodes = score, self.searcher.nodes
        return move


# ---------------------------------------------------------------- 文字列指定 → プレイヤー
_FACTORIES: dict[str, Callable[[str], Player]] = {}


def register_player(prefix: str, factory: Callable[[str], Player]) -> None:
    """'prefix:引数' 形式のプレイヤーを登録する（factory は引数文字列を受け取る）。"""
    _FACTORIES[prefix] = factory


register_player("random", lambda arg: RandomPlayer(int(arg) if arg else None))
register_player("ab", lambda arg: AlphaBetaPlayer(int(arg) if arg else 3))
register_player("alphabeta", lambda arg: AlphaBetaPlayer(int(arg) if arg else 3))


def _make_az(arg: str) -> Player:
    from .az.player import from_spec  # PyTorch の読み込みを必要になるまで遅らせる

    return from_spec(arg)


register_player("az", _make_az)


def _make_usi(arg: str) -> Player:
    from .usi_player import from_spec

    return from_spec(arg)


register_player("usi", _make_usi)


def make_player(spec: str) -> Player:
    """'ab:3' のような指定文字列からプレイヤーを生成する。"""
    prefix, _, arg = spec.partition(":")
    if prefix not in _FACTORIES:
        raise ValueError(f"unknown player '{spec}'. 使えるもの: {sorted(_FACTORIES)}")
    return _FACTORIES[prefix](arg)
