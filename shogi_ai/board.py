"""盤面まわりの共通処理。盤面そのものは cshogi.Board（C++ 実装）を使う。

- Game  : 1 局の進行と勝敗判定（詰み・千日手・連続王手の千日手・入玉宣言・最大手数）
- perft : 合法手生成の検証用（指定の深さまでの局面数）
- 表記  : 指し手は USI 表記（7g7f, P*5e, 8h2b+）、局面は SFEN

cshogi の Board.is_draw() は「同一局面が 1 回現れたら千日手」とみなす探索向けの簡略判定。
実際の対局では正式ルール（同一局面 4 回）で判定したいので、Game で局面のハッシュを数える。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cshogi
from cshogi import BLACK, WHITE

DEFAULT_MAX_PLIES = 320  # これに達したら引き分け（世界コンピュータ将棋選手権と同じ）


@dataclass(frozen=True)
class Result:
    winner: int | None  # BLACK / WHITE / None（引き分け）
    reason: str  # "mate" 詰み, "nyugyoku" 入玉宣言, "repetition" 千日手,
    #              "perpetual_check" 連続王手の千日手, "max_plies" 最大手数, "resign" 投了

    def value_for(self, color: int) -> float:
        """color 側から見た結果（勝ち +1 / 引き分け 0 / 負け -1）。"""
        if self.winner is None:
            return 0.0
        return 1.0 if self.winner == color else -1.0


class Game:
    """1 局分の進行。board は cshogi.Board（直接 push しないこと。play() を使う）。"""

    def __init__(self, sfen: str | None = None, max_plies: int = DEFAULT_MAX_PLIES):
        self.board = cshogi.Board(sfen) if sfen else cshogi.Board()
        self.start_sfen = self.board.sfen()
        self.max_plies = max_plies
        self.moves: list[int] = []  # 開始局面からの指し手
        self._keys = [self.board.zobrist_hash()]  # 各手数の局面のハッシュ（[0] が開始局面）
        self._checks = [False]  # その手が王手だったか（[i] は i 手目）
        self._count = Counter(self._keys)
        self._result: Result | None = None
        self._resolved = False

    # ---- 進行
    @property
    def ply(self) -> int:
        return len(self.moves)

    @property
    def turn(self) -> int:
        return self.board.turn

    def legal_moves(self) -> list[int]:
        return list(self.board.legal_moves)

    def play(self, move: int) -> None:
        self.board.push(move)
        self.moves.append(move)
        key = self.board.zobrist_hash()
        self._keys.append(key)
        self._checks.append(self.board.is_check())
        self._count[key] += 1
        self._resolved = False

    def play_usi(self, usi: str) -> None:
        move = self.board.move_from_usi(usi)
        if not move or not self.board.is_legal(move):
            raise ValueError(f"非合法手: {usi}")
        self.play(move)

    def resign(self) -> None:
        """手番側の投了。"""
        self._result = Result(cshogi.opponent(self.turn), "resign")
        self._resolved = True

    # ---- 勝敗判定
    def result(self) -> Result | None:
        """終局していれば Result、続行中なら None。"""
        if not self._resolved:
            self._result = self._judge()
            self._resolved = True
        return self._result

    def is_over(self) -> bool:
        return self.result() is not None

    def _judge(self) -> Result | None:
        if self._result is not None and self._result.reason == "resign":
            return self._result
        b = self.board
        n = self.ply
        # 千日手: 同一局面（手番・持ち駒も同じ）が 4 回目
        key = self._keys[-1]
        if self._count[key] >= 4:
            first = self._keys.index(key)
            # first+1 手目から n 手目までで、片方の指し手がすべて王手なら王手をかけた側の負け
            for side in (BLACK, WHITE):
                # i 手目（1 始まり）を指したのは、開始局面の手番から数えて i が奇数なら開始手番側
                plies = [i for i in range(first + 1, n + 1) if self._mover(i) == side]
                if plies and all(self._checks[i] for i in plies):
                    return Result(cshogi.opponent(side), "perpetual_check")
            return Result(None, "repetition")
        # 詰み（合法手なし。打ち歩詰めは cshogi が合法手から除外済み）
        if len(b.legal_moves) == 0:
            return Result(cshogi.opponent(b.turn), "mate")
        # 入玉宣言（27 点法）: 手番側が条件を満たせば宣言して勝ち
        if b.is_nyugyoku():
            return Result(b.turn, "nyugyoku")
        if n >= self.max_plies:
            return Result(None, "max_plies")
        return None

    def _mover(self, i: int) -> int:
        """i 手目（1 始まり）を指した側。"""
        start = WHITE if self.start_sfen.split()[1] == "w" else BLACK
        return start if i % 2 == 1 else cshogi.opponent(start)

    # ---- 表示・入出力
    def usi_moves(self) -> list[str]:
        return [cshogi.move_to_usi(m) for m in self.moves]

    def position_command(self) -> str:
        """USI の position コマンド（エンジンに局面を送るとき用）。"""
        head = "position startpos" if self.start_sfen == cshogi.STARTING_SFEN else f"position sfen {self.start_sfen}"
        return head + (" moves " + " ".join(self.usi_moves()) if self.moves else "")

    def __str__(self) -> str:
        return self.board.to_bod()


def perft(board: cshogi.Board, depth: int) -> int:
    """深さ depth までの末端局面数（合法手生成の正しさの検証用）。"""
    moves = list(board.legal_moves)
    if depth <= 1:
        return len(moves) if depth == 1 else 1
    n = 0
    for m in moves:
        board.push(m)
        n += perft(board, depth - 1)
        board.pop()
    return n
