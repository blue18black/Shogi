"""指し手 ⇔ 方策（NN 出力）の番号の対応。dlshogi と同じ方式（cshogi の C++ 実装を使う）。

番号 = 移動方向 × 81 + 移動先のマス（どちらも手番側から見た向き。後手番は盤を 180 度回して数える）
  移動方向 27 種 = 盤上の移動 10 方向（上・左上・右上・左・右・下・左下・右下・桂馬 2 方向）
                   × 成る/成らない の 20 種 + 駒打ち 7 種（歩香桂銀金角飛）
よって方策の次元は 27 × 81 = 2187。同じ局面の合法手どうしで番号が重なることはない。
"""
from __future__ import annotations

import numpy as np
import cshogi
from cshogi.dlshogi import make_move_label

N_DIRECTIONS = 27
N_ACTIONS = N_DIRECTIONS * 81  # 2187


def move_label(move: int, color: int) -> int:
    """指し手 move（cshogi の 32bit 表現）を、手番 color から見た方策番号にする。"""
    return make_move_label(move, color)


def legal_moves_and_labels(board: cshogi.Board) -> tuple[np.ndarray, np.ndarray]:
    """合法手の配列と、それぞれの方策番号の配列。"""
    moves = np.fromiter(board.legal_moves, dtype=np.int64)
    color = board.turn
    labels = np.fromiter((make_move_label(int(m), color) for m in moves), dtype=np.int64, count=len(moves))
    return moves, labels
