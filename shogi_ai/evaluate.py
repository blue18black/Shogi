"""αβ 用の評価関数: 駒割り（盤上の駒と持ち駒の価値の合計の差）。

駒の価値はやねうら王の駒割りと同じ値。持ち駒は成っていない駒と同じ価値で数える。
探索中は指し手ごとの増分（gain）だけを足していくので、局面全体を数え直すのは根の 1 回だけ。
評価値は常に「手番側から見た値」（negamax 用）。

駒種の番号は cshogi に合わせる:
  1 歩 2 香 3 桂 4 銀 5 角 6 飛 7 金 8 玉 9 と 10 成香 11 成桂 12 成銀 13 馬 14 竜
  盤上の駒コードは 先手 = 駒種、後手 = 駒種 + 16
"""
from __future__ import annotations

import cshogi
from cshogi import BLACK, move_cap, move_from_piece_type, move_is_promotion

# 駒種ごとの価値（玉は取られないので 0 扱い）
PIECE_VALUE = [0, 90, 315, 405, 495, 855, 990, 540, 0, 540, 540, 540, 540, 945, 1395]
# 成り駒 → 元の駒（取ったら持ち駒は元の駒になる）
UNPROMOTED = [0, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6]
# 持ち駒の並び（cshogi の HAND_PIECES: 歩香桂銀金角飛）の価値
HAND_VALUE = [90, 315, 405, 495, 540, 855, 990]

MATE = 32000  # 詰みの評価値（MATE - 手数 で、早い詰みほど大きい）
MATE_THRESHOLD = MATE - 1000  # これ以上なら詰みの評価値


def material(board: cshogi.Board) -> int:
    """手番側から見た駒割り（局面全体を数える。根で 1 回だけ使う）。"""
    s = 0
    for p in board.pieces:
        if p:
            v = PIECE_VALUE[p & 15]
            s += v if p < 16 else -v
    hb, hw = board.pieces_in_hand
    for v, nb, nw in zip(HAND_VALUE, hb, hw):
        s += v * (nb - nw)
    return s if board.turn == BLACK else -s


def gain(move: int) -> int:
    """指し手で指した側の駒割りが増える量（取った駒・成り）。駒打ちは 0。"""
    g = 0
    cap = move_cap(move)
    if cap:
        g += PIECE_VALUE[cap] + PIECE_VALUE[UNPROMOTED[cap]]  # 相手の盤上から消え、自分の持ち駒に入る
    if move_is_promotion(move):
        pt = move_from_piece_type(move)
        g += PIECE_VALUE[pt + 8] - PIECE_VALUE[pt]
    return g


def order_key(move: int) -> int:
    """手順並べ替えのキー（大きいほど先に読む）: 取る手は価値の高い駒を安い駒で取る順（MVV-LVA）、次に成り。"""
    cap = move_cap(move)
    k = 0
    if cap:
        k += 10 * PIECE_VALUE[cap] - PIECE_VALUE[move_from_piece_type(move)] + 100000
    if move_is_promotion(move):
        pt = move_from_piece_type(move)
        k += PIECE_VALUE[pt + 8] - PIECE_VALUE[pt] + 1000
    return k
