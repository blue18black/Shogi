"""αβ探索（negamax 形式）。フェーズ2の基準 AI 用で、強さより分かりやすさ優先。

- 評価は駒割りのみ（evaluate.py）。指し手ごとの増分を引数で受け渡す
- 各ノードで 1 手詰めを判定（cshogi の C++ 実装。速い）
- 深さ 0 からは静止探索: 取る手だけを読む（王手されていれば全部の応手）。最大 QS_MAX_PLY 手まで
- 千日手は探索向けの簡略判定（同一局面が 1 回出たら）。連続王手の千日手は負け
- 根は反復深化で、浅い探索の結果を次の深さの手順並べ替えに使う

Python で書いているので速くはない（深さ 3 で 1 手 0.1〜1 秒程度）。
"""
from __future__ import annotations

import cshogi
from cshogi import REPETITION_DRAW, REPETITION_LOSE, REPETITION_WIN

from .evaluate import MATE, MATE_THRESHOLD, gain, material, order_key

INF = 1 << 20
QS_MAX_PLY = 8  # 静止探索の最大の深さ


class Searcher:
    def __init__(self):
        self.nodes = 0

    def search(self, board: cshogi.Board, depth: int) -> tuple[int, int]:
        """最善手と評価値（手番側視点）を返す。board は探索後に元に戻る。合法手が無ければ (0, -MATE)。"""
        self.nodes = 0
        moves = list(board.legal_moves)
        if not moves:
            return 0, -MATE
        m1 = 0 if board.is_check() else board.mate_move_in_1ply()
        if m1:
            return m1, MATE - 1
        mat = material(board)
        moves.sort(key=order_key, reverse=True)
        best_move, best = moves[0], -INF
        for d in range(1, depth + 1):
            scored = []
            alpha = -INF
            for m in moves:
                board.push(m)
                v = -self._negamax(board, d - 1, -INF, -alpha, -(mat + gain(m)), 1)
                board.pop()
                scored.append((v, m))
                if v > alpha:
                    alpha = v
            # 次の深さは良かった順に読む（同点なら前の順序を保つ）
            scored.sort(key=lambda t: t[0], reverse=True)
            moves = [m for _, m in scored]
            best, best_move = scored[0]
            if best >= MATE_THRESHOLD:  # 詰みを見つけたらそれ以上深く読まない
                break
        return best_move, best

    def _negamax(self, b: cshogi.Board, depth: int, alpha: int, beta: int, mat: int, ply: int) -> int:
        self.nodes += 1
        rep = b.is_draw(16)
        if rep == REPETITION_DRAW:
            return 0
        if rep == REPETITION_WIN:  # 相手が王手をかけ続けた
            return MATE - ply
        if rep == REPETITION_LOSE:
            return -(MATE - ply)
        in_check = b.is_check()
        if not in_check and b.mate_move_in_1ply():
            return MATE - ply - 1
        if depth <= 0:
            return self._quiesce(b, alpha, beta, mat, ply, 0, in_check)
        moves = list(b.legal_moves)
        if not moves:
            return -(MATE - ply)
        moves.sort(key=order_key, reverse=True)
        best = -INF
        for m in moves:
            b.push(m)
            v = -self._negamax(b, depth - 1, -beta, -alpha, -(mat + gain(m)), ply + 1)
            b.pop()
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        return best

    def _quiesce(self, b, alpha, beta, mat, ply, qply, in_check) -> int:
        """取る手だけを読む。王手されていれば全部の応手を読む（詰みを見落とさないため）。"""
        if qply > 0:
            self.nodes += 1
            if not in_check and b.mate_move_in_1ply():
                return MATE - ply - 1
        if in_check:
            moves = list(b.legal_moves)
            if not moves:
                return -(MATE - ply)
            best = -INF
        else:
            best = mat  # 何もしない（取らない）という選択肢
            if best >= beta or qply >= QS_MAX_PLY:
                return best
            alpha = max(alpha, best)
            moves = [m for m in b.legal_moves if cshogi.move_cap(m)]
        if qply >= QS_MAX_PLY:  # 王手の連続で深くなりすぎたら駒割りで打ち切る
            return mat
        moves.sort(key=order_key, reverse=True)
        for m in moves:
            b.push(m)
            v = -self._quiesce(b, -beta, -alpha, -(mat + gain(m)), ply + 1, qply + 1, b.is_check())
            b.pop()
            if v > best:
                best = v
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        break
        return best
