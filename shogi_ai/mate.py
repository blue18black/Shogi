"""詰み探索（df-pn）。cshogi に入っている C++ 実装の DfPn を使う。

手番側が相手玉を詰ませられるかを調べ、詰むなら詰ませ方の手順（読み筋）を返す。
MCTS は長い詰みを見落としやすいので、エンジンでは探索の前に根の局面でこれを呼ぶ。
"""
from __future__ import annotations

import cshogi


class MateSearcher:
    """df-pn による詰み探索。max_nodes は 1 回に調べる局面数の上限（多いほど長い詰みも見つかるが遅い）。"""

    def __init__(self, max_nodes: int = 100_000, max_depth: int = 31):
        self.dfpn = cshogi.DfPn()
        self.dfpn.set_max_search_node(max_nodes)
        self.dfpn.set_max_depth(max_depth)  # 調べる手数の上限（奇数）
        self.max_nodes = max_nodes

    def set_max_nodes(self, n: int) -> None:
        self.max_nodes = n
        self.dfpn.set_max_search_node(n)

    def find(self, board: cshogi.Board) -> list[int] | None:
        """手番側に詰みがあれば詰ませ方の手順（最初の手が指すべき手）、無ければ（分からなければ）None。"""
        if self.max_nodes <= 0 or board.is_check():  # 王手をかけられている側は攻めの詰み探索をしない
            return None
        self.dfpn.stop(False)  # 前に stop() した印が残っていると、すぐ「詰みなし」で終わってしまうため
        if not self.dfpn.search(board):
            return None
        pv = list(self.dfpn.get_pv(board))
        return pv or [self.dfpn.get_move(board)]

    def stop(self) -> None:
        """別のスレッドから探索を打ち切る。"""
        self.dfpn.stop(True)

    @property
    def searched_nodes(self) -> int:
        return int(self.dfpn.searched_node)
