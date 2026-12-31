"""PUCT による MCTS（AlphaZero / dlshogi 方式）。

外部からバッチ推論を差し込めるように、1 回のシミュレーションを
  leaf = tree.select_leaf(planes)        # 葉を選び、その局面の入力特徴量を planes に書く
                                         # （終端なら内部で即バックアップして None）
  tree.expand_backup(leaf, logits, p)    # 推論結果（方策ロジット・勝率）で展開・逆伝播
の 2 段階に分けている。

- 盤面はノードに持たせず、木が持つ 1 枚の cshogi.Board で根から指し進めて葉で戻す
- 千日手（探索向けの簡略判定）は経路によって変わるので、ノードに入るたびに判定する
- 終端: 合法手なし＝負け、入玉宣言＝勝ち、1 手詰めあり＝勝ち、最大手数＝引き分け
- 仮想損失: 葉を選んだ時点で経路に「1 回訪問・負け」を仮に足し、評価が返ったら本当の値に置き換える。
  これで 1 局の中でも複数の葉を同時に選んでまとめて推論できる
- 未訪問の子の Q（FPU）は「そのノードの NN の評価 - fpu_reduction」。親の平均値を使うと
  仮想損失で平均が下がり、仮想損失を受けた子の方が未訪問の子より良く見えてしまうため

値はすべて「そのノードの手番側から見た値」（+1 勝ち / -1 負け）。NN の勝率 p は 2p-1 に直す。
"""
from __future__ import annotations

import math

import numpy as np
import cshogi
from cshogi import (NOT_REPETITION, REPETITION_DRAW, REPETITION_INFERIOR, REPETITION_LOSE, REPETITION_SUPERIOR,
                    REPETITION_WIN)
from numba import njit

from ..board import DEFAULT_MAX_PLIES
from ..moves import N_ACTIONS, legal_moves_and_labels

# 千日手の判定結果 → 手番側の値
_REPETITION_VALUE = {REPETITION_DRAW: 0.0, REPETITION_WIN: 1.0, REPETITION_LOSE: -1.0,
                     REPETITION_SUPERIOR: 1.0, REPETITION_INFERIOR: -1.0}


@njit(cache=True)
def _puct_select(N, W, prior, visits, c_puct, fpu):
    """PUCT スコア最大の子の番号。未訪問の子の Q は fpu。"""
    sq = c_puct * math.sqrt(visits + 1)
    best = 0
    best_s = -1e30
    for i in range(N.shape[0]):
        q = W[i] / N[i] if N[i] > 0 else fpu
        s = q + sq * prior[i] / (1.0 + N[i])
        if s > best_s:
            best_s = s
            best = i
    return best


class Node:
    """探索木のノード。子の統計は配列でまとめて持つ。"""

    __slots__ = ("moves", "labels", "prior", "N", "W", "children", "visits", "terminal", "value")

    def __init__(self):
        self.moves = None  # 合法手の配列
        self.labels = None  # 各合法手の方策番号
        self.prior = None  # 展開済みなら事前確率の配列
        self.N = None  # 子ごとの訪問回数（仮想損失を含む）
        self.W = None  # 子ごとの価値の合計（このノードの手番視点）
        self.children = None
        self.visits = 0  # 子の訪問回数の合計
        self.terminal = None  # 局面だけで決まる終端なら手番視点の値
        self.value = 0.0  # 展開時の NN の評価（手番視点 -1..1）。未訪問の子の Q の基準にする

    def prepare(self, board: cshogi.Board, mate_ply: int = 1) -> None:
        """合法手を求め、終端かどうかを判定する（展開前に 1 回だけ）。

        mate_ply 手以内の詰みがあれば勝ちの終端にする（1 なら 1 手詰めだけ。3, 5, 7 も指定できる）。
        """
        if self.moves is not None or self.terminal is not None:
            return
        moves, labels = legal_moves_and_labels(board)
        if len(moves) == 0:
            self.terminal = -1.0  # 詰み（打ち歩詰めしか無い場合も含む）
        elif board.is_nyugyoku():
            self.terminal = 1.0  # 入玉宣言できる
        elif not board.is_check() and (board.mate_move(mate_ply) if mate_ply >= 3 else board.mate_move_in_1ply()):
            self.terminal = 1.0  # 詰みがある
        else:
            self.moves, self.labels = moves, labels


class MCTS:
    """1 局面を根とする探索木。advance() で根を子に移して木を再利用する。

    board は履歴（千日手の判定用）ごと複製して持つ。ply は根の局面の手数（最大手数の判定用）。
    leaf_mate_ply は葉で調べる詰みの手数（1 = 1 手詰めだけ。対局用のエンジンでは 3〜7 にすると終盤に強くなる）。
    """

    def __init__(self, board: cshogi.Board, ply: int = 0, max_plies: int = DEFAULT_MAX_PLIES,
                 c_puct=1.5, fpu_reduction=0.2, softmax_temperature=1.0,
                 add_noise=False, dirichlet_alpha=0.15, dirichlet_eps=0.25, rng=None, leaf_mate_ply=1):
        self.board = board.copy()
        self.ply = ply
        self.max_plies = max_plies
        self.leaf_mate_ply = leaf_mate_ply
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.softmax_temperature = softmax_temperature
        self.add_noise = add_noise
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.rng = rng if rng is not None else np.random.default_rng()
        self.root = Node()
        self.root.prepare(self.board, leaf_mate_ply)
        self.pending = 0  # 推論待ちの葉の数

    # ---- 根の操作
    def advance(self, move: int) -> None:
        """着手 move を指した局面に根を移す（探索済みの部分木はそのまま再利用）。"""
        r = self.root
        child = None
        if r.prior is not None:
            idx = np.flatnonzero(r.moves == move)
            if len(idx):
                child = r.children[idx[0]]
        self.board.push(move)
        self.ply += 1
        self.root = child if child is not None else Node()
        self.root.prepare(self.board, self.leaf_mate_ply)
        if self.add_noise and self.root.prior is not None:
            self._apply_noise(self.root)

    def _apply_noise(self, node: Node) -> None:
        """根の事前確率にディリクレノイズを混ぜる（自己対局の探索の多様性のため）。"""
        if len(node.prior) > 1:
            noise = self.rng.dirichlet([self.dirichlet_alpha] * len(node.prior))
            node.prior = ((1 - self.dirichlet_eps) * node.prior + self.dirichlet_eps * noise).astype(np.float32)

    # ---- シミュレーション
    def select_leaf(self, planes: np.ndarray, encode) -> Node | None:
        """根から PUCT で降りて未展開の葉を選ぶ。

        葉なら encode(board, planes) で入力特徴量を書いて返す。終端に着いたら即バックアップして None。
        """
        node = self.root
        b = self.board
        path = []
        value = None
        while True:
            if node.terminal is not None:
                value = node.terminal
                break
            if node.prior is None:
                break
            idx = _puct_select(node.N, node.W, node.prior, node.visits, self.c_puct,
                               node.value - self.fpu_reduction)
            child = node.children[idx]
            if child is None:
                child = node.children[idx] = Node()
            node.N[idx] += 1  # 仮想損失（評価が返ったら本当の値に置き換える）
            node.W[idx] -= 1
            node.visits += 1
            path.append((node, idx))
            b.push(int(node.moves[idx]))
            node = child
            rep = b.is_draw(16)
            if rep != NOT_REPETITION:
                value = _REPETITION_VALUE.get(rep, 0.0)
                break
            if self.ply + len(path) >= self.max_plies:
                value = 0.0
                break
            node.prepare(b, self.leaf_mate_ply)
        if value is None:
            encode(b, planes)
        for _ in path:
            b.pop()
        if value is not None:
            self._backup(path, value)
            return None
        self._pending_path = path
        self.pending += 1
        return node

    def take_path(self):
        """直前の select_leaf の経路（同時に複数の葉を待つ呼び出し側が保持する）。"""
        return self._pending_path

    def expand_backup(self, leaf: Node, path, logits: np.ndarray, winrate: float) -> None:
        """葉を推論結果（方策ロジット 2187 次元・手番側の勝率）で展開し、値を根まで伝える。"""
        if leaf.prior is None:  # 同じ葉が二重に来た場合は統計だけ更新
            lg = logits[leaf.labels].astype(np.float64) / self.softmax_temperature
            lg -= lg.max()
            p = np.exp(lg)
            leaf.prior = (p / p.sum()).astype(np.float32)
            n = len(p)
            leaf.N = np.zeros(n, dtype=np.float32)
            leaf.W = np.zeros(n, dtype=np.float32)
            leaf.children = [None] * n
            leaf.value = 2.0 * float(winrate) - 1.0
            if leaf is self.root and self.add_noise:
                self._apply_noise(leaf)
        self.pending -= 1
        self._backup(path, 2.0 * float(winrate) - 1.0)

    @staticmethod
    def _backup(path, value: float) -> None:
        """value は葉の手番視点。1 段上がるごとに手番が替わるので符号を反転する。仮想損失（-1）を取り消す。"""
        v = value
        for node, idx in reversed(path):
            v = -v
            node.W[idx] += v + 1.0

    # ---- 結果の取り出し
    def policy(self) -> np.ndarray:
        """根の訪問回数分布（方策番号 2187 次元）。学習の方策ターゲットになる。"""
        pi = np.zeros(N_ACTIONS, dtype=np.float32)
        r = self.root
        if r.N is not None and r.visits > 0:
            pi[r.labels] = r.N / r.N.sum()
        return pi

    def choose_move(self, temperature: float = 0.0) -> int:
        """temperature>0 なら訪問回数^(1/T) に比例して確率的に、0 なら最多訪問手。"""
        r = self.root
        if temperature > 0:
            w = r.N.astype(np.float64) ** (1.0 / temperature)
            return int(r.moves[self.rng.choice(len(w), p=w / w.sum())])
        best = np.flatnonzero(r.N == r.N.max())
        best = best[np.argmax(r.prior[best])] if len(best) > 1 else best[0]  # 同数なら事前確率の高い方
        return int(r.moves[best])

    def root_value(self) -> float:
        """根の平均価値（手番視点 -1..1）。"""
        r = self.root
        if r.terminal is not None:
            return r.terminal
        return float(r.W.sum() / r.visits) if r.visits else 0.0

    def pv(self, max_len: int = 10) -> list[int]:
        """最多訪問の手を辿った読み筋。"""
        out = []
        node = self.root
        while node is not None and node.prior is not None and node.visits > 0 and len(out) < max_len:
            i = int(np.argmax(node.N))
            out.append(int(node.moves[i]))
            node = node.children[i]
        return out


def search(evaluator, board: cshogi.Board, simulations: int, batch: int = 8, ply: int = 0, **kw) -> MCTS:
    """1 局面を探索する（仮想損失で最大 batch 個の葉をまとめて推論）。"""
    from .encode import N_PLANES, encode_board

    tree = MCTS(board, ply=ply, **kw)
    if tree.root.terminal is not None:
        return tree
    planes = np.zeros((batch, N_PLANES, 9, 9), dtype=np.float32)
    while tree.root.visits < simulations:
        simulate_batch(tree, evaluator, planes, min(batch, simulations - tree.root.visits))
    return tree


def simulate_batch(tree: MCTS, evaluator, planes: np.ndarray, n: int) -> int:
    """最大 n 回のシミュレーションを、葉をまとめて 1 回の推論で行う。推論した葉の数を返す。

    planes は [n 以上, 119, 9, 9] の作業用の配列。
    """
    from .encode import encode_board

    leaves = []
    for _ in range(n):
        leaf = tree.select_leaf(planes[len(leaves)], encode_board)
        if leaf is None:  # 終端（バックアップ済み）
            continue
        collided = any(leaf is lf for lf, _ in leaves)
        leaves.append((leaf, tree.take_path()))
        if collided:  # 同じ葉をもう一度選んだ（未展開の根など）。ここでバッチを締め切る
            break
    if leaves:
        logits, values = evaluator.evaluate(planes[:len(leaves)])
        for (leaf, path), lg, v in zip(leaves, logits, values):
            tree.expand_backup(leaf, path, lg, v)
    return len(leaves)
