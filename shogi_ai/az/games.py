"""複数局を同時に進め、MCTS の葉をまとめてバッチ推論する対局ランナー。

自己対局（学習データ生成）にも、新旧モデルの対戦・αβ との評価対戦にも使う。
各局の手番側エージェントは
  - MCTSAgent: NN + MCTS（evaluator_key で使う Evaluator を指定）
  - Player    : 通常のプレイヤー（αβ など。その場で手を返す）
のどちらか。
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import cshogi
from cshogi import BLACK

from ..board import DEFAULT_MAX_PLIES, Game
from ..players import Player
from .encode import N_PLANES, encode_board
from .mcts import MCTS


@dataclass(eq=False)
class MCTSAgent:
    evaluator_key: str
    simulations: int = 400
    c_puct: float = 1.5
    fpu_reduction: float = 0.2
    softmax_temperature: float = 1.0
    add_noise: bool = False
    dirichlet_alpha: float = 0.15
    dirichlet_eps: float = 0.25
    temperature_moves: int = 0  # この手数（通算）までは訪問回数に比例して確率的に選ぶ
    temperature: float = 1.0
    resign_winrate: float = 0.0  # 根の勝率がこれ未満なら投了（0 = 投了しない）
    record: bool = False  # 学習データとして (局面, 方策, 根の勝率) を記録するか
    # 探索回数のランダム化（KataGo の Playout Cap Randomization）: 各手を確率 full_prob で simulations 回の
    # 「深い探索」、それ以外は fast_simulations 回の「浅い探索」で指す。学習データにするのは深い探索の手だけ。
    # 浅い探索ではノイズを入れず、投了の判断もしない。同じ計算量でより多くの対局を指せ、勝敗の教師が増える。
    full_prob: float = 1.0
    fast_simulations: int = 0


@dataclass
class GameResult:
    tag: object  # 呼び出し側が付けた識別子
    winner: int | None
    reason: str
    plies: int
    # 学習データ: (hcp 32 バイト, 方策番号の配列, 訪問割合の配列, 根の勝率, 手番の色) のリスト
    samples: list = field(default_factory=list)
    resign_disabled: bool = False  # 投了なしで最後まで指した局か（誤投了率の確認用）
    resign_wrong: bool = False  # 投了できる局面に一度でもなった側が、実際には負けなかったか
    min_winrate: tuple = (1.0, 1.0)  # 先手・後手それぞれの探索後の勝率の最小値（投了の閾値の調整用）


class _Game:
    def __init__(self, black, white, opening, tag, rng, max_plies, allow_resign):
        self.agents = (black, white)
        self.game = Game(max_plies=max_plies)
        for u in opening:
            self.game.play_usi(u)
        self.tag = tag
        self.rng = rng
        self.allow_resign = allow_resign
        self.would_resign: set[int] = set()  # 投了なしの局で、投了の条件を満たした側
        self.min_winrate = [1.0, 1.0]  # 手番の色ごとの探索後の勝率の最小値
        self.trees: dict[int, MCTS] = {}  # id(agent) -> 木（自己対局なら両者で 1 本を共有）
        self.samples = []
        self.goal = None  # 今の手番の探索を打ち切る根の訪問回数
        self.full = True  # 今の手番が深い探索か（探索回数のランダム化）

    def tree_for(self, agent: MCTSAgent) -> MCTS:
        t = self.trees.get(id(agent))
        if t is None:
            t = MCTS(self.game.board, ply=self.game.ply, max_plies=self.game.max_plies, c_puct=agent.c_puct,
                     fpu_reduction=agent.fpu_reduction, softmax_temperature=agent.softmax_temperature,
                     add_noise=agent.add_noise, dirichlet_alpha=agent.dirichlet_alpha,
                     dirichlet_eps=agent.dirichlet_eps, rng=self.rng)
            self.trees[id(agent)] = t
        return t

    def start_search(self, agent: MCTSAgent, tree: MCTS) -> None:
        """手番の探索を始める前に、深い探索か浅い探索かを決め、深い探索なら根にノイズを入れる。"""
        self.full = agent.full_prob >= 1.0 or self.rng.random() < agent.full_prob
        self.goal = agent.simulations if self.full else max(1, agent.fast_simulations)  # 0 だと根が未展開のまま
        tree.add_noise = agent.add_noise and self.full
        if tree.add_noise and tree.root.prior is not None:  # 前の手の探索で展開済みの根（未展開なら展開時に入る）
            tree._apply_noise(tree.root)

    def play(self, move: int) -> None:
        self.game.play(move)
        self.goal = None
        for t in self.trees.values():
            t.add_noise = False  # ノイズは次の手の start_search で、深い探索のときだけ入れる
            t.advance(move)

    def record(self, tree: MCTS) -> None:
        r = tree.root
        hcp = np.empty(1, dtype=cshogi.HuffmanCodedPos)
        self.game.board.to_hcp(hcp)
        probs = r.N / r.N.sum()
        self.samples.append((hcp[0]["hcp"].copy(), r.labels.astype(np.int16), probs.astype(np.float32),
                             (tree.root_value() + 1) / 2, self.game.turn))


def run_games(make_game, n_games: int, evaluators: dict, concurrent: int = 64, seed=None, on_finish=None,
              max_plies: int = DEFAULT_MAX_PLIES, resign_disable_frac: float = 0.1):
    """n_games 局を最大 concurrent 局同時に指し、GameResult のリストを返す。

    make_game(i) -> (先手エージェント, 後手エージェント, 序盤手順（USI）, tag)
    evaluators: evaluator_key -> Evaluator
    resign_disable_frac: 投了を許さない局の割合（投了の判断が正しいかを確かめるため）
    """
    rng = np.random.default_rng(seed)
    pending = deque(range(n_games))
    active: list[_Game] = []
    results = []
    planes = np.zeros((concurrent, N_PLANES, 9, 9), dtype=np.float32)

    while active or pending:
        while pending and len(active) < concurrent:
            black, white, opening, tag = make_game(pending.popleft())
            active.append(_Game(black, white, opening, tag, rng, max_plies, rng.random() >= resign_disable_frac))

        requests = defaultdict(list)  # evaluator_key -> [(木, 葉, 経路, 入力の行)]
        still = []
        row = 0
        for g in active:
            finished = False
            while True:
                if g.game.result() is not None:
                    finished = True
                    break
                b = g.game.board
                agent = g.agents[b.turn]
                if not isinstance(agent, MCTSAgent):
                    m = agent.select_move(g.game)
                    if m == 0:
                        g.game.resign()
                    else:
                        g.play(m)
                    continue
                m1 = 0 if b.is_check() else b.mate_move_in_1ply()
                if m1:  # 1 手詰めは探索せずに指す
                    g.play(m1)
                    continue
                legal = b.legal_moves
                if len(legal) == 1:  # 一手しかないなら探索しない
                    g.play(next(iter(legal)))
                    continue
                tree = g.tree_for(agent)
                if g.goal is None:
                    g.start_search(agent, tree)
                if tree.root.visits >= g.goal:
                    if g.full:  # 学習データと投了の判断は、深い探索の手だけで行う
                        if agent.record:
                            g.record(tree)
                        winrate = (tree.root_value() + 1) / 2
                        g.min_winrate[b.turn] = min(g.min_winrate[b.turn], winrate)
                        if agent.resign_winrate and winrate < agent.resign_winrate:
                            if g.allow_resign:
                                g.game.resign()
                                continue
                            g.would_resign.add(b.turn)
                    temp = agent.temperature if g.game.ply < agent.temperature_moves else 0.0
                    g.play(tree.choose_move(temp))
                    continue
                leaf = tree.select_leaf(planes[row], encode_board)
                if leaf is None:  # 終端に当たった（内部でバックアップ済み）
                    continue
                requests[agent.evaluator_key].append((tree, leaf, tree.take_path(), row))
                row += 1
                break
            if finished:
                r = g.game.result()
                wrong = any(r.winner != 1 - side for side in g.would_resign)  # 投了したかった側が負けなかった
                gr = GameResult(g.tag, r.winner, r.reason, g.game.ply, g.samples, not g.allow_resign, wrong,
                                tuple(g.min_winrate))
                results.append(gr)
                if on_finish:
                    on_finish(gr)
            else:
                still.append(g)
        active = still

        for key, reqs in requests.items():
            rows = [q[3] for q in reqs]
            logits, values = evaluators[key].evaluate(planes[rows])
            for (tree, leaf, path, _), lg, v in zip(reqs, logits, values):
                tree.expand_backup(leaf, path, lg, v)
    return results


def outcome_targets(result: GameResult, max_moves: int = 32):
    """GameResult の samples に勝敗を付けて配列化する。

    戻り値: hcp [n,32], labels [n,K], probs [n,K]（訪問の多い上位 K 手、残りは 0）, z [n], q [n]
      z = 手番側から見た結果（勝ち 1 / 引き分け 0.5 / 負け 0）、q = 根の勝率
    """
    n = len(result.samples)
    hcp = np.empty((n, 32), dtype=np.uint8)
    labels = np.zeros((n, max_moves), dtype=np.int16)
    probs = np.zeros((n, max_moves), dtype=np.float16)
    z = np.empty(n, dtype=np.float32)
    q = np.empty(n, dtype=np.float32)
    for i, (h, lab, p, winrate, color) in enumerate(result.samples):
        hcp[i] = h
        if len(p) > max_moves:  # 上位だけ残して正規化し直す
            top = np.argpartition(-p, max_moves)[:max_moves]
            lab, p = lab[top], p[top] / p[top].sum()
        labels[i, :len(p)] = lab
        probs[i, :len(p)] = p
        z[i] = 0.5 if result.winner is None else float(result.winner == color)
        q[i] = winrate
    return hcp, labels, probs, z, q


def black_score(result: GameResult) -> float:
    """先手から見た得点（勝ち 1 / 引き分け 0.5 / 負け 0）。"""
    return 0.5 if result.winner is None else float(result.winner == BLACK)
