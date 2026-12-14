"""AI 同士の対局と、N 局の対戦（勝率・Elo 差の集計）。

公平にするため、序盤手順（ランダム、または定跡ファイルから）ごとに先後を入れ替えて 2 局ずつ指す。
（決定的な AI 同士だと毎回同じ棋譜になるのを防ぐ目的もある）
"""
from __future__ import annotations

import math
import multiprocessing as mp
import random
import time
from collections import Counter
from dataclasses import dataclass, field

import cshogi
from cshogi import BLACK

from .board import DEFAULT_MAX_PLIES, Game
from .players import Player, make_player


@dataclass
class GameResult:
    winner: int | None  # BLACK / WHITE / None（引き分け）
    reason: str
    moves: list[str]  # USI 表記（序盤手順込み）
    time_black: float  # 先手の思考時間合計 [秒]
    time_white: float


def play_game(black: Player, white: Player, opening=(), seed: int | None = None,
              max_plies: int = DEFAULT_MAX_PLIES) -> GameResult:
    """1 局指す。opening（USI 表記の手順）を指した局面から開始する。"""
    black.reset(seed)
    white.reset(None if seed is None else seed + 1)
    g = Game(max_plies=max_plies)
    for u in opening:
        g.play_usi(u)
    t = [0.0, 0.0]
    while g.result() is None:
        player = black if g.turn == BLACK else white
        t0 = time.perf_counter()
        m = player.select_move(g)
        t[g.turn] += time.perf_counter() - t0
        if m == 0:
            g.resign()
            break
        if not g.board.is_legal(m):
            raise ValueError(f"{player.name} が非合法手 {cshogi.move_to_usi(m)} を指した")
        g.play(m)
    r = g.result()
    return GameResult(r.winner, r.reason, g.usi_moves(), t[0], t[1])


def random_openings(n: int, plies: int, seed: int) -> list[tuple[str, ...]]:
    """重複しないランダムな序盤手順（USI 表記）を n 個作る。"""
    rng = random.Random(seed)
    seen: set[tuple[str, ...]] = set()
    out = []
    for _ in range(n * 50):
        if len(out) >= n:
            break
        g = Game()
        for _ in range(plies):
            if g.result() is not None:
                break
            g.play(rng.choice(g.legal_moves()))
        seq = tuple(g.usi_moves())
        if seq not in seen:
            seen.add(seq)
            out.append(seq)
    while len(out) < n:
        out.append(out[len(out) % max(1, len(seen))] if out else ())
    return out


def book_openings(path: str, n: int, seed: int, plies: int | None = None) -> list[tuple[str, ...]]:
    """定跡ファイル（scripts/make_openings.py で作る。1 行 1 手順）から重複なく n 個選ぶ。

    plies を指定すればその手数で切る（切った結果の重複も除く）。足りなければ重複を許す。
    """
    with open(path, encoding="utf-8") as f:
        lines = [tuple(line.split()[:plies] if plies else line.split()) for line in f if line.strip()]
    rng = random.Random(seed)
    rng.shuffle(lines)
    out, seen = [], set()
    for seq in lines:
        if seq not in seen:
            seen.add(seq)
            out.append(seq)
            if len(out) >= n:
                break
    while len(out) < n:
        out.append(out[len(out) % len(seen)])
    return out


def make_openings(n: int, opening_plies: int, seed: int, book: str | None = None) -> list[tuple[str, ...]]:
    """book があれば定跡から、無ければランダムに序盤手順を n 個作る。"""
    if book:
        return book_openings(book, n, seed, opening_plies or None)
    return random_openings(n, opening_plies, seed)


# ---------------------------------------------------------------- 並列対戦
_worker_players: dict[str, Player] = {}


def _get_player(spec: str) -> Player:
    """ワーカープロセス内でプレイヤーを使い回す（モデル読込などを 1 回で済ませる）。"""
    if spec not in _worker_players:
        _worker_players[spec] = make_player(spec)
    return _worker_players[spec]


def _play_task(task):
    """(A の指定, B の指定, A が先手か, 序盤, 種, 最大手数) を受け取り A 視点の結果を返す。"""
    spec_a, spec_b, a_is_black, opening, seed, max_plies = task
    a = _get_player(spec_a)
    b = _get_player(spec_b) if spec_b != spec_a else make_player(spec_b)
    if a_is_black:
        r = play_game(a, b, opening, seed, max_plies)
        ta, tb = r.time_black, r.time_white
    else:
        r = play_game(b, a, opening, seed, max_plies)
        ta, tb = r.time_white, r.time_black
    if r.winner is None:
        score = 0
    else:
        score = 1 if (r.winner == BLACK) == a_is_black else -1
    return score, r.reason, ta, tb, len(r.moves)


@dataclass
class MatchResult:
    spec_a: str
    spec_b: str
    wins: int = 0
    draws: int = 0
    losses: int = 0
    time_a: float = 0.0
    time_b: float = 0.0
    plies: int = 0
    reasons: Counter = field(default_factory=Counter)

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score_rate(self) -> float:
        """勝率（引き分けは 0.5 勝）。"""
        return (self.wins + 0.5 * self.draws) / max(1, self.games)

    @property
    def elo_diff(self) -> float:
        """A から見た推定 Elo 差（全勝・全敗は ±800 で打ち切り）。"""
        p = min(max(self.score_rate, 1e-3), 1 - 1e-3)
        return max(-800.0, min(800.0, -400 * math.log10(1 / p - 1)))

    def summary(self) -> str:
        n = max(1, self.games)
        reasons = ", ".join(f"{k} {v}" for k, v in self.reasons.most_common())
        return (
            f"{self.spec_a} vs {self.spec_b}: {self.wins}勝 {self.draws}分 {self.losses}敗 "
            f"(勝率 {self.score_rate * 100:.1f}%, Elo差 {self.elo_diff:+.0f}, 平均 {self.plies / n:.0f} 手) "
            f"思考時間/局 A={self.time_a / n:.2f}s B={self.time_b / n:.2f}s  終局理由: {reasons}"
        )

    def to_dict(self) -> dict:
        n = max(1, self.games)
        return {
            "a": self.spec_a, "b": self.spec_b, "games": self.games,
            "wins": self.wins, "draws": self.draws, "losses": self.losses,
            "score_rate": round(self.score_rate, 4), "elo_diff": round(self.elo_diff, 1),
            "avg_plies": round(self.plies / n, 1), "reasons": dict(self.reasons),
            "time_a_per_game": round(self.time_a / n, 3),
            "time_b_per_game": round(self.time_b / n, 3),
        }


def run_match(
    spec_a: str,
    spec_b: str,
    n_games: int = 100,
    opening_plies: int = 4,
    workers: int = 1,
    seed: int = 0,
    max_plies: int = DEFAULT_MAX_PLIES,
    progress: bool = True,
    book: str | None = None,
) -> MatchResult:
    """A と B を n_games 局（偶数に切り上げ）対戦させる。workers>1 ならプロセス並列。

    book（定跡ファイル）を渡せば、序盤はそこから選ぶ（opening_plies 手で切る）。
    """
    pairs = (n_games + 1) // 2
    openings = make_openings(pairs, opening_plies, seed, book)
    tasks = []
    for i, op in enumerate(openings):
        tasks.append((spec_a, spec_b, True, op, seed * 100003 + 2 * i, max_plies))
        tasks.append((spec_a, spec_b, False, op, seed * 100003 + 2 * i + 1, max_plies))

    res = MatchResult(spec_a, spec_b)
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=len(tasks), desc=f"{spec_a} vs {spec_b}", ncols=100)

    def collect(out):
        score, reason, ta, tb, plies = out
        res.time_a += ta
        res.time_b += tb
        res.plies += plies
        res.reasons[reason] += 1
        if score > 0:
            res.wins += 1
        elif score < 0:
            res.losses += 1
        else:
            res.draws += 1
        if bar:
            bar.update(1)
            bar.set_postfix_str(f"{res.wins}-{res.draws}-{res.losses}")

    if workers <= 1:
        for t in tasks:
            collect(_play_task(t))
    else:
        # Windows は spawn 方式。呼び出し側は if __name__ == "__main__": で守ること
        with mp.get_context("spawn").Pool(workers) as pool:
            for out in pool.imap_unordered(_play_task, tasks, chunksize=1):
                collect(out)
    if bar:
        bar.close()
    return res
