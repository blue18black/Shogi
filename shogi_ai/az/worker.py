"""multiprocessing のワーカープロセスで実行するタスク（自己対局・対戦）。

ワーカーは学習ループの間ずっと生かしておき、モデルはファイルパスで受け取ってキャッシュする
（チェックポイントはイテレーションごとに別ファイルなので、パスが同じなら中身も同じ）。
Windows の spawn 方式で動くよう、すべてモジュールのトップレベル関数にしている。
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict

import numpy as np

_device = None
_evaluators: "OrderedDict[str, object]" = OrderedDict()
_classic_players: dict = {}
_books: dict[str, list] = {}
_gpu_duty = 1.0  # GPU を使う時間の割合の目安（1 未満なら推論のあとに休む）


# 誤投了率を数える投了の閾値の候補（勝率）
RESIGN_THRESHOLDS = (0.002, 0.005, 0.01, 0.02, 0.03, 0.05)


def init_worker(device: str, cpu_threads: int = 1, gpu_duty: float = 1.0) -> None:
    """Pool の initializer: デバイス設定と CPU スレッド数の制限（過剰並列を防ぐ）。"""
    global _device, _gpu_duty
    import signal

    import torch

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C は親プロセスだけが処理する
    from ..power import disable_power_throttling

    disable_power_throttling()  # 裏で動かしても省電力のコアに回されないように

    torch.set_num_threads(cpu_threads)
    from .network import resolve_device

    _device = resolve_device(device)
    _gpu_duty = gpu_duty


def throttle(ev, duty: float):
    """推論にかかった時間に比例して休み、GPU の負荷（と発熱）を duty 程度に抑える。"""
    if duty >= 1.0:
        return ev
    f = ev.evaluate

    def evaluate(planes):
        t = time.perf_counter()
        out = f(planes)
        time.sleep((time.perf_counter() - t) * (1.0 / duty - 1.0))
        return out

    ev.evaluate = evaluate
    return ev


def get_evaluator(path: str):
    """モデルを読み込んで Evaluator を返す（直近 3 つまでキャッシュ）。"""
    from .network import Evaluator, load_model

    if path in _evaluators:
        _evaluators.move_to_end(path)
        return _evaluators[path]
    ev = throttle(Evaluator(load_model(path, _device), _device), _gpu_duty)
    _evaluators[path] = ev
    while len(_evaluators) > 3:
        _evaluators.popitem(last=False)
    return ev


def _book(path: str | None) -> list[list[str]]:
    if not path:
        return []
    if path not in _books:
        with open(path, encoding="utf-8") as f:
            _books[path] = [line.split() for line in f if line.strip()]
    return _books[path]


def _agent(key: str, m: dict, **kw):
    from .games import MCTSAgent

    names = ("simulations", "c_puct", "fpu_reduction", "softmax_temperature", "dirichlet_alpha", "dirichlet_eps")
    return MCTSAgent(key, **{k: m[k] for k in names if k in m}, **kw)


def selfplay_task(args):
    """自己対局 n_games 局。戻り値: (hcp, labels, probs, z, q, 統計 dict)。

    sp: selfplay の設定（dict）。序盤は定跡からランダムに 1 手順選び、0〜book_plies 手のどこかで切って始める。
    """
    from .games import black_score, outcome_targets, run_games

    model_path, mcts_cfg, sp, n_games, seed = args
    t = time.perf_counter()
    ev = get_evaluator(model_path)
    n0 = ev.n_evals
    rng = np.random.default_rng(seed)
    book = _book(sp.get("book"))
    agent = _agent("m", mcts_cfg, add_noise=True, temperature_moves=sp["temperature_moves"],
                   temperature=sp.get("temperature", 1.0), resign_winrate=sp.get("resign_winrate", 0.0), record=True,
                   full_prob=sp.get("full_prob", 1.0), fast_simulations=sp.get("fast_simulations", 0))

    def make(i):
        opening = ()
        if book:
            line = book[rng.integers(len(book))]
            opening = tuple(line[:rng.integers(0, min(len(line), sp.get("book_plies", 16)) + 1)])
        return agent, agent, opening, i

    results = run_games(make, n_games, {"m": ev}, sp["concurrent_games"], seed,
                        max_plies=sp.get("max_plies", 320), resign_disable_frac=sp.get("resign_disable_frac", 0.1))
    parts = [outcome_targets(r) for r in results]
    hcp, labels, probs, z, q = (np.concatenate([p[k] for p in parts]) for k in range(5))
    scores = np.array([black_score(r) for r in results])
    no_resign = [r for r in results if r.resign_disabled]
    stats = {
        "games": len(results),
        "plies": int(sum(r.plies for r in results)),
        "black_wins": int((scores == 1).sum()),
        "white_wins": int((scores == 0).sum()),
        "draws": int((scores == 0.5).sum()),
        "resigns": sum(r.reason == "resign" for r in results),
        "no_resign_games": len(no_resign),
        "resign_wrong": sum(r.resign_wrong for r in no_resign),
        # 投了なしの局で、閾値ごとに「投了の条件を満たした側の数」と「そのうち負けなかった数」
        "resign_hits": [sum(r.min_winrate[s] < t for r in no_resign for s in (0, 1)) for t in RESIGN_THRESHOLDS],
        "resign_misses": [sum(r.min_winrate[s] < t and r.winner != 1 - s for r in no_resign for s in (0, 1))
                          for t in RESIGN_THRESHOLDS],
        "evals": ev.n_evals - n0,
        "seconds": time.perf_counter() - t,
        "pid": os.getpid(),
    }
    return hcp, labels, probs, z, q, stats


def match_task(args):
    """モデル A と相手（'az:<path>' または 'ab:4' などのプレイヤー指定）の対戦。

    sims は MCTS 側（az 同士なら両方）に適用する。
    openings の各序盤で先後を入れ替えて 2 局ずつ指し、A 視点の得点（1 / 0.5 / 0）と終局理由のリストを返す。
    """
    from ..players import make_player
    from .games import black_score, run_games

    path_a, opponent, openings, sims, mcts_cfg, concurrent, seed = args
    evaluators = {"a": get_evaluator(path_a)}
    agent_a = _agent("a", mcts_cfg | {"simulations": sims})
    if opponent.startswith("az:"):
        evaluators["b"] = get_evaluator(opponent[3:])
        agent_b = _agent("b", mcts_cfg | {"simulations": sims})
    else:
        if opponent not in _classic_players:
            _classic_players[opponent] = make_player(opponent)
        agent_b = _classic_players[opponent]

    def make(i):
        op = openings[i // 2]
        a_black = i % 2 == 0
        return (agent_a, agent_b, op, a_black) if a_black else (agent_b, agent_a, op, a_black)

    results = run_games(make, 2 * len(openings), evaluators, concurrent, seed, resign_disable_frac=1.0)
    return [(black_score(r) if r.tag else 1 - black_score(r), r.reason, r.plies) for r in results]


def run_model_match(pool, workers: int, path_a: str, opponent: str, games: int, sims: int, opening_plies: int,
                    mcts_cfg: dict, concurrent: int, seed: int, book: str | None = None):
    """モデル path_a と opponent の対戦を pool のワーカーに分配し、A 視点の MatchResult を返す。"""
    from ..match import MatchResult, make_openings

    openings = make_openings((games + 1) // 2, opening_plies, seed, book)
    # αβ 相手は CPU が律速なので細かく分ける。az 同士は推論バッチを大きくするため 1 タスク 16 ペア以上にまとめる
    per = 16 if opponent.startswith("az:") else 2
    w = min(workers * (1 if per == 16 else 4), max(1, len(openings) // per))
    futs = [pool.submit(match_task, (path_a, opponent, openings[i::w], sims, mcts_cfg, concurrent, seed + i))
            for i in range(w)]
    res = MatchResult("az:" + path_a, opponent)
    for f in futs:
        for s, reason, plies in f.result():
            res.reasons[reason] += 1
            res.plies += plies
            if s == 1:
                res.wins += 1
            elif s == 0:
                res.losses += 1
            else:
                res.draws += 1
    return res
