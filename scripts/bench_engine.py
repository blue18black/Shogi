"""盤面エンジンの速度計測: perft・ランダム対局・NN 入力特徴量の作成。

使い方: python scripts/bench_engine.py [--depth 4] [--games 300]
"""
import argparse
import os
import sys
import time

import numpy as np
import cshogi
from cshogi.dlshogi import FEATURES1_NUM, FEATURES2_NUM, make_input_features

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shogi_ai import Game, legal_moves_and_labels, perft  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--games", type=int, default=300)
    args = ap.parse_args()

    # perft（初期局面）
    t = time.perf_counter()
    n = perft(cshogi.Board(), args.depth)
    dt = time.perf_counter() - t
    print(f"perft({args.depth}) = {n:,}  {dt:.2f}s  ({n / dt / 1e6:.2f} M局面/s)")

    # ランダム対局（Game による勝敗判定込み）
    rng = np.random.default_rng(0)
    t = time.perf_counter()
    plies = 0
    reasons = {}
    for _ in range(args.games):
        g = Game()
        while g.result() is None:
            ms = g.legal_moves()
            g.play(ms[rng.integers(len(ms))])
        plies += g.ply
        reasons[g.result().reason] = reasons.get(g.result().reason, 0) + 1
    dt = time.perf_counter() - t
    print(f"ランダム対局 {args.games} 局: {plies / dt:,.0f} 手/s, 平均 {plies / args.games:.0f} 手, 終局理由 {reasons}")

    # 合法手 + 方策番号、入力特徴量
    b = cshogi.Board("ln1g3nl/1r3kg2/p2pppsp1/2ps2p1p/1p7/2P1P1P2/PPSP1P2P/2G1K2R1/LN3G1NL b Bb 1")
    f1 = np.zeros((FEATURES1_NUM, 9, 9), np.float32)
    f2 = np.zeros((FEATURES2_NUM, 9, 9), np.float32)
    k = 20000
    t = time.perf_counter()
    for _ in range(k):
        legal_moves_and_labels(b)
    t1 = (time.perf_counter() - t) / k * 1e6
    t = time.perf_counter()
    for _ in range(k):
        make_input_features(b, f1, f2)
    t2 = (time.perf_counter() - t) / k * 1e6
    print(f"合法手+方策番号: {t1:.1f}us/局面（{len(b.legal_moves)} 手）, 入力特徴量: {t2:.1f}us/局面")


if __name__ == "__main__":
    main()
