"""AI 同士を N 局対戦させて勝率を出す。

例:
  python scripts/arena.py ab:2 random --games 20
  python scripts/arena.py ab:3 ab:2 --games 100 --workers 8 --out results/arena.jsonl

プレイヤー指定は shogi_ai/players.py を参照（random, ab:<深さ> など）。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shogi_ai.board import DEFAULT_MAX_PLIES  # noqa: E402
from shogi_ai.match import run_match  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="AI 同士の対戦")
    ap.add_argument("a", help="プレイヤーA（例: ab:3）")
    ap.add_argument("b", help="プレイヤーB（例: random）")
    ap.add_argument("--games", type=int, default=100, help="対局数（偶数に切り上げ、序盤ごとに先後入替）")
    ap.add_argument("--opening-plies", type=int, default=4, help="序盤の手数（定跡を使うときは 0 で全部）")
    ap.add_argument("--book", help="定跡ファイル（例: data/openings16.txt）。無ければランダムな序盤")
    ap.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES, help="この手数で引き分け")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="並列プロセス数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="結果を JSON Lines で追記するファイル")
    args = ap.parse_args()

    t = time.perf_counter()
    res = run_match(args.a, args.b, args.games, args.opening_plies, args.workers, args.seed, args.max_plies,
                    book=args.book)
    print(res.summary())
    print(f"所要時間 {time.perf_counter() - t:.1f}s")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        rec = res.to_dict() | {"opening_plies": args.opening_plies, "max_plies": args.max_plies, "book": args.book,
                               "seed": args.seed, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
