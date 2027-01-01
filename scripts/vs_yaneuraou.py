"""自分の USI エンジン（usi_engine.bat）を、読む局面数を変えたやねうら王と対戦させて強さを測る。

やねうら王の読む量を段階的に変えて対戦し、どのくらいの設定と互角かを見る（結果は results/vs_yaneuraou.jsonl に追記）。
  python scripts/vs_yaneuraou.py --nodes 1000 10000 100000 --games 20
  python scripts/vs_yaneuraou.py --model checkpoints/sl10x192/best.pt --nodes 10000
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from shogi_ai.match import run_match  # noqa: E402

DEFAULT_ENGINE = "engines/yaneuraou/tuyou11mini/YaneuraOu_SFNN_ka2_4096_8_64_progress8-V990DEV_AVX2.exe"
ENGINE_OPTIONS = "FV_SCALE=24,Threads=1,USI_Hash=64,USI_OwnBook=false"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="やねうら王と対戦させて強さを測る")
    ap.add_argument("--model", default="checkpoints/rl10x192/best.pt", help="自分のエンジンで使うモデル")
    ap.add_argument("--byoyomi", type=int, default=1000, help="自分のエンジンの 1 手の時間 [ms]")
    ap.add_argument("--nodes", type=int, nargs="+", default=[1000, 10000, 100000], help="やねうら王の 1 手の局面数")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2, help="同時に進める対局数（自分のエンジンが GPU をその数だけ使う）")
    ap.add_argument("--engine", default=DEFAULT_ENGINE, help="やねうら王の実行ファイル")
    ap.add_argument("--book", default="data/openings16.txt")
    ap.add_argument("--out", default="results/vs_yaneuraou.jsonl")
    args = ap.parse_args()

    os.chdir(ROOT)
    ours = f"usi:usi_engine.bat@byoyomi={args.byoyomi},ModelPath={args.model}"
    for n in args.nodes:
        theirs = f"usi:{args.engine}@nodes={n},{ENGINE_OPTIONS}"
        t = time.perf_counter()
        r = run_match(ours, theirs, args.games, opening_plies=0, workers=args.workers, book=args.book)
        print(f"やねうら王 {n} 局面: " + r.summary(), flush=True)
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "model": args.model, "byoyomi": args.byoyomi,
                                "yaneuraou_nodes": n, "seconds": round(time.perf_counter() - t),
                                **r.to_dict()}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
