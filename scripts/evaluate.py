"""学習済みモデルを他の AI と対戦させて強さを測る（複数局を同時に進めてバッチ推論するので arena.py より速い）。

例:
  python scripts/evaluate.py checkpoints/sl10x192/best.pt --opponents ab:3 ab:4 --sims 400
  python scripts/evaluate.py checkpoints/rl10x192/best.pt --opponents az:checkpoints/sl10x192/best.pt
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from shogi_ai.az.config import load_config, to_dict  # noqa: E402
from shogi_ai.az.worker import init_worker, run_model_match  # noqa: E402


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """勝率の 95% 信頼区間（Wilson 法）。"""
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="学習済みモデルの強さを測る")
    ap.add_argument("model", help="モデルのパス（例: checkpoints/sl10x192/best.pt）")
    ap.add_argument("--opponents", nargs="+", default=["ab:4"])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--sims", type=int, default=400, help="1 手あたりの MCTS シミュレーション回数（az 同士なら両方）")
    ap.add_argument("--book", default=os.path.join(ROOT, "data", "openings16.txt"), help="序盤の定跡ファイル")
    ap.add_argument("--opening-plies", type=int, default=0, help="定跡を何手まで使うか（0 = 全部。定跡が無ければランダムな手数）")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--concurrent", type=int, default=64, help="1 ワーカーが同時に進める局数")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--gpu-duty", type=float, help="GPU を使う時間の割合の目安（省略時は config の gpu_duty）")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "evaluate.jsonl"), help="結果を追記するファイル")
    args = ap.parse_args()

    if not os.path.isfile(args.model):
        ap.error(f"モデルがありません: {args.model}")
    book = args.book if args.book and os.path.isfile(args.book) else None
    plies = args.opening_plies or (0 if book else 4)
    cfg = load_config(args.config)
    print(f"{args.model}  {args.sims}シミュレーション/手  序盤: {book or 'ランダム'}", flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker,
                             initargs=(cfg.device, 1, args.gpu_duty or getattr(cfg, "gpu_duty", 1.0))) as pool:
        for opp in args.opponents:
            t = time.perf_counter()
            r = run_model_match(pool, args.workers, args.model, opp, args.games, args.sims, plies,
                                to_dict(cfg.mcts), args.concurrent, args.seed, book)
            lo, hi = wilson(r.score_rate, r.games)
            reasons = ", ".join(f"{k} {v}" for k, v in r.reasons.most_common())
            print(f"  vs {opp}: {r.wins}勝 {r.draws}分 {r.losses}敗  勝率 {r.score_rate * 100:.1f}% "
                  f"(95%区間 {lo * 100:.0f}〜{hi * 100:.0f}%)  Elo差 {r.elo_diff:+.0f}  "
                  f"平均 {r.plies / r.games:.0f} 手  終局理由: {reasons}  [{time.perf_counter() - t:.0f}s]", flush=True)
            d = r.to_dict()
            rec = {"model": args.model, "simulations": args.sims, "opponent": opp, "book": book,
                   **{k: d[k] for k in ("games", "wins", "draws", "losses", "score_rate", "elo_diff", "avg_plies")},
                   "ci95": [round(lo, 3), round(hi, 3)], "seed": args.seed,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
