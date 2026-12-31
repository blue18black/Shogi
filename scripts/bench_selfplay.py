"""自己対局の速度計測（config.yaml の selfplay.workers / concurrent_games を決めるため）。

例: python scripts/bench_selfplay.py 4x64 6x128 8x128      # <ワーカー数>x<同時対局数>
    python scripts/bench_selfplay.py 6x128 --model checkpoints/sl10x192/best.pt --games 2
    python scripts/bench_selfplay.py 4x128 6x128 8x128 --model checkpoints/sl10x192/best.pt --sims 32  # 速度の比較だけ
"""
import argparse
import multiprocessing as mp
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from shogi_ai.az.config import load_config, to_dict  # noqa: E402
from shogi_ai.az.network import ShogiNet, save_model  # noqa: E402
from shogi_ai.az.worker import init_worker, selfplay_task  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--model", help="使うモデル（省略時はランダムな重みの同じ大きさのモデル）")
    ap.add_argument("--games", type=float, default=1.0, help="同時対局数の何倍の局数を指すか")
    ap.add_argument("--sims", type=int, help="1 手のシミュレーション数（省略時は config の値。評価/s の比較だけなら少なくてよい）")
    args = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, "config.yaml"))
    sp = to_dict(cfg.selfplay)
    mcts = dict(to_dict(cfg.mcts), **({"simulations": args.sims} if args.sims else {}))
    with tempfile.TemporaryDirectory() as d:
        path = args.model
        if not path:
            path = os.path.join(d, "m.pt")
            save_model(ShogiNet(cfg.model.blocks, cfg.model.channels, cfg.model.fc), path)
        for spec in args.specs or [f"{cfg.selfplay.workers}x{cfg.selfplay.concurrent_games}"]:
            w, c = map(int, spec.split("x"))
            s = dict(sp, concurrent_games=c)
            with ProcessPoolExecutor(w, mp_context=mp.get_context("spawn"),
                                     initializer=init_worker, initargs=(cfg.device,)) as pool:
                warm = dict(to_dict(cfg.mcts), simulations=8)
                list(pool.map(selfplay_task, [(path, warm, dict(s, concurrent_games=4), 4, i) for i in range(w)]))
                t = time.perf_counter()
                n = max(1, int(c * args.games))
                fs = [pool.submit(selfplay_task, (path, mcts, s, n, 100 + i)) for i in range(w)]
                st = [f.result()[5] for f in fs]
                dt = time.perf_counter() - t
                try:
                    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip()
                except OSError:
                    mem = "-"
            g = sum(x["games"] for x in st)
            plies = sum(x["plies"] for x in st)
            print(f"workers={w:2d} concurrent={c:3d}: {g / dt * 3600:6.0f} 局/時  {plies / dt * 3600:8,.0f} 局面/時  "
                  f"{sum(x['evals'] for x in st) / dt:7,.0f} 評価/s  平均 {plies / max(1, g):.0f} 手  (GPU メモリ {mem})",
                  flush=True)


if __name__ == "__main__":
    main()
