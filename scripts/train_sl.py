"""棋譜（hcpe）で教師あり学習する（フェーズ3）。

例:
  python scripts/train_sl.py                       # config.yaml の sl: の設定で学習
  python scripts/train_sl.py --resume              # 続きから（Ctrl+C で中断してもよい）
  python scripts/train_sl.py --set sl.epochs=1 --set sl.run_name=sl_test
  tensorboard --logdir runs                        # 損失・一致率のグラフ
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description="教師あり学習")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--resume", action="store_true", help="保存済みの状態から再開する")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き（例: sl.epochs=1）")
    args = ap.parse_args()

    from shogi_ai.az.config import load_config
    from shogi_ai.az.sl import SLTrainer

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config(args.config, args.set)
    os.chdir(ROOT)  # checkpoints/ や runs/ は常にプロジェクト直下に作る
    SLTrainer(cfg, args.resume).run()


if __name__ == "__main__":
    main()
