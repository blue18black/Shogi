"""自己対局による強化学習を実行する（フェーズ4）。教師あり学習のモデル（config.yaml の init_model）から始める。

例:
  python scripts/train.py                          # config.yaml で新規に学習開始
  python scripts/train.py --resume                 # 続きから（Ctrl+C で中断してもよい）
  python scripts/train.py --resume --light         # GPU の負荷を抑える（使用率 約55%・消費電力 約3/4。半分ほどの速さ）
  python scripts/train.py --set run_name=test --set mcts.simulations=100
  tensorboard --logdir runs                        # 学習の様子をブラウザで見る
"""
import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description="自己対局による強化学習")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--resume", action="store_true", help="保存済みの状態から再開する")
    ap.add_argument("--light", action="store_true", help="軽量モード（ワーカー数を減らし推論の合間に休んで、GPU の負荷と発熱を抑える）")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="設定の上書き（例: mcts.simulations=100）")
    args = ap.parse_args()

    from shogi_ai.az.config import load_config
    from shogi_ai.az.sl import low_priority
    from shogi_ai.az.trainer import Trainer

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    light = ["selfplay.workers=2", "gpu_duty=0.6"] if args.light else []
    cfg = load_config(args.config, light + args.set)
    low_priority()  # PC の操作を優先（自己対局のワーカーにも引き継がれる）
    from shogi_ai.power import disable_power_throttling

    disable_power_throttling()  # ウィンドウなしで裏で動かしても、省電力のコアに回されないように
    os.chdir(ROOT)  # checkpoints/ や runs/ は常にプロジェクト直下に作る
    Trainer(cfg, args.resume).run()


if __name__ == "__main__":
    main()
