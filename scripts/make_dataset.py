"""floodgate のアーカイブ（7z）から学習データ（hcpe）を作る。

例:
  python scripts/make_dataset.py data/floodgate/wdoor2025.7z --out data/hcpe/fg2025.hcpe
  python scripts/make_dataset.py data/floodgate/wdoor2026.7z --out data/hcpe/fg2026.hcpe \
      --test-prefix 2026/11 2026/12 --test-out data/hcpe/test.hcpe

条件（両者のレーティング・手数・終局理由）に合う対局の全局面を書き出す。
--test-prefix に当たる対局（書庫内のパスの先頭が一致）は --test-out へ分ける（検証用）。
"""
import argparse
import os
import sys
import time

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from shogi_ai.kifu import ConvertStats, KifuFilter, csa_to_hcpe, iter_7z_texts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+", help="floodgate の wdoorYYYY.7z")
    ap.add_argument("--out", required=True, help="出力する .hcpe ファイル")
    ap.add_argument("--min-rating", type=float, default=3500.0)
    ap.add_argument("--min-moves", type=int, default=50)
    ap.add_argument("--test-prefix", nargs="*", default=[], help="検証用に分ける対局のパスの先頭（例: 2026/12）")
    ap.add_argument("--test-out", help="検証用の .hcpe ファイル")
    ap.add_argument("--max-games", type=int, default=0, help="読む対局数の上限（試験用、0 = 全部）")
    args = ap.parse_args()

    flt = KifuFilter(min_rating=args.min_rating, min_moves=args.min_moves)
    stats = ConvertStats()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t = time.perf_counter()
    if args.test_prefix and not args.test_out:
        ap.error("--test-prefix には --test-out も指定すること")
    test_stats = ConvertStats()
    test_f = open(args.test_out + ".part", "wb") if args.test_out else None
    with open(args.out + ".part", "wb") as f:
        for path in args.archives:
            bar = tqdm(desc=os.path.basename(path), unit="局", ncols=100)
            for name, text in iter_7z_texts(path):
                is_test = any(name.startswith(p) for p in args.test_prefix)
                hcpe = csa_to_hcpe(text, flt, test_stats if is_test else stats)
                if hcpe is not None:
                    hcpe.tofile(test_f if is_test else f)
                bar.update(1)
                if bar.n % 1000 == 0:
                    bar.set_postfix_str(f"使用 {stats.used:,} 局 / {stats.positions:,} 局面")
                if args.max_games and bar.n >= args.max_games:
                    break
            bar.close()
            if args.max_games and bar.n >= args.max_games:
                break
    os.replace(args.out + ".part", args.out)
    if test_f:
        test_f.close()
        os.replace(args.test_out + ".part", args.test_out)
        print("検証用:", test_stats.summary())
    print(stats.summary())
    print("終局理由:", dict(stats.endgames.most_common()))
    print("低い方のレーティングの分布:", dict(sorted(stats.rating_hist.items())))
    print(f"{args.out}: {os.path.getsize(args.out) / 1e6:.0f} MB, {time.perf_counter() - t:.0f}s")


if __name__ == "__main__":
    main()
