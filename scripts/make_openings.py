"""floodgate の強い対局の序盤手順を集めて、対局の開始局面用の定跡ファイルを作る。

例: python scripts/make_openings.py data/floodgate/wdoor2025.7z --plies 16 --out data/openings16.txt

1 行に 1 手順（USI 表記、空白区切り）。重複は除く。平手から始まり、両者レーティング 3500 以上、
--plies 手より長い対局だけを使う。評価対局・自己対局の序盤に使う（ランダムな序盤より実戦的）。
"""
import argparse
import os
import sys

from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cshogi  # noqa: E402

from shogi_ai.kifu import iter_7z_texts  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--plies", type=int, default=16)
    ap.add_argument("--min-rating", type=float, default=3500.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seen = set()
    lines = []
    for path in args.archives:
        for _, text in tqdm(iter_7z_texts(path), desc=os.path.basename(path), unit="局", ncols=100):
            p = cshogi.Parser()
            try:
                p.parse_csa_str(text)
            except Exception:
                continue
            if (p.sfen != cshogi.STARTING_SFEN or len(p.moves) <= args.plies + 30
                    or len(p.ratings) < 2 or min(p.ratings) < args.min_rating):
                continue
            seq = " ".join(cshogi.move_to_usi(m) for m in p.moves[:args.plies])
            if seq not in seen:
                seen.add(seq)
                lines.append(seq)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{args.out}: {len(lines):,} 手順")


if __name__ == "__main__":
    main()
