"""ブラウザ版のルール・入力特徴量・指し手番号を検査するための正解データを cshogi で作る。

  ../.venv/Scripts/python tools/make_reference.py      （web/ で実行。test/reference.json を書く）

ランダムに指し進めた局面（駒打ち・成り・王手が多く出る）と、手で作った特殊な局面について、
合法手・方策番号・王手・1 手詰め・入玉宣言・入力特徴量（0 でない位置）を記録する。
"""
import json
import os
import random
import sys

import numpy as np
import cshogi
from cshogi.dlshogi import FEATURES1_NUM, FEATURES2_NUM, make_input_features, make_move_label

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

# 手で作った局面: 打ち歩詰め・入玉宣言・成り不成・詰み・千日手まわりで間違えやすいもの
SPECIAL = [
    "4k4/9/4P4/9/9/9/9/9/4K4 b G 1",            # 金打ちで詰み
    "7nk/9/7G1/9/9/9/9/9/4K4 b P 1",            # 打ち歩詰め（1二歩打は不可）
    "3gkg3/4s4/9/9/9/9/9/9/4K4 b P 1",          # 打ち歩ではない歩打ち
    "8k/9/8P/9/9/9/9/9/4K4 b RS 1",             # 3 手詰め
    "4K4/9/9/9/9/9/9/9/4k4 w - 1",              # 後手番
    "+R+B2K2+R+B/GGGSSSSNN/9/9/9/9/9/9/4k4 b GLPPPPPPPP 1",  # 入玉宣言できる（先手）
    "4K4/9/9/9/9/9/gggssssnn/9/+r+b2k2+r+b w GLPPPPPPPP 1",  # 入玉宣言できる（後手）
    "lnsgkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL b - 1",
    "ln1g1g1nl/1r1sk1sb1/p1pppp1pp/6p2/1p7/2P6/PPBPPPPPP/7R1/LNSGKGSNL b - 1",
    "l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1",
]


def record(b: cshogi.Board) -> dict:
    f1 = np.zeros((FEATURES1_NUM, 9, 9), np.float32)
    f2 = np.zeros((FEATURES2_NUM, 9, 9), np.float32)
    make_input_features(b, f1, f2)
    feat = np.concatenate([f1, f2]).reshape(-1)
    assert set(np.unique(feat)) <= {0.0, 1.0}
    moves = list(b.legal_moves)
    m1 = 0 if b.is_check() else b.mate_move_in_1ply()
    return {
        "sfen": b.sfen(),
        "legal": {cshogi.move_to_usi(m): make_move_label(m, b.turn) for m in moves},
        "check": bool(b.is_check()),
        "mate1": cshogi.move_to_usi(m1) if m1 else "",
        "nyugyoku": bool(b.is_nyugyoku()),
        "features": np.flatnonzero(feat).tolist(),
    }


def main():
    rng = random.Random(20261231)
    out = [record(cshogi.Board(s)) for s in SPECIAL]
    while len(out) < 300:
        b = cshogi.Board()
        for ply in range(rng.randint(10, 160)):
            moves = list(b.legal_moves)
            if not moves:
                break
            # 駒を取る手・成る手を少し優先して、持ち駒と成り駒の多い局面を作る
            caps = [m for m in moves if cshogi.move_is_promotion(m) or b.piece(cshogi.move_to(m))]
            b.push(rng.choice(caps if caps and rng.random() < 0.4 else moves))
            if ply > 6 and rng.random() < 0.12:
                out.append(record(b))
    path = os.path.join(ROOT, "web", "test", "reference.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"{len(out)} 局面 → {path}  ({os.path.getsize(path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
