"""NN の入力（dlshogi と同じ特徴量）と、学習の教師（方策の番号・価値）を作る。

入力 [119, 9, 9]（手番側から見た向き。後手番は盤を 180 度回す）
  0..61   盤上の駒の位置・利き・利きの数（cshogi の C++ 実装 features1）
  62..118 持ち駒の枚数・王手されているか（features2、9x9 全体に同じ値）
価値は「手番側の勝率」[0, 1]。教師は 勝敗 と 棋譜の評価値から換算した勝率 を混ぜる（dlshogi 方式）。
"""
from __future__ import annotations

import numpy as np
import cshogi
from cshogi import BLACK
from cshogi.dlshogi import FEATURES1_NUM, FEATURES2_NUM, make_input_features, make_move_label

N_PLANES = FEATURES1_NUM + FEATURES2_NUM  # 62 + 57 = 119
EVAL_SCALE = 756.0864962951762  # 評価値 → 勝率 の換算（Ponanza 定数、dlshogi と同じ）


def encode_board(board: cshogi.Board, out: np.ndarray) -> None:
    """out [119, 9, 9] float32 に入力特徴量を書き込む。"""
    out.fill(0.0)
    make_input_features(board, out[:FEATURES1_NUM], out[FEATURES1_NUM:])


def eval_to_winrate(ev):
    return 1.0 / (1.0 + np.exp(-np.asarray(ev, dtype=np.float32) / EVAL_SCALE))


def decode_hcpe(hcpe: np.ndarray, planes: np.ndarray, labels: np.ndarray, results: np.ndarray,
                evals: np.ndarray, board: cshogi.Board | None = None) -> None:
    """hcpe の配列を、入力・方策の番号・結果（手番側視点 1/0.5/0）・評価値（手番側視点）に変換する。"""
    board = board or cshogi.Board()
    for i, rec in enumerate(hcpe):
        board.set_hcp(rec["hcp"])
        encode_board(board, planes[i])
        move = board.move_from_move16(int(rec["bestMove16"]) & 0xFFFF)
        turn = board.turn
        labels[i] = make_move_label(move, turn)
        r = int(rec["gameResult"])
        results[i] = 0.5 if r == 0 else (1.0 if (r == 1) == (turn == BLACK) else 0.0)
        evals[i] = rec["eval"]


def value_target(results: np.ndarray, evals: np.ndarray, val_lambda: float) -> np.ndarray:
    """価値の教師 = λ × 結果 + (1 - λ) × 評価値の勝率。評価値が無い（0）局面は結果だけを使う。"""
    t = val_lambda * results + (1 - val_lambda) * eval_to_winrate(evals)
    return np.where(evals == 0, results, t).astype(np.float32)
