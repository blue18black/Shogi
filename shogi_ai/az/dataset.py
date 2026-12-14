"""hcpe ファイルから学習用のバッチを作る（torch の DataLoader のワーカーで並列に作る）。

- ファイルは np.memmap で開く（数 GB でもメモリに全部は読まない。ワーカーごとに開き直す）
- バッチ i の局面は (seed, i) で決まる乱数で選ぶ（重複あり）。途中から再開しても同じ並びになる
- 入力特徴量は 0/1 だけなので uint8 で受け渡し、GPU 上で float にする（転送量 1/4）
"""
from __future__ import annotations

import numpy as np
import torch
import cshogi
from cshogi import HuffmanCodedPosAndEval

from .encode import N_PLANES, decode_hcpe, value_target


def open_hcpe(path: str) -> np.ndarray:
    return np.memmap(path, dtype=HuffmanCodedPosAndEval, mode="r")


def make_batch(hcpe: np.ndarray, val_lambda: float, board: cshogi.Board | None = None):
    """hcpe の配列 → (入力 uint8 [B,119,9,9], 方策の番号 [B], 価値の教師 [B], 結果 [B])。"""
    n = len(hcpe)
    planes = np.empty((n, N_PLANES, 9, 9), dtype=np.float32)
    labels = np.empty(n, dtype=np.int64)
    results = np.empty(n, dtype=np.float32)
    evals = np.empty(n, dtype=np.float32)
    decode_hcpe(hcpe, planes, labels, results, evals, board)
    return planes.astype(np.uint8), labels, value_target(results, evals, val_lambda), results


class RandomBatches(torch.utils.data.Dataset):
    """index i → 学習ステップ start_step + i のバッチ。"""

    def __init__(self, path: str, batch_size: int, n_batches: int, val_lambda: float, seed: int, start_step: int = 0):
        self.path = path
        self.batch_size = batch_size
        self.n_batches = n_batches
        self.val_lambda = val_lambda
        self.seed = seed
        self.start_step = start_step
        self.n = len(open_hcpe(path))
        self._data = None
        self._board = None

    def __len__(self):
        return self.n_batches

    def __getitem__(self, i):
        if self._data is None:  # ワーカープロセスの中で開く
            self._data = open_hcpe(self.path)
            self._board = cshogi.Board()
        rng = np.random.default_rng([self.seed, self.start_step + i])
        idx = np.sort(rng.integers(0, self.n, self.batch_size))  # 並べるとディスクの読み込みが速い
        x, y, v, r = make_batch(self._data[idx], self.val_lambda, self._board)
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(v), torch.from_numpy(r)


def fixed_batches(path: str, n_positions: int, batch_size: int, val_lambda: float, seed: int = 12345):
    """検証用: ファイルから決まった n_positions 局面を選び、バッチのリストにする（メモリに保持）。"""
    data = open_hcpe(path)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(data), min(n_positions, len(data)), replace=False))
    board = cshogi.Board()
    out = []
    for i in range(0, len(idx), batch_size):
        x, y, v, r = make_batch(data[idx[i:i + batch_size]], val_lambda, board)
        out.append((torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(v), torch.from_numpy(r)))
    return out
