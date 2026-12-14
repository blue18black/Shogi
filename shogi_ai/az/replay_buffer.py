"""自己対局データのリプレイバッファ（リングバッファ）と学習バッチの作成。

1 局面 = hcp 32 バイト + 方策（上位 32 手の番号と割合）+ 勝敗 z + 根の勝率 q で約 200 バイト。
入力特徴量は取り出すときに hcp から作る。
"""
from __future__ import annotations

import numpy as np
import cshogi

from ..moves import N_ACTIONS
from .encode import N_PLANES, encode_board

K = 32  # 保存する方策の手数


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.hcp = np.zeros((capacity, 32), dtype=np.uint8)
        self.labels = np.zeros((capacity, K), dtype=np.int16)
        self.probs = np.zeros((capacity, K), dtype=np.float16)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.q = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.pos = 0  # 次に書き込む位置
        self.total_added = 0
        self._board = cshogi.Board()

    def __len__(self):
        return self.size

    def add(self, hcp, labels, probs, z, q) -> None:
        n = len(hcp)
        if n == 0:
            return
        self.total_added += n
        if n > self.capacity:  # 入り切らない分は古い方を捨てる
            hcp, labels, probs, z, q = (a[-self.capacity:] for a in (hcp, labels, probs, z, q))
            n = self.capacity
        idx = (self.pos + np.arange(n)) % self.capacity
        self.hcp[idx], self.labels[idx], self.probs[idx], self.z[idx], self.q[idx] = hcp, labels, probs, z, q
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int, rng: np.random.Generator, val_lambda: float):
        """ランダムに取り出し (入力 [B,119,9,9], 方策 [B,2187], 価値の教師 [B]) を返す。

        価値の教師 = λ × 勝敗 + (1 - λ) × 根の勝率。
        """
        idx = rng.integers(0, self.size, batch_size)
        planes = np.empty((batch_size, N_PLANES, 9, 9), dtype=np.float32)
        b = self._board
        for i, j in enumerate(idx):
            b.set_hcp(self.hcp[j])
            encode_board(b, planes[i])
        pi = np.zeros((batch_size, N_ACTIONS), dtype=np.float32)
        rows = np.repeat(np.arange(batch_size), K)
        np.add.at(pi, (rows, self.labels[idx].reshape(-1).astype(np.int64)),
                  self.probs[idx].reshape(-1).astype(np.float32))
        v = val_lambda * self.z[idx] + (1 - val_lambda) * self.q[idx]
        return planes, pi, v.astype(np.float32)

    # ---- 保存・読み込み（学習の再開用）
    def save(self, path: str) -> None:
        # 書き込み順に並べ直して保存（読み込み時に容量が変わっても新しい方から残る）
        order = (self.pos - self.size + np.arange(self.size)) % self.capacity
        np.savez(path, hcp=self.hcp[order], labels=self.labels[order], probs=self.probs[order],
                 z=self.z[order], q=self.q[order], total_added=self.total_added)

    def load(self, path: str) -> None:
        d = np.load(path)
        self.size = self.pos = 0
        self.add(d["hcp"], d["labels"], d["probs"], d["z"], d["q"])
        self.total_added = int(d["total_added"])
