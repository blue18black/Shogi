"""方策・価値を出す ResNet と、バッチ推論を行う Evaluator。

入力 [B, 119, 9, 9] → (方策ロジット [B, 2187], 価値ロジット [B])
  方策: 移動方向 27 チャネル × 81 マス。番号 = 方向 × 81 + マス（moves.py と同じ並び）
  価値: sigmoid で手番側の勝率 [0, 1] になる
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..moves import N_ACTIONS, N_DIRECTIONS
from .encode import N_PLANES


class ResBlock(nn.Module):
    """conv-bn-relu-conv-bn + スキップ接続。"""

    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class ShogiNet(nn.Module):
    def __init__(self, blocks: int = 10, channels: int = 128, fc: int = 256):
        super().__init__()
        self.arch = {"blocks": blocks, "channels": channels, "fc": fc}
        self.stem = nn.Sequential(nn.Conv2d(N_PLANES, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        # 方策ヘッド: 1x1 conv で方向ごとのチャネルにし、マスごとのバイアスを足す
        self.p_conv1 = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.p_conv2 = nn.Conv2d(channels, N_DIRECTIONS, 1, bias=False)
        self.p_bias = nn.Parameter(torch.zeros(N_ACTIONS))
        # 価値ヘッド
        self.v_conv = nn.Sequential(nn.Conv2d(channels, N_DIRECTIONS, 1, bias=False),
                                    nn.BatchNorm2d(N_DIRECTIONS), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(N_DIRECTIONS * 81, fc), nn.ReLU(), nn.Linear(fc, 1))

    def forward(self, x):
        h = self.body(self.stem(x))
        p = self.p_conv2(self.p_conv1(h)).flatten(1) + self.p_bias
        v = self.v_fc(self.v_conv(h).flatten(1)).squeeze(1)
        return p, v


def resolve_device(name: str = "auto") -> torch.device:
    """'auto' なら CUDA があれば GPU、無ければ CPU。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def save_model(model: ShogiNet, path: str, **extra) -> None:
    torch.save({"arch": model.arch, "model": model.state_dict(), **extra}, path)


def load_model(path: str, device="cpu") -> ShogiNet:
    # 検証結果などに numpy の数値が入っていても読めるよう、その型だけ許可する（任意のコードは実行されない）
    safe = [np._core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
    with torch.serialization.safe_globals(safe):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    model = ShogiNet(**ck["arch"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


class Evaluator:
    """入力特徴量の配列をまとめて推論し、方策ロジットと勝率を返す。

    GPU では CUDA Graph を使う（Windows はカーネル起動のオーバーヘッドが大きいため）。
    バッチサイズは BUCKETS のいずれかに切り上げ、サイズごとにグラフを 1 回だけ記録する。
    """

    BUCKETS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)

    def __init__(self, model: ShogiNet, device=None, cuda_graph: bool = True, amp: bool = True):
        self.device = torch.device(device) if device is not None else next(model.parameters()).device
        self.model = model.to(self.device).eval()
        self.use_graph = cuda_graph and self.device.type == "cuda"
        self.amp = amp and self.device.type == "cuda"  # bf16 自動混合精度
        self._graphs: dict[int, tuple] = {}
        self.n_evals = 0

    def _autocast(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def _capture(self, bucket: int):
        """バッチサイズ bucket 用の CUDA Graph を記録する。"""
        static_x = torch.zeros((bucket, N_PLANES, 9, 9), device=self.device)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.inference_mode(), self._autocast():
            for _ in range(3):  # ウォームアップ（cuDNN のアルゴリズム選択など）
                self.model(static_x)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph), self._autocast():
            out_p, out_v = self.model(static_x)
            out_p, out_v = out_p.float(), torch.sigmoid(out_v.float())
        self._graphs[bucket] = (graph, static_x, out_p, out_v)
        return self._graphs[bucket]

    @torch.inference_mode()
    def evaluate(self, planes: np.ndarray):
        """planes [B, 119, 9, 9] → (方策ロジット [B, 2187], 手番側の勝率 [B])。"""
        n = len(planes)
        self.n_evals += n
        if not self.use_graph:
            with self._autocast():
                p, v = self.model(torch.from_numpy(planes).to(self.device))
            return p.float().cpu().numpy(), torch.sigmoid(v.float()).cpu().numpy()
        if n > self.BUCKETS[-1]:  # 大きすぎるバッチは分割
            k = self.BUCKETS[-1]
            parts = [self.evaluate(planes[i:i + k]) for i in range(0, n, k)]
            self.n_evals -= n
            return np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
        bucket = next(b for b in self.BUCKETS if b >= n)
        graph, static_x, out_p, out_v = self._graphs.get(bucket) or self._capture(bucket)
        static_x[:n].copy_(torch.from_numpy(planes))
        graph.replay()
        return out_p[:n].cpu().numpy(), out_v[:n].cpu().numpy()
