"""棋譜（hcpe）による教師あり学習。

損失 = 方策の交差エントロピー（実際に指された手）+ 価値の BCE（勝敗と評価値を混ぜた勝率）
学習率は最初に線形に上げ（warmup）、その後コサインで 0 近くまで下げる。

checkpoints/<run_name>/
  state.pt         再開用（モデル・オプティマイザ・ステップ数）
  step_XXXXXXX.pt  検証ごとのモデル
  best.pt          検証の方策損失が最も小さかったモデル（対戦や自己対局の出発点）
"""
from __future__ import annotations

import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import dumps
from .dataset import RandomBatches, fixed_batches, open_hcpe
from .network import ShogiNet, resolve_device, save_model


def keep_awake(on: bool) -> None:
    """学習中だけ Windows のスリープを抑止する（画面は消えてよい。終了すれば元に戻る）。"""
    if os.name == "nt":
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def low_priority() -> None:
    """このプロセスの優先度を「通常以下」にする（子プロセスにも引き継がれる）。PC の操作を学習より優先させる。"""
    if os.name == "nt":
        import ctypes

        BELOW_NORMAL_PRIORITY_CLASS = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)


def lr_at(step: int, total: int, peak: float, warmup: int, final_ratio: float = 0.01) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


class SLTrainer:
    def __init__(self, cfg, resume: bool = False):
        self.cfg = cfg
        s = cfg.sl
        self.device = resolve_device(cfg.device)
        self.dir = os.path.join(cfg.paths.checkpoint_dir, s.run_name)
        state_path = os.path.join(self.dir, "state.pt")
        if os.path.exists(state_path) and not resume:
            raise SystemExit(f"{self.dir} に学習途中のデータがあります。続きからなら --resume を、"
                             "新しく始めるなら --set sl.run_name=別名 を指定してください。")
        if resume and not os.path.exists(state_path):
            raise SystemExit(f"{state_path} が無いので再開できません（--resume を外してください）。")
        os.makedirs(self.dir, exist_ok=True)

        self.n_train = len(open_hcpe(s.train))
        self.total_steps = int(s.epochs * self.n_train / s.batch_size)
        self.model = ShogiNet(cfg.model.blocks, cfg.model.channels, cfg.model.fc).to(self.device)
        self.model = self.model.to(memory_format=torch.channels_last)
        self.opt = torch.optim.SGD(self.model.parameters(), lr=s.lr, momentum=0.9, nesterov=True,
                                   weight_decay=s.weight_decay)
        self.step = 0
        self.best_loss = float("inf")
        if resume:
            st = torch.load(state_path, map_location=self.device, weights_only=True)
            if st["arch"] != self.model.arch:
                raise SystemExit(f"モデル構成が保存時と違います: 保存={st['arch']} 設定={self.model.arch}")
            self.model.load_state_dict(st["model"])
            self.opt.load_state_dict(st["opt"])
            self.step, self.best_loss = st["step"], st["best_loss"]
            print(f"再開: step={self.step:,}/{self.total_steps:,}")

        from torch.utils.tensorboard import SummaryWriter

        self.tb = SummaryWriter(os.path.join(cfg.paths.log_dir, s.run_name), purge_step=self.step + 1)
        self.tb.add_text("config", "```\n" + dumps(cfg) + "\n```", self.step)

    def _save_state(self) -> None:
        path = os.path.join(self.dir, "state.pt")
        torch.save({"arch": self.model.arch, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "step": self.step, "best_loss": self.best_loss}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _forward(self, x, y, v):
        x = x.to(self.device, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
        y = y.to(self.device, non_blocking=True)
        v = v.to(self.device, non_blocking=True)
        amp = self.cfg.sl.amp and self.device.type == "cuda"
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            logits, vlogit = self.model(x)
        logits, vlogit = logits.float(), vlogit.float()
        lp = F.cross_entropy(logits, y)
        lv = F.binary_cross_entropy_with_logits(vlogit, v)
        return logits, vlogit, lp, lv

    @torch.no_grad()
    def evaluate(self, test) -> dict:
        self.model.eval()
        sums = np.zeros(5)
        n = n_decisive = 0
        for x, y, v, r in test:
            logits, vlogit, lp, lv = self._forward(x, y, v)
            b = len(y)
            sums[0] += lp.item() * b
            sums[1] += lv.item() * b
            sums[2] += (logits.argmax(1).cpu() == y).sum().item()
            dec = r != 0.5  # 勝敗のついた対局の局面で、勝ち負けの予想が当たったか
            sums[3] += ((torch.sigmoid(vlogit).cpu()[dec] > 0.5) == (r[dec] > 0.5)).sum().item()
            n += b
            n_decisive += dec.sum().item()
        self.model.train()
        return {"policy_loss": float(sums[0] / n), "value_loss": float(sums[1] / n),
                "policy_acc": float(sums[2] / n), "value_acc": float(sums[3] / max(1, n_decisive))}

    def run(self) -> None:
        s = self.cfg.sl
        print(f"device={self.device}  学習データ {self.n_train:,} 局面  {s.epochs} エポック = {self.total_steps:,} ステップ"
              f"  モデル {self.model.arch}  保存先={self.dir}", flush=True)
        test = fixed_batches(s.test, s.test_positions, s.batch_size, s.val_lambda)
        loader = torch.utils.data.DataLoader(
            RandomBatches(s.train, s.batch_size, self.total_steps - self.step, s.val_lambda, self.cfg.seed, self.step),
            batch_size=None, shuffle=False, num_workers=s.loader_workers, pin_memory=self.device.type == "cuda",
            prefetch_factor=4 if s.loader_workers else None, persistent_workers=False)
        keep_awake(True)
        self.model.train()
        t0 = time.perf_counter()
        last_t, last_step = t0, self.step
        acc = torch.zeros(2, device=self.device)
        try:
            for x, y, v, _ in loader:
                lr = lr_at(self.step, self.total_steps, s.lr, s.warmup_steps)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                _, _, lp, lv = self._forward(x, y, v)
                loss = lp + s.value_loss_weight * lv
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                self.step += 1
                acc += torch.stack([lp.detach(), lv.detach()])
                if self.step % s.log_interval == 0:
                    lp_m, lv_m = (acc / s.log_interval).tolist()
                    acc.zero_()
                    if not np.isfinite(lp_m + lv_m):
                        raise RuntimeError("損失が発散しました。学習率を下げて --resume してください。")
                    now = time.perf_counter()
                    speed = (self.step - last_step) * s.batch_size / (now - last_t)
                    last_t, last_step = now, self.step
                    self.tb.add_scalar("train/policy_loss", lp_m, self.step)
                    self.tb.add_scalar("train/value_loss", lv_m, self.step)
                    self.tb.add_scalar("train/lr", lr, self.step)
                    self.tb.add_scalar("train/positions_per_sec", speed, self.step)
                    eta = (self.total_steps - self.step) * s.batch_size / speed / 60
                    print(f"step {self.step:,}/{self.total_steps:,} 方策損失 {lp_m:.3f} 価値損失 {lv_m:.3f} "
                          f"lr {lr:.4f} {speed:,.0f}局面/s 残り約 {eta:.0f} 分", flush=True)
                if self.step % s.eval_interval == 0 or self.step == self.total_steps:
                    self._checkpoint(test)
        except KeyboardInterrupt:
            print("\n中断しました。最後の検証の時点から --resume で再開できます。", flush=True)
        finally:
            keep_awake(False)
            self.tb.close()
        print(f"所要時間 {(time.perf_counter() - t0) / 60:.0f} 分", flush=True)

    def _checkpoint(self, test) -> None:
        ev = self.evaluate(test)
        for k, val in ev.items():
            self.tb.add_scalar(f"test/{k}", val, self.step)
        path = os.path.join(self.dir, f"step_{self.step:07d}.pt")
        save_model(self.model, path, step=self.step, test=ev)
        mark = ""
        if ev["policy_loss"] < self.best_loss:
            self.best_loss = ev["policy_loss"]
            shutil.copyfile(path, os.path.join(self.dir, "best.pt"))
            mark = " → best.pt"
        self._save_state()
        print(f"[検証 step {self.step:,}] 方策損失 {ev['policy_loss']:.3f} 一致率 {ev['policy_acc'] * 100:.1f}% "
              f"価値損失 {ev['value_loss']:.3f} 勝敗正解率 {ev['value_acc'] * 100:.1f}%{mark}", flush=True)
        self.tb.flush()
