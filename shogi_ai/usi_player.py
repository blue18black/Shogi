"""外部の USI エンジン（やねうら王など）を Player として使う。

プレイヤー指定: 'usi:<実行ファイルのパス>@<設定>'
  設定は「,」区切りの 名前=値。nodes / byoyomi / movetime は 1 手の考え方、それ以外は setoption で送る。
  例: usi:engines/yaneuraou/YaneuraOu.exe@nodes=100000,Threads=1,USI_Hash=256
      usi:engines/yaneuraou/YaneuraOu.exe@byoyomi=1000
"""
from __future__ import annotations

import os
import subprocess

from .players import Player

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIMIT_KEYS = ("nodes", "byoyomi", "movetime", "depth")


class UsiPlayer(Player):
    def __init__(self, path: str, options: dict[str, str] | None = None, name: str | None = None):
        self.path = path if os.path.isabs(path) else os.path.join(ROOT, path)
        opts = dict(options or {})
        self.limits = {k: opts.pop(k) for k in LIMIT_KEYS if k in opts}
        if not self.limits:
            self.limits = {"byoyomi": "1000"}
        self.options = opts
        self.name = name or os.path.splitext(os.path.basename(path))[0] + "(" + ",".join(
            f"{k}={v}" for k, v in self.limits.items()) + ")"
        self.proc: subprocess.Popen | None = None
        self.engine_name = ""
        self.last_info = ""  # 直前の手の最後の info 行（評価値・読み筋）

    # ---- エンジンの起動と通信
    def _send(self, line: str) -> None:
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, word: str) -> list[str]:
        """word で始まる行が来るまで読む（来た行も含めて返す）。"""
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.name}: エンジンが終了しました（{self.path}）")
            line = line.strip()
            lines.append(line)
            if line.split(" ", 1)[0] == word:
                return lines

    def start(self) -> None:
        if self.proc is not None:
            return
        # エンジンは自分のフォルダを基準に評価関数などを読むので、そこを作業フォルダにする
        self.proc = subprocess.Popen([self.path], cwd=os.path.dirname(self.path), stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                     encoding="utf-8", errors="replace", bufsize=1)
        self._send("usi")
        for line in self._read_until("usiok"):
            if line.startswith("id name "):
                self.engine_name = line[8:]
        for k, v in self.options.items():
            self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._read_until("readyok")

    def close(self) -> None:
        if self.proc is not None:
            try:
                self._send("quit")
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None

    def __del__(self):
        self.close()

    # ---- Player
    def reset(self, seed=None):
        self.start()
        self._send("usinewgame")

    def select_move(self, game):
        self.start()
        self._send(game.position_command())
        go = "go " + " ".join(f"{k} {v}" for k, v in self.limits.items())
        if "byoyomi" in self.limits:
            go = f"go btime 0 wtime 0 byoyomi {self.limits['byoyomi']}"
        self._send(go)
        lines = self._read_until("bestmove")
        infos = [ln for ln in lines if ln.startswith("info") and " pv " in ln]
        self.last_info = infos[-1] if infos else ""
        best = lines[-1].split()[1]
        if best == "resign":
            return 0
        if best == "win":  # 入玉宣言（Game が先に判定するので、普通はここに来ない）
            raise RuntimeError(f"{self.name} が入玉宣言しましたが、局面は宣言の条件を満たしていません")
        move = game.board.move_from_usi(best)
        if not move:
            raise ValueError(f"{self.name} の指し手を読めません: {best}")
        return move


def from_spec(arg: str) -> UsiPlayer:
    """'<パス>@名前=値,名前=値' から作る。"""
    path, sep, rest = arg.partition("@")
    opts = {}
    if sep:
        for item in rest.split(","):
            if "=" in item:
                k, v = item.split("=", 1)
                opts[k.strip()] = v.strip()
    return UsiPlayer(path, opts)
