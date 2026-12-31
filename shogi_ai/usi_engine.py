"""USI エンジン（将棋所・ShogiHome などの将棋アプリや、他のソフトとの対局用）。

標準入力から USI の命令を読み、標準出力に答える。探索は学習済みモデル + MCTS。
  1. 入玉宣言できるなら宣言する（bestmove win）
  2. df-pn で詰みを探し、詰むならその手を指す
  3. 持ち時間から考える時間を決めて MCTS で読む（前の手の探索木を使い回す）

探索は 1 本の作業用スレッドで行い、メインスレッドは命令を読み続ける（stop にすぐ応じるため）。
GPU の CUDA Graph を同じスレッドで記録・再生するよう、モデルの読み込みも作業用スレッドで行う。
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time

import cshogi
import numpy as np

from .board import DEFAULT_MAX_PLIES
from .mate import MateSearcher

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "checkpoints", "rl10x192", "best.pt")
ENGINE_NAME = "ShogiAZ"

# 勝率 → 評価値（cp）の換算の係数（勝率 76% ≒ +700 点くらい。Ponanza 以来よく使われる 600）
CP_COEF = 600.0
MATE_NODES_PER_MS = 200  # df-pn がこの PC で 1 ミリ秒に調べる局面数のおおよそ

# (型, 既定値, 最小, 最大) / combo は (型, 既定値, 選択肢)
OPTIONS = {
    "ModelPath": ("filename", DEFAULT_MODEL),
    "Device": ("combo", "auto", ("auto", "cuda", "cpu")),
    "BatchSize": ("spin", 16, 1, 256),  # 1 回にまとめて推論する葉の数
    "NetworkDelay": ("spin", 300, 0, 10000),  # 通信や表示の遅れに備えて、持ち時間から引いておく [ms]
    "MinThinkTime": ("spin", 100, 0, 60000),  # 最低限考える時間 [ms]
    "MateNodes": ("spin", 200000, 0, 100000000),  # 探索の前の詰み探索で調べる局面数の上限（0 なら探さない）
    "LeafMatePly": ("spin", 5, 1, 7),  # MCTS の葉で調べる詰みの手数（1, 3, 5, 7）
    "ResignRate": ("spin", 1, 0, 50),  # 勝率がこの % 未満なら投了（0 なら投了しない）
    "MaxPlies": ("spin", DEFAULT_MAX_PLIES, 0, 10000),  # この手数で引き分けとして読む（0 なら制限なし）
}


def winrate_to_cp(value: float) -> int:
    """手番視点の価値（-1..1）を評価値（cp）に換算する。"""
    p = min(max((value + 1.0) / 2.0, 1e-6), 1 - 1e-6)
    return int(round(-CP_COEF * math.log(1.0 / p - 1.0)))


def think_time_ms(limits: dict, turn: int, ply: int, delay: int, minimum: int) -> float | None:
    """go の引数から、この手に使う時間 [ms] を決める。時間の制限が無ければ None（infinite や nodes 指定）。

    持ち時間の 1/30 + 加算時間 + 秒読みを目安にし、使ってよい上限（持ち時間 + 秒読み - 遅れの分）は超えない。
    """
    if "movetime" in limits:
        return max(1.0, limits["movetime"] - delay)
    keys = ("btime", "wtime", "byoyomi", "binc", "winc")
    if not any(k in limits for k in keys):
        return None
    black = turn == cshogi.BLACK
    left = limits.get("btime" if black else "wtime", 0)
    inc = limits.get("binc" if black else "winc", 0)
    byo = limits.get("byoyomi", 0)
    # 序盤は定跡のように速く、中盤に多めに使う（残り手数の見込みを手数で減らす）
    moves_left = max(20, 40 - ply // 8)
    t = left / moves_left + inc + byo
    hard = left + byo - delay  # これを超えると時間切れ
    t = min(t, hard)
    if byo:
        t = max(t, byo - delay)  # 秒読みの分は使い切ってよい
    return max(float(minimum if hard > minimum else 1), t)


class UsiEngine:
    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.opts = {k: v[1] for k, v in OPTIONS.items()}
        self.evaluator = None
        self.loaded_key = None  # 読み込み済みのモデル（パスとデバイス）
        self.mate = MateSearcher()
        self.board = cshogi.Board()
        self.start_sfen = cshogi.STARTING_SFEN
        self.moves: list[int] = []
        self.start_ply = 0  # 開始局面の手数（sfen の手数 - 1）
        self.tree = None  # 前の探索の木（次の局面で使い回す）
        self.tree_key = None  # (開始局面, 根までの指し手)
        self.stop_event = threading.Event()
        self.ponderhit = threading.Event()
        self.jobs: queue.Queue = queue.Queue()
        self.searching = threading.Event()
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()
        self.lock = threading.Lock()

    # ------------------------------------------------------------ 出力
    def send(self, line: str) -> None:
        with self.lock:
            self.out.write(line + "\n")
            self.out.flush()

    # ------------------------------------------------------------ 命令の処理
    def handle(self, line: str) -> bool:
        """1 行の命令を処理する。quit なら False。"""
        tokens = line.strip().split()
        if not tokens:
            return True
        cmd, args = tokens[0], tokens[1:]
        if cmd == "usi":
            name = os.path.splitext(os.path.basename(str(self.opts["ModelPath"])))[0]
            self.send(f"id name {ENGINE_NAME} {name}")
            self.send("id author Shogi project")
            for k, spec in OPTIONS.items():
                kind = spec[0]
                if kind == "spin":
                    self.send(f"option name {k} type spin default {spec[1]} min {spec[2]} max {spec[3]}")
                elif kind == "combo":
                    self.send(f"option name {k} type combo default {spec[1]} " + " ".join(f"var {v}" for v in spec[2]))
                else:
                    self.send(f"option name {k} type {kind} default {spec[1]}")
            self.send("usiok")
        elif cmd == "setoption":
            self._setoption(args)
        elif cmd == "isready":
            self._wait_idle()
            done = threading.Event()
            self.jobs.put(("ready", done))
            done.wait()
            self.send("readyok")
        elif cmd == "usinewgame":
            self.tree = self.tree_key = None
        elif cmd == "position":
            self._wait_idle()
            self._position(args)
        elif cmd == "go":
            self._wait_idle()
            self.stop_event.clear()
            self.ponderhit.clear()
            self.searching.set()
            self.jobs.put(("go", self._parse_go(args)))
        elif cmd == "stop":
            self.stop_event.set()
            self.mate.stop()
            self._wait_idle()
        elif cmd == "ponderhit":
            self.ponderhit.set()
        elif cmd == "gameover":
            self.stop_event.set()
            self._wait_idle()
            self.tree = self.tree_key = None
        elif cmd == "quit":
            self.stop_event.set()
            self.mate.stop()
            self._wait_idle()
            return False
        return True

    def _wait_idle(self) -> None:
        """探索中なら終わるまで待つ（GUI が stop を送らずに次の命令を送ってきた場合も壊れないように）。"""
        while self.searching.is_set():
            time.sleep(0.001)

    def _setoption(self, args: list[str]) -> None:
        # setoption name <名前> [value <値>]（名前・値に空白が入ることもある）
        if "name" not in args:
            return
        i = args.index("name")
        j = args.index("value") if "value" in args else len(args)
        name = " ".join(args[i + 1:j])
        value = " ".join(args[j + 1:])
        if name not in OPTIONS:
            return  # USI_Hash・USI_Ponder など、使わないものは無視する
        if OPTIONS[name][0] == "spin":
            try:
                self.opts[name] = int(value)
            except ValueError:
                pass
        else:
            self.opts[name] = value

    def _position(self, args: list[str]) -> None:
        if not args:
            return
        if args[0] == "startpos":
            sfen, rest = cshogi.STARTING_SFEN, args[1:]
        elif args[0] == "sfen":
            sfen, rest = " ".join(args[1:5]), args[5:]
        else:
            return
        board = cshogi.Board(sfen)
        moves = []
        if rest and rest[0] == "moves":
            for u in rest[1:]:
                m = board.move_from_usi(u)
                board.push(m)
                moves.append(m)
        fields = sfen.split()
        self.start_ply = int(fields[3]) - 1 if len(fields) > 3 and fields[3].isdigit() else 0
        self.board, self.start_sfen, self.moves = board, sfen, moves

    @staticmethod
    def _parse_go(args: list[str]) -> dict:
        limits: dict = {}
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("btime", "wtime", "byoyomi", "binc", "winc", "movetime", "nodes") and i + 1 < len(args):
                limits[a] = int(args[i + 1])
                i += 2
            elif a == "mate":
                limits["mate"] = args[i + 1] if i + 1 < len(args) else "infinite"
                i += 2
            else:  # infinite, ponder
                limits[a] = True
                i += 1
        return limits

    # ------------------------------------------------------------ 作業用スレッド
    def _work(self) -> None:
        while True:
            kind, arg = self.jobs.get()
            try:
                if kind == "ready":
                    self._load()
                    arg.set()
                elif kind == "go":
                    self._go(arg)
            except Exception as e:  # エンジンが黙って止まらないよう、理由を表示して投了する
                self.send(f"info string error: {e!r}")
                if kind == "go":
                    self.send("bestmove resign")
                else:
                    arg.set()
            finally:
                if kind == "go":
                    self.searching.clear()

    def _load(self) -> None:
        """モデルを読み込み、1 回推論して準備しておく（初回の CUDA Graph の記録やコンパイルを済ませる）。"""
        from .az.encode import N_PLANES, encode_board
        from .az.mcts import search
        from .az.network import Evaluator, load_model, resolve_device

        self.mate.set_max_nodes(int(self.opts["MateNodes"]))
        key = (str(self.opts["ModelPath"]), str(self.opts["Device"]))
        if self.loaded_key != key:
            path = key[0]
            if not os.path.isabs(path):
                path = os.path.join(ROOT, path)
            self.evaluator = Evaluator(load_model(path, resolve_device(key[1])))
            self.loaded_key = key
            self.tree = self.tree_key = None
        batch = int(self.opts["BatchSize"])
        planes = np.zeros((batch, N_PLANES, 9, 9), dtype=np.float32)
        encode_board(cshogi.Board(), planes[0])
        for n in sorted({1, batch}):
            self.evaluator.evaluate(planes[:n])
        search(self.evaluator, cshogi.Board(), batch * 2, batch)  # numba の関数を準備する

    def _mcts_kw(self) -> dict:
        ply = int(self.opts["LeafMatePly"])
        max_plies = int(self.opts["MaxPlies"]) or 10 ** 9
        return {"max_plies": max_plies, "leaf_mate_ply": ply if ply % 2 else ply - 1}

    def _get_tree(self):
        """今の局面を根とする探索木。前の探索の続きの局面なら、その木の部分木を使い回す。"""
        from .az.mcts import MCTS

        key = (self.start_sfen, tuple(self.moves))
        old = self.tree_key
        if (self.tree is not None and old[0] == key[0] and len(old[1]) <= len(key[1])
                and key[1][:len(old[1])] == old[1]):
            for m in key[1][len(old[1]):]:
                self.tree.advance(m)
        else:
            self.tree = MCTS(self.board, ply=self.start_ply + len(self.moves), **self._mcts_kw())
        self.tree_key = key
        return self.tree

    def _go(self, limits: dict) -> None:
        if self.evaluator is None:
            self._load()
        if "mate" in limits:
            self._go_mate(limits)
            return
        board = self.board
        infinite = bool(limits.get("infinite") or limits.get("ponder"))
        legal = list(board.legal_moves)
        if not legal:
            self._bestmove("resign", infinite)
            return
        if board.is_nyugyoku():
            self._bestmove("win", infinite)
            return
        # 1. 詰み探索。cshogi の df-pn は途中で止められない（探索中は他のスレッドも止まる）ので、
        #    調べる局面数で時間を抑える: 1 秒に約 20 万局面なので、考える時間の 1 割に収まる数にする
        t0 = time.perf_counter()
        budget = None if infinite else think_time_ms(
            limits, board.turn, self.start_ply + len(self.moves),
            int(self.opts["NetworkDelay"]), int(self.opts["MinThinkTime"]))
        cap = int(self.opts["MateNodes"])
        self.mate.set_max_nodes(cap if budget is None else min(cap, max(2000, int(budget * MATE_NODES_PER_MS * 0.1))))
        pv = self.mate.find(board)
        if pv:
            ms = int((time.perf_counter() - t0) * 1000)
            self.send(f"info depth {len(pv)} nodes {self.mate.searched_nodes} time {ms} score mate {len(pv)} pv "
                      + " ".join(cshogi.move_to_usi(m) for m in pv))
            self._bestmove(cshogi.move_to_usi(pv[0]), infinite)
            return
        if len(legal) == 1 and not infinite:
            self._bestmove(cshogi.move_to_usi(legal[0]), False)
            return
        # 2. MCTS
        tree = self._get_tree()
        if tree.root.terminal is not None:  # 葉の詰み判定で見つかった詰み（MateNodes=0 のとき）
            ply = tree.leaf_mate_ply
            m = board.mate_move(ply) if ply >= 3 else board.mate_move_in_1ply()
            self._bestmove(cshogi.move_to_usi(m) if m else "resign", infinite)
            return
        move, value = self._search(tree, limits, infinite, t0)
        rate = int(self.opts["ResignRate"])
        if rate and (value + 1.0) / 2.0 < rate / 100.0:
            self._bestmove("resign", infinite)
        else:
            self._bestmove(cshogi.move_to_usi(move), infinite)

    def _search(self, tree, limits: dict, infinite: bool, t0: float):
        """時間・局面数の制限まで MCTS を回し、(指す手, 手番視点の価値) を返す。"""
        from .az.encode import N_PLANES
        from .az.mcts import simulate_batch

        batch = int(self.opts["BatchSize"])
        planes = np.zeros((batch, N_PLANES, 9, 9), dtype=np.float32)
        budget = None if infinite else think_time_ms(
            limits, self.board.turn, self.start_ply + len(self.moves),
            int(self.opts["NetworkDelay"]), int(self.opts["MinThinkTime"]))
        max_nodes = limits.get("nodes")
        if budget is None and max_nodes is None and not infinite:
            max_nodes = 800  # 時間も局面数も指定が無い go
        black = self.board.turn == cshogi.BLACK
        # 早めに指して得をするのは、持ち時間か加算が残っているときだけ（秒読みは貯められない）
        can_save = limits.get("btime" if black else "wtime", 0) > 0 or limits.get("binc" if black else "winc", 0) > 0
        start_visits = tree.root.visits
        next_info = 1.0
        while True:
            n = batch if max_nodes is None else min(batch, max_nodes - (tree.root.visits - start_visits))
            if n > 0:
                simulate_batch(tree, self.evaluator, planes, n)
            done = tree.root.visits - start_visits
            elapsed = time.perf_counter() - t0
            if self.stop_event.is_set():
                break
            if infinite and self.ponderhit.is_set():  # 先読み中に相手が予想どおり指した → 普通の探索に切り替え
                infinite = False
                budget = think_time_ms(limits, self.board.turn, self.start_ply + len(self.moves),
                                       int(self.opts["NetworkDelay"]), int(self.opts["MinThinkTime"]))
                t0 = time.perf_counter()
                elapsed = 0.0
            if elapsed >= next_info:
                self._info(tree, done, elapsed)
                next_info = elapsed + 1.0
            if not infinite:
                if max_nodes is not None and done >= max_nodes:
                    break
                if budget is not None:
                    if elapsed * 1000 >= budget:
                        break
                    if can_save and self._decided(tree, done, elapsed, budget):
                        break
            elif max_nodes is not None and done >= max_nodes:
                self.stop_event.wait()  # infinite では stop が来るまで bestmove を返さない
                break
            if n <= 0 and not infinite:
                break
        self._info(tree, tree.root.visits - start_visits, time.perf_counter() - t0)
        return tree.choose_move(), tree.root_value()

    @staticmethod
    def _decided(tree, done: int, elapsed: float, budget_ms: float) -> bool:
        """残りの時間で最善手が入れ替わる見込みが無ければ True（早めに指して時間を節約する）。"""
        if elapsed * 1000 < budget_ms * 0.2 or done < 100:
            return False
        N = tree.root.N
        if N is None or len(N) < 2:
            return True
        top2 = np.partition(N, -2)[-2:]
        nps = done / max(elapsed, 1e-3)
        remaining = nps * (budget_ms / 1000 - elapsed)
        return top2[1] - top2[0] > remaining

    def _info(self, tree, done: int, elapsed: float) -> None:
        pv = tree.pv(20)
        if not pv:
            return
        nps = int(done / max(elapsed, 1e-3))
        self.send(f"info depth {len(pv)} nodes {tree.root.visits} nps {nps} time {int(elapsed * 1000)} "
                  f"score cp {winrate_to_cp(tree.root_value())} pv " + " ".join(cshogi.move_to_usi(m) for m in pv))

    def _bestmove(self, move: str, infinite: bool) -> None:
        if infinite:  # ponder / infinite の間は stop か ponderhit まで待つ
            while not (self.stop_event.is_set() or self.ponderhit.is_set()):
                self.stop_event.wait(0.01)
        self.send(f"bestmove {move}")

    def _go_mate(self, limits: dict) -> None:
        """go mate: 詰将棋を解く（将棋アプリの「詰み探索」から使う）。"""
        t = limits["mate"]
        nodes = 10 ** 8 if t == "infinite" else max(10 ** 6, int(t) * 2000)
        searcher = MateSearcher(max_nodes=nodes, max_depth=255)
        finished = threading.Event()

        def watch():  # stop が来たら詰み探索を打ち切る
            while not finished.is_set():
                if self.stop_event.wait(0.05):
                    searcher.stop()
                    return

        threading.Thread(target=watch, daemon=True).start()
        pv = searcher.find(self.board)
        finished.set()
        if pv:
            self.send("checkmate " + " ".join(cshogi.move_to_usi(m) for m in pv))
        elif self.stop_event.is_set() or searcher.searched_nodes >= nodes:
            self.send("checkmate timeout")
        else:
            self.send("checkmate nomate")


def main() -> None:
    # Windows でも改行を \n にし、日本語のパスなどで落ちないように UTF-8 で読み書きする
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    sys.stdin.reconfigure(encoding="utf-8")
    engine = UsiEngine()
    for line in sys.stdin:
        if not engine.handle(line):
            break
