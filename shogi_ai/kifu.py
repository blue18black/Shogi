"""CSA 棋譜 → 学習データ（hcpe 形式）。

hcpe は dlshogi と同じ 1 局面 38 バイトの形式（cshogi.HuffmanCodedPosAndEval）:
  hcp        局面（ハフマン符号化 32 バイト）
  eval       その局面で指した側のエンジンが出した評価値（手番側視点、無ければ 0）
  bestMove16 実際に指された手（16bit 表現）
  gameResult 対局結果（0 引き分け / 1 先手勝ち / 2 後手勝ち）

floodgate の年別アーカイブ（7z）は展開せずに 1 局ずつ読んで変換する（1 年分は数万ファイル）。
"""
from __future__ import annotations

import lzma
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import cshogi
from cshogi import HuffmanCodedPosAndEval

EVAL_CLIP = 30000  # 詰みの評価値などはこの範囲に丸める
# 学習に使う終局理由（時間切れ・反則・中断は勝敗が指し手の良し悪しを表さないので除く）
GOOD_ENDGAMES = ("%TORYO", "%SENNICHITE", "%KACHI", "%JISHOGI", "%MAX_MOVES")


@dataclass
class KifuFilter:
    min_rating: float = 3500.0  # 両者ともこのレーティング以上
    min_moves: int = 50  # これより短い対局は除く（接続切れなど）
    endgames: tuple[str, ...] = GOOD_ENDGAMES


@dataclass
class ConvertStats:
    games: int = 0  # 読んだ対局数
    used: int = 0  # 学習に使った対局数
    positions: int = 0
    skipped: Counter = field(default_factory=Counter)  # 除外理由ごとの数
    endgames: Counter = field(default_factory=Counter)
    results: Counter = field(default_factory=Counter)  # 先手勝ち / 後手勝ち / 引き分け
    rating_hist: Counter = field(default_factory=Counter)  # 両者の低い方のレーティング（250 刻み）の分布

    def summary(self) -> str:
        return (f"{self.games:,} 局中 {self.used:,} 局を使用 → {self.positions:,} 局面 "
                f"(1 局平均 {self.positions / max(1, self.used):.0f})  除外: {dict(self.skipped)}  "
                f"結果: {dict(self.results)}")


def csa_to_hcpe(csa: str, flt: KifuFilter, stats: ConvertStats) -> np.ndarray | None:
    """1 局分の CSA 文字列を hcpe 配列にする。条件に合わなければ None。"""
    stats.games += 1
    parser = cshogi.Parser()
    try:
        parser.parse_csa_str(csa)
    except Exception:
        stats.skipped["parse_error"] += 1
        return None
    stats.endgames[parser.endgame] += 1
    ratings = parser.ratings
    if len(ratings) >= 2:
        stats.rating_hist[int(min(ratings) // 250 * 250)] += 1
    if parser.endgame not in flt.endgames:
        stats.skipped["endgame"] += 1
        return None
    if len(parser.moves) < flt.min_moves:
        stats.skipped["short"] += 1
        return None
    if len(ratings) < 2 or min(ratings) < flt.min_rating:
        stats.skipped["rating"] += 1
        return None

    board = cshogi.Board(parser.sfen)
    out = np.zeros(len(parser.moves), dtype=HuffmanCodedPosAndEval)
    hcp = np.empty(1, dtype=cshogi.HuffmanCodedPos)
    n = 0
    for move, score in zip(parser.moves, parser.scores):
        if not board.is_legal(move):
            stats.skipped["illegal_move"] += 1
            return None
        board.to_hcp(hcp)
        out[n]["hcp"] = hcp[0]["hcp"]
        out[n]["eval"] = max(-EVAL_CLIP, min(EVAL_CLIP, score))
        out[n]["bestMove16"] = cshogi.move16(move)
        out[n]["gameResult"] = parser.win
        n += 1
        board.push(move)
    stats.used += 1
    stats.positions += n
    stats.results[("draw", "black", "white")[parser.win]] += 1
    return out[:n]


def iter_7z_texts(path: str):
    """7z アーカイブ内の .csa ファイルを (名前, 文字列) で順に返す（ディスクに展開しない）。

    py7zr の展開は小さなファイルが大量にある solid 書庫だと極端に遅い（0.2MB/s 程度）ので、
    py7zr ではヘッダー（ファイル名とサイズの一覧）だけを読み、圧縮データは標準の lzma で直接展開する。
    対応するのは floodgate の書庫の形式（フォルダごとに LZMA2 または LZMA の単一コーダ）だけ。
    """
    import py7zr  # ヘッダーの読み取りにだけ使う

    with py7zr.SevenZipFile(path, "r") as z:
        main = z.header.main_streams
        files = [f for f in z.files if not f.emptystream]  # 中身のあるファイル（展開順）
        folders = main.unpackinfo.folders
        packsizes = main.packinfo.packsizes
        pack_start = 32 + main.packinfo.packpos  # 32 = 7z の先頭ヘッダーの大きさ
        counts = main.substreamsinfo.num_unpackstreams_folders
        sizes = main.substreamsinfo.unpacksizes
    if len(packsizes) != len(folders) or sum(counts) != len(files) or len(files) != len(sizes):
        raise ValueError(f"{path}: 対応していない 7z の構成")

    fi = 0  # 何番目のファイルか
    with open(path, "rb") as fp:
        fp.seek(pack_start)
        for folder, packsize, count in zip(folders, packsizes, counts):
            if len(folder.coders) != 1:
                raise ValueError(f"{path}: 対応していない圧縮方式 {folder.coders}")
            dec = lzma.LZMADecompressor(lzma.FORMAT_RAW, filters=[_lzma_filter(folder.coders[0])])
            buf = bytearray()
            left = packsize
            remaining = count
            while remaining:
                if left > 0:
                    chunk = fp.read(min(left, 1 << 22))
                    left -= len(chunk)
                    buf += dec.decompress(chunk)
                elif not buf or len(buf) < sizes[fi]:
                    raise ValueError(f"{path}: 圧縮データが途中で終わっている")
                # 溜まった分からファイルを切り出す
                pos = 0
                while remaining and len(buf) - pos >= sizes[fi]:
                    n = sizes[fi]
                    name = files[fi].filename
                    if name.endswith(".csa"):
                        yield name, bytes(buf[pos:pos + n]).decode("utf-8", errors="replace")
                    pos += n
                    fi += 1
                    remaining -= 1
                del buf[:pos]
            fp.seek(left, 1)  # 使わなかった残り（通常は 0）


def _lzma_filter(coder: dict) -> dict:
    """7z のコーダ情報 → lzma モジュールのフィルタ指定。"""
    method, props = coder["method"], coder["properties"]
    if method == b"\x21":  # LZMA2: 1 バイトで辞書サイズ
        p = props[0]
        dict_size = 0xFFFFFFFF if p == 40 else (2 | (p & 1)) << (p // 2 + 11)
        return {"id": lzma.FILTER_LZMA2, "dict_size": dict_size}
    if method == b"\x03\x01\x01":  # LZMA: lc/lp/pb と辞書サイズ
        d = props[0]
        return {"id": lzma.FILTER_LZMA1, "lc": d % 9, "lp": (d // 9) % 5, "pb": d // 45,
                "dict_size": int.from_bytes(props[1:5], "little")}
    raise ValueError(f"対応していない圧縮方式 {method!r}")
