"""floodgate（コンピュータ将棋対局場）の年別棋譜アーカイブをダウンロードする。

例: python scripts/download_floodgate.py 2023 2024 2025
保存先は data/floodgate/wdoor<年>.7z（1 年分で約 300MB）。途中で切れても続きから再開する。
配布元: https://wdoor.c.u-tokyo.ac.jp/shogi/docs/archive/
"""
import argparse
import hashlib
import os
import urllib.request

from tqdm import tqdm

URL = "https://wdoor.c.u-tokyo.ac.jp/shogi/archive/wdoor{year}.7z"
# 配布ページに載っている sha256（その年が終わって確定したものだけ）
SHA256 = {
    2025: "423504903f211316ec40f9c3d8dcc2e5faf392fc4d1334ede1489242a9d09baa",
    2024: "4847d98cb297283f8c53e135107afcc083b90cd8933cb78fa8d1120e37f4e3e9",
    2023: "d10ba4a2b9d67f751a66ea92cb23f24eeafd69e744dab1e62da3d8729dcfd5b9",
    2022: "e0c367f2a5224eed8a70e6b82ca87aaa16cf578ba2c9478c493b78828068cb60",
    2021: "96182a29d30c4f851f20fbcd68a92afc06afa6b991092e78a6a39d5b14abaa60",
    2020: "50ca62725bf7ad96349705c33459929f8602d22d47bcc115d6c3e2dc93a5e3dd",
    2019: "7e9d10b2e32f27eec57bbde0983a3eea5c847052a70b0dce58349cca6780624b",
}


def download(year: int, out_dir: str) -> str:
    path = os.path.join(out_dir, f"wdoor{year}.7z")
    part = path + ".part"
    if os.path.exists(path):
        print(f"{path} は取得済み")
        return path
    done = os.path.getsize(part) if os.path.exists(part) else 0
    req = urllib.request.Request(URL.format(year=year), headers={"User-Agent": "shogi-ai-downloader"})
    if done:
        req.add_header("Range", f"bytes={done}-")
    with urllib.request.urlopen(req, timeout=60) as r:
        if done and r.status != 206:  # 再開できないサーバーなら最初から
            done = 0
        total = done + int(r.headers.get("Content-Length", 0))
        with open(part, "ab" if done else "wb") as f, tqdm(total=total, initial=done, unit="B",
                                                             unit_scale=True, desc=f"wdoor{year}") as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    if year in SHA256:
        h = hashlib.sha256()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 22):
                h.update(chunk)
        if h.hexdigest() != SHA256[year]:
            os.remove(part)
            raise RuntimeError(f"wdoor{year}.7z の sha256 が一致しない（削除した。再実行すること）")
    os.replace(part, path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("years", type=int, nargs="+")
    ap.add_argument("--out", default="data/floodgate")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for y in args.years:
        download(y, args.out)


if __name__ == "__main__":
    main()
