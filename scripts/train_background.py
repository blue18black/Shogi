"""強化学習をウィンドウなしで裏で動かす（ウィンドウを閉じて学習が止まるのを防ぐ）。

Windows 11 では、黒い画面を開くと Windows ターミナルのウィンドウになり、閉じると学習も止まる。
ウィンドウを持たない pythonw から起動すると、学習はウィンドウを作らずに動く。

  .venv\\Scripts\\pythonw.exe scripts\\train_background.py --resume          # 引数は train.py と同じ
  ログ: results\\train.log   止めるとき: results\\train.pid のプロセスを（子プロセスごと）終了する
"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CREATE_NO_WINDOW = 0x08000000


def main():
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    log_path = os.path.join(ROOT, "results", "train.log")
    old = os.path.join(ROOT, "results", "train_run1.log")
    if os.path.isfile(log_path):  # 前回のログは train_run1.log の後ろに残しておく
        with open(log_path, encoding="utf-8", errors="replace") as f, open(old, "a", encoding="utf-8") as g:
            g.write(f.read())
    log = open(log_path, "w", encoding="utf-8")
    python = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    p = subprocess.Popen([python, "-u", os.path.join("scripts", "train.py"), *sys.argv[1:]], cwd=ROOT,
                         stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         creationflags=CREATE_NO_WINDOW)
    with open(os.path.join(ROOT, "results", "train.pid"), "w") as f:
        f.write(str(p.pid))


if __name__ == "__main__":
    main()
