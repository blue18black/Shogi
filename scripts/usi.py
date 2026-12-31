"""USI エンジンとして起動する（将棋アプリには、リポジトリの直下の usi_engine.bat を登録する）。

  python scripts/usi.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shogi_ai.usi_engine import main  # noqa: E402

if __name__ == "__main__":
    main()
