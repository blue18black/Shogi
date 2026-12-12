# Shogi

将棋の強い AI を機械学習で作るプロジェクト。dlshogi 方式で、強いコンピュータ同士の棋譜（floodgate）で事前学習してから、AlphaZero 方式の自己対局で強化する。

## セットアップ（Windows / PowerShell）

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# GPU を使う場合は先に CUDA 版 PyTorch を入れる（RTX 50 系は cu128 以降が必要）
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pytest
```

## ディレクトリ構成

```
shogi_ai/
  board.py         Game（対局の進行と勝敗判定）・perft
  moves.py         指し手 ⇔ 方策番号（dlshogi 方式 27 方向 × 81 マス = 2187）
scripts/           bench_engine.py（速度計測）
tests/             pytest
```

## 盤面と指し手

- 盤面は [cshogi](https://github.com/TadaoYamaoka/cshogi) の `Board`（C++ 実装）。局面は SFEN、指し手は USI 表記（`7g7f`, `P*5e`, `8h2b+`）
- `Game` が 1 局の進行と勝敗判定を受け持つ
  - 詰み（打ち歩詰めは合法手生成の段階で除外）
  - 千日手（同一局面 4 回で引き分け）・連続王手の千日手（王手をかけ続けた側の負け）
  - 入玉宣言（27 点法。条件を満たしたら手番側の勝ち）
  - 最大手数（既定 320 手で引き分け）

```python
from shogi_ai import Game
g = Game()
g.play_usi("7g7f")
print(g)               # 盤面の表示
print(g.result())      # 続行中なら None、終局なら Result(winner, reason)
```

## 進捗

- [x] フェーズ1: 盤面エンジン（`python scripts/bench_engine.py` で速度計測）
- [ ] フェーズ2: ランダム AI・αβ AI・arena
- [ ] フェーズ3: floodgate の棋譜で教師あり学習
- [ ] フェーズ4: 自己対局で強化学習
- [ ] フェーズ5: やねうら王との対戦・USI エンジン化・詰み探索
- [ ] フェーズ6: ブラウザ対戦画面
