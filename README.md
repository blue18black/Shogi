# Shogi

<img src="web/images/app/192.png" width="96" alt="将棋 — 自作AIと対戦 のアイコン">

https://blue18black.github.io/Shogi/

将棋の強い AI を機械学習で作るプロジェクト。dlshogi 方式で、強いコンピュータ同士の棋譜（floodgate）で事前学習してから、AlphaZero 方式の自己対局で強化する。

公開している対戦ページは [web/](web/) にある。

## ダウンロードして遊ぶ

[公開ページ](https://blue18black.github.io/Shogi/)を開き、ブラウザのメニューの「ホーム画面に追加」や「アプリをインストール」で、スマホやパソコンに入れられます。中身はブラウザ版と同じで、全画面で開きます。電波があるときに一度開いておくと、電波がないときも遊べます（強さ3〜5 は、電波があるときに一度その強さで対局しておくと、電波がないときも使えます）。

ブラウザのまま遊ぶときも、スマホでは画面を押すと全画面になります（iPhone の Safari は対応していないことがあります。ホーム画面に追加してください）。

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
  evaluate.py      αβ 用の評価関数（駒割り。差分計算）
  search.py        αβ探索（1 手詰め判定・静止探索・反復深化）
  players.py       共通インターフェース Player.select_move(game) -> 指し手
  match.py         N 局対戦・勝率集計
  kifu.py          CSA 棋譜 → 学習データ（hcpe）、7z アーカイブを展開せずに読む
  mate.py          詰み探索（cshogi の df-pn）
  usi_engine.py    USI エンジン（将棋アプリや他のソフトとの対局用）
  usi_player.py    外部の USI エンジン（やねうら王など）を Player として使う
  power.py         裏で動かす学習が Windows に省電力のコアへ回されないようにする
  az/
    encode.py        NN の入力（dlshogi と同じ 119 プレーン）・価値の教師
    network.py       ResNet（方策 2187 + 価値）と、バッチ推論 Evaluator（CUDA Graph）
    dataset.py       hcpe からバッチを作る（DataLoader のワーカーで並列）
    sl.py            教師あり学習のループ
    mcts.py          PUCT MCTS（仮想損失で複数の葉をまとめて推論）
    games.py         複数局を同時に進めてバッチ推論する対局ランナー
    worker.py        ワーカープロセスのタスク（自己対局・対戦）
    replay_buffer.py リプレイバッファ
    trainer.py       強化学習のループ
    player.py        学習済みモデルの Player
config.yaml        学習設定
scripts/           arena.py, evaluate.py, download_floodgate.py, make_dataset.py, make_openings.py,
                   train_sl.py, train.py, bench_engine.py, bench_selfplay.py, usi.py,
                   vs_yaneuraou.py, train_background.py
usi_engine.bat     将棋アプリに登録する USI エンジン
engines/           やねうら王など外部のエンジン（Git には入れない）
tests/             pytest
web/               公開している対戦ページ（説明は web/README.md）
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

## AI 同士の対戦

```powershell
python scripts/arena.py ab:3 ab:2 --games 100 --workers 8 --out results/arena.jsonl
```

序盤 4 手をランダムに作り、各序盤で先後を入れ替えて 2 局ずつ指す。プレイヤー指定は次のとおり。

| 指定 | 内容 |
|---|---|
| `random` | ランダム |
| `ab:3` | αβ探索 深さ 3（駒割り評価 + 1 手詰め判定 + 静止探索） |
| `az:checkpoints/sl10x192/best.pt@400` | 学習済みモデル + MCTS（1 手 400 シミュレーション。`@0` なら探索なしで方策の最善手） |

`--book data/openings16.txt --opening-plies 0` を付けると、ランダムな序盤の代わりに floodgate の実戦の序盤 16 手から始める。

参考（40 局ずつ、この PC）: ab:1 は random に全勝、ab:2 は ab:1 に 97.5%、ab:3 は ab:2 に 97.5%、ab:4 は ab:3 に 87.5%。
1 手あたりの思考時間は ab:3 で約 0.04 秒、ab:4 で約 0.4 秒。

## 棋譜による教師あり学習（フェーズ3）

```powershell
# 1. floodgate の年別アーカイブ（1 年 約 350MB）をダウンロード
python scripts/download_floodgate.py 2023 2024 2025 2026
# 2. 両者レーティング 3500 以上の対局を学習データに（2026 年 11〜12 月は検証用に分ける）
python scripts/make_dataset.py data/floodgate/wdoor2024.7z data/floodgate/wdoor2025.7z data/floodgate/wdoor2026.7z `
    --out data/hcpe/train_b.hcpe --test-prefix 2026/11 2026/12 --test-out data/hcpe/test.hcpe
python scripts/make_dataset.py data/floodgate/wdoor2023.7z --out data/hcpe/train_a.hcpe
cmd /c copy /b data\hcpe\train_a.hcpe + data\hcpe\train_b.hcpe data\hcpe\train.hcpe
# 3. 学習（設定は config.yaml の sl:。Ctrl+C で中断し --resume で再開できる）
python scripts/train_sl.py
tensorboard --logdir runs
```

学習データは 2023〜2026 年の 2,155 万局面、検証データは 115 万局面。モデルは `checkpoints/sl10x192/best.pt`。
価値の教師は「勝敗」と「棋譜に残る評価値から換算した勝率」を半々に混ぜる（dlshogi 方式）。

結果（10 ブロック × 192ch、3 エポック 63,130 ステップ、RTX 5050 で 231 分）:

| 検証データ | 値 |
|---|---|
| 指し手の一致率 | 52.0% |
| 勝敗の正解率 | 73.5% |

1 手 400 シミュレーションで ab:3・ab:4 にそれぞれ 100 戦全勝（全局詰みで勝ち、序盤は定跡から）。

## 自己対局による強化学習（フェーズ4）

```powershell
python scripts/make_openings.py data/floodgate/wdoor2025.7z --plies 16 --out data/openings16.txt  # 序盤の定跡
python scripts/bench_selfplay.py 4x128 6x128 8x128   # 自分の PC に合うワーカー数を調べる
python scripts/train.py              # 新規に開始（設定は config.yaml。init_model の教師あり学習モデルから始める）
python scripts/train.py --resume     # 続きから（Ctrl+C で中断してよい。終わったイテレーションまでは保存済み）
.venv\Scripts\pythonw.exe scripts/train_background.py --resume   # ウィンドウなしで裏で動かす（ログは results/train.log）
```

1 イテレーション = 自己対局 → 学習 → 新旧モデルの対戦（勝率 55% 以上なら採用）→ 5 回ごとに教師あり学習のモデルと対戦。
最強モデルは `checkpoints/rl10x192/best.pt`。

- 自己対局は定跡からランダムな手数（0〜16 手）進めた局面から始め、30 手目までは訪問回数に比例して確率的に指す
- 探索回数のランダム化（KataGo の Playout Cap Randomization。イテレーション 25 から）: 4 手に 1 手だけ 400 回の深い探索をして学習データにし、残りは 80 回の浅い探索で速く指す。同じ時間でより多くの対局を指せるので、勝敗の教師が増える
- 勝率 2% 未満で投了（1 割の対局は投了せずに最後まで指し、投了の判断の誤り率を記録する）
- 学習のバッチの 1/4 は floodgate の棋譜の局面（教師あり学習で覚えたことを忘れないため）
- 価値の教師は「勝敗」と「探索した勝率」を半々に混ぜる

## 強さの評価

```powershell
python scripts/evaluate.py checkpoints/rl10x192/best.pt --opponents az:checkpoints/sl10x192/best.pt ab:4 --sims 400
```

序盤は定跡から選び、先後を入れ替えて 2 局ずつ指す。結果は `results/evaluate.jsonl` に追記される。

## USI エンジン・詰み探索・他のソフトとの対戦（フェーズ5）

### 将棋アプリから使う

リポジトリの直下の `usi_engine.bat` を、将棋所や ShogiHome に「エンジン」として登録すると、学習済みのモデル（`checkpoints/rl10x192/best.pt`）と対局・検討できる。

1 手ごとに次の順で考える。

1. 入玉宣言できるなら宣言する
2. df-pn で詰みを探す（cshogi の C++ 実装。考える時間の 1 割に収まる局面数まで）。詰むならその手を指す
3. 持ち時間から考える時間を決め、MCTS で読む。読みの木は次の手でも使い回す。MCTS の葉でも 5 手までの詰みを調べる

将棋アプリの「詰み探索」（`go mate`）にも対応している。

| エンジン設定 | 既定値 | 内容 |
|---|---|---|
| ModelPath | checkpoints/rl10x192/best.pt | 使うモデル |
| Device | auto | auto / cuda / cpu |
| BatchSize | 16 | 1 回にまとめて推論する局面数 |
| NetworkDelay | 300 | 通信の遅れに備えて、持ち時間から引いておく時間 [ms] |
| MateNodes | 200000 | 探索の前の詰み探索で調べる局面数の上限（0 なら探さない） |
| LeafMatePly | 5 | MCTS の葉で調べる詰みの手数（1, 3, 5, 7） |
| ResignRate | 1 | 勝率がこの % 未満なら投了（0 なら投了しない） |
| MaxPlies | 320 | この手数で引き分けとして読む |

```powershell
python scripts/usi.py    # 直接起動して USI の命令を打ち込んで試すこともできる
```

### やねうら王と対戦させる

やねうら王などの外部の USI エンジンは、プレイヤー指定 `usi:<実行ファイル>@<設定>` で対戦に使える。
設定は「,」区切りで、`nodes` / `byoyomi` / `movetime` が 1 手の考え方、それ以外は USI の setoption で送る。

```powershell
# 自分のエンジン（usi_engine.bat）とつようら王11mini を、1 手 1 秒で対戦させる
python scripts/arena.py "usi:usi_engine.bat@byoyomi=1000" `
    "usi:engines/yaneuraou/tuyou11mini/YaneuraOu_SFNN_ka2_4096_8_64_progress8-V990DEV_AVX2.exe@byoyomi=1000,FV_SCALE=24,Threads=4,USI_Hash=256,USI_OwnBook=false" `
    --games 20 --book data/openings16.txt --opening-plies 0
```

やねうら王と評価関数は `engines/yaneuraou/` に置く（Git には入れない）。相手には、やねうら王プロジェクトが無料で公開している評価関数「つようら王11mini」（水匠5 より R150 ほど強いとされる）を使う。

- 配布ページ: [やねうら王の FANBOX](https://yaneurao.fanbox.cc/posts/12761272)
- 評価関数（MIT License）: `TuyouraOu11mini-SFNN_ka2_4096_8_64_progress8-*.7z` の中身 5 つを `engines/yaneuraou/tuyou11mini/eval/` に置く
- やねうら王本体（GPLv3）: 同じページの `YaneuraOuV990-win64-forTuyo11.7z` から、`SFNN_ka2_4096_8_64_progress8` の CPU に合う実行ファイル（AVX2 など）を `engines/yaneuraou/tuyou11mini/` に置く
- エンジン設定は `FV_SCALE=24`（評価関数の作者の推奨値）。定跡ファイルは無いので `USI_OwnBook=false`

読む局面数を変えたやねうら王と何局か指させて、どのくらいの設定と互角かを測る（結果は `results/vs_yaneuraou.jsonl`）。

```powershell
python scripts/vs_yaneuraou.py --nodes 1000 10000 100000 --games 20
python scripts/vs_yaneuraou.py --model checkpoints/sl10x192/best.pt --nodes 10000
```

結果（2027/1/1。自分のエンジンは 1 手 1 秒 ≒ 2,800 局面、つようら王は 1 スレッドで 1 手の局面数を固定。序盤は floodgate の定跡から）:

| モデル | つようら王 1,000 局面 | 1 万局面 | 3 万局面 | 10 万局面 |
|---|---|---|---|---|
| 強化学習 iter_00026 | | 18 勝 22 敗 | 3 勝 37 敗 | |
| 強化学習 iter_00023 | 20 勝 0 敗 | 9 勝 11 敗 | | 0 勝 20 敗 |
| 教師あり学習のみ | | 1 勝 19 敗 | | |

最終的な強さは「1 手 1 万局面（約 0.01 秒）しか読まないつようら王」とほぼ互角。強化学習で、教師あり学習だけのときより大きく強くなった。
iter_00026 と iter_00023 を直接 64 局指させると 29 勝 33 敗 2 分で、差は見えなかった。ブラウザの対戦画面は iter_00023 のまま。

## 完成について

自己対局の強化学習は反復 27 で区切り、ここで完成とした（1 回 30 分ほど。反復 23 のあたりから強さが伸びにくくなっていた）。
この PC（RTX 5050 8GB）では、これ以上大きく強くするには、ネットを大きくする・推論を速くする（FP16 や TensorRT）・強いソフトの棋譜で学ぶ、などの長い作業が要る。

GPU のメモリが足りなくなると、自己対局が目に見えて遅くなる（GPU 使用率は 100% のまま、電力が 115W から 64W ほどに落ちる）。
学習中は、GPU のメモリを使う他のアプリ（スマホ連携など）を閉じておくとよい。

## 進捗

- [x] フェーズ1: 盤面エンジン（`python scripts/bench_engine.py` で速度計測）
- [x] フェーズ2: ランダム AI・αβ AI・arena
- [x] フェーズ3: floodgate の棋譜で教師あり学習
- [x] フェーズ4: 自己対局で強化学習（反復 27 で完成）
- [x] フェーズ5: やねうら王との対戦・USI エンジン化・詰み探索
- [x] フェーズ6: ブラウザ対戦画面（モデルは iter_00023）
