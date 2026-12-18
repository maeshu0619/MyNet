# Route9 8i・MVUBの9系列比較

Actor64＋採点器64を凍結した研究経路。各系列1フレーム・9量子化幅を事前固定する。既存固定／開発Validationの再調整と、独立Testは行わない。標準Route9とNative Decoderは従来のまま使用する。

- `baseline` は凍結PlanとGTを集める。既存キャッシュを優先する。未登録系列のricardoとsarahは、決定済みフレームから凍結42.pthの観測を18幅分準備する。観測元のGT／Prune計36符号化はbaseline Actual台帳とは別に記録される。
- `measure` は同一移送元に対する収容・空きX2復活と、X3～X6の単一子の連鎖をまとめる合法編集の候補を凍結する。実測前のX0費用とX1占有数を検査し、等価なNative入力を統合する。
- `train` は事前合法化した行動集合から現在の階層方策で候補をsampleする。方策勾配は最終的に使った探索混合確率に対応する。ペア順位損失は観測済み実測を用いる。二軸採点器は同じActualのD1とD2を別々に回帰する。
- `evaluate` は各状態の候補上位2件とKeepを比較する。候補を確定してから符号化し、Actorと採点器の寄与を比較する。
- `preview_search` は系列ごとに幅3.0で未計測の候補を最大2件選び、確定長と直接SRの点群から確定した選択のActualを検証する。GTは最終評価に使用する。
- `summarize` はAkimaとPCHIP、9点の各PSNR・物理bits、階層別payload、双方向MSE、被覆を出力する。事後最良とstrict-invalid時の全点診断値は別に保存する。

## 実行例

全計測を新規に作る場合は、下記の `RUN` を新規ディレクトリにする。既測定の候補を使う場合は、下記の研究出力パスをそのまま指定する。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=/data/maejima/log/independent_experiments/route9_allseries_20261218
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ROUTE9_JOINT_NATIVE_MEMORY_MIB=6144

"$PY" -B -u -m experiments.route9_allseries.baseline --run "$RUN"
"$PY" -B -u -m experiments.route9_allseries.measure --run "$RUN" --stage plans
"$PY" -B -u -m experiments.route9_allseries.measure --run "$RUN" --stage screen --budget 170

TRAIN=$(mktemp -d "$RUN/trial_pg_XXXXXX")
PAIR=$(mktemp -d "$RUN/trial_pairs_XXXXXX")
EVAL=$(mktemp -d "$RUN/trial_eval_XXXXXX")
"$PY" -B -u -m experiments.route9_allseries.train --run "$RUN" --output "$TRAIN" --objective pg --steps 16 --save-every 8 --budget 16 --seed 247
"$PY" -B -u -m experiments.route9_allseries.train --run "$RUN" --output "$TRAIN" --objective pg --steps 32 --save-every 8 --budget 24 --seed 247 --resume
"$PY" -B -u -m experiments.route9_allseries.train --run "$RUN" --output "$PAIR" --objective pairs --steps 32 --save-every 8 --budget 24 --seed 247 --reference "$TRAIN/reference_bank.json"
"$PY" -B -u -m experiments.route9_allseries.evaluate --run "$RUN" --output "$EVAL" --pg "$TRAIN/last.pth" --pairs "$PAIR/last.pth"
"$PY" -B -u -m experiments.route9_allseries.summarize --run "$RUN" --evaluation "$EVAL"

"$PY" -B -u -m experiments.route9_allseries.preview_search --run "$RUN" --stage preview
"$PY" -B -u -m experiments.route9_allseries.preview_search --run "$RUN" --stage actual
"$PY" -B -m unittest experiments.route9_allseries.tests
```

`--steps` は総更新数、`--budget` はその訓練で許可する新規Actualの上限。再開時もseed、学習率、方策損失と初期探索率は同じ値を使う。`last.pth` にActor・採点器・両Optimizer・RNG・探索統計・経験集合を保存する。`training.csv` はcheckpointの履歴から復元する。出力の上書きを避けるため、別のcheckpointで評価するときは新しい `--output` を指定する。追加のActualは同じ研究用キャッシュへ追記し、既測定の候補を再符号化しない。

## 128更新へ延長する場合

研究用です。固定の候補集合を再訪するため、同じ3訓練系列で更新だけを増やしても未知系列の性能向上の根拠にはなりません。別の研究用フレームで候補の効果量を確認し、短期の同条件比較で改善した設定を延長してください。上記で設定した `TRAIN` を使用します。

```bash
"$PY" -B -u -m experiments.route9_allseries.train --run "$RUN" --output "$TRAIN" --objective pg --steps 128 --save-every 16 --budget 96 --seed 247 --resume
```

局所N0/N1補正の独立対照は次で再現できます。

```bash
"$PY" -B -u -m experiments.route9_allseries.local_count --run "$RUN" --budget 8
```

確定長＋直接SRを内部4系列の9点へ広げる診断は次で再現できます。幅3.0の固定採択を再利用し、残る幅では同じ予測規則を使います。

```bash
"$PY" -B -u -m experiments.route9_allseries.preview_search --run "$RUN" --stage preview --extend-internal
"$PY" -B -u -m experiments.route9_allseries.preview_search --run "$RUN" --stage actual --extend-internal --budget 20
```

今回の再開修正を照合済みのPG試験は `$RUN/train_pg_rngfixed/000016.pth` に保存しています。これを延長する際は、出力ディレクトリを別名で用意し、同一runに対してのみ `--resume` を使用してください。

```bash
CONTINUED=$(mktemp -d "$RUN/continued_pg_XXXXXX")
cp -a "$RUN/train_pg_rngfixed/." "$CONTINUED/"
"$PY" -B -u -m experiments.route9_allseries.train --run "$RUN" --output "$CONTINUED" --objective pg --steps 32 --save-every 8 --budget 24 --seed 247 --resume
```

ペア順位の選択だけを9点で評価する場合は、評価コマンドに `--primary pairs` を付け、別の `--output` を指定します。
