# Route9のオンライン候補生成

既存のRoute9とは独立した経路。開始時に凍結Root、分散Prune、`11_fine_plus`、`top_existing`、Native重みと設定を新しい出力先の `protected/` に保存し、SHA-256で確認する。標準の `train.py --test_route 9` からは起動しない。

凍結Policyで基準Planを生成する。新しい生成Policyは操作種別・Amount・Whereを条件付きに選び、学習した連続潜在値でセルの配置順を変える。操作は分散Pruneの追加・復元・組替え、同じ実X0コストでの位置交換、空セルAdd、Prune後のAdd補正、Stopを含む。既存合法マスク・合成・実符号化を共用する。学習用の近傍開始点には、訓練用形状でActual改善したPlanを使う場合がある。

Actualの総物理bitsと実復号PSNRから、基準Planに対するGT等品質log-rate差を別々に計算する。生成Policyの損失は `-mean((R - baseline) * log_probability)`、報酬はD1/D2差の悪い側の符号反転。同一状態で独立にsampleしたもう一方をbaselineにし、1件の場合は過去の移動平均を使う。GT曲線の範囲外は外挿せず、設定された負の報酬をActorへ返す。採点器は有効なD1/D2差をHuber学習する。Codecの結果に微分を通さない。

既定では4更新に1度、同じ状態の既存近傍候補を1件だけ対照としてActual測定する。対照の結果は採点器、訓練用の近傍開始点、候補集合のRegret診断に使う。Actorの標本・baselineと新規発見数からは外す。`--reference-every 0` で対照を無効にできる。

構造ありの採点器は、既存43特徴に29特徴を加える。X3の子mask変化、共有祖先、辞書順X2における変更位置の間隔、実X0/N0/N1、局所被覆、元のNative占有確率を参照する。辞書順の位置はNative Decoderの並び順を予測する代理量。真のordered X2はActual試行の出力として参照できる。

直近の多様な形状で新規改善候補を発見すると、広域探索から重点探索へ移る。選択Regretが下がり改善が続くと、Whereの1〜4セル交換や量の1〜8セル変更を中心にする。広域分散候補と探索率の下限を残し、停滞時は重点探索へ戻る。推論は生成と採点を最大2巡行う。訓練用の良好Plan履歴、MPEG品質、候補の実符号化を使わず、最後に選ばれた一つを出力する。

## 起動

`myNet` から実行する。以下の `RUN` を同じターミナルで保持する。GPU Nativeの割当上限は既定8,192 MiB。比較契約のためNativeバックエンドを変更する場合は別設計として検証する。

```bash
cd /home/maejima/MasterEx/myNet
set -o pipefail
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=/data/maejima/log/independent_experiments/route9_online_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN"

"$PY" -B -m experiments.route9_online.run train --run "$RUN" \
  --mode joint --updates 128 --seed 309 --actor-lr 0.0005 --value-lr 0.001 \
  --exploration 0.30 --broad-floor 0.06 --temperature 2.0 \
  --proposals 2 --actual-budget 900 --validation-budget 160 \
  --save-every 16 --steps-per-episode 16 --validate-every 128 2>&1 | tee "$RUN/terminal.log"
```

`--updates` は到達したい総更新数。新規実行で256・512に変更できる。前回の続きでは以下のように総更新数と累積Actual上限を増やす。探索設定・学習率・seedを変える対照実験は別の `RUN` で開始する。過去の定期checkpointから分岐する場合も、新しい `RUN` と古い `steps/NNNNNN.pth` を指定する。

```bash
"$PY" -B -m experiments.route9_online.run train --run "$RUN" \
  --resume "$RUN/last.pth" --updates 256 \
  --actual-budget 1500 --validation-budget 320 --validate-every 128
```

512更新まで続ける場合は `--updates 512 --actual-budget 2400 --validation-budget 640` を使う。Actual上限には未作成の基準観測・Root・最終候補を含む。消費済み件数は再開時にも保持する。今回の上限内で打ち切られた場合は `last.pth` の完了stepから再開する。

比較用モードは `fixed`（既存候補・既存特徴）、`structure`（既存候補・構造特徴）、`generator`（学習生成・既存特徴）、`joint`（学習生成・構造特徴）。`--train-widths 1.25 1.5 1.75` で訓練幅だけを制限できる。正式Validationはどの設定でも4フレーム×9点の固定・開発セットを使用する。

同じ訓練Rootで候補生成と構造特徴を分けた各1更新の動作確認は、`"$PY" -B -m experiments.route9_online.pilot --run "$RUN" --actual-budget 8` で実行できる。結果は `pilot.json` に保存し、長期訓練用の `last.pth` は変更しない。

## 評価、記録、公開

```bash
"$PY" -B -m experiments.route9_online.run evaluate --run "$RUN" \
  --checkpoint "$RUN/last.pth" --group both --validation-budget 640
"$PY" -B -m experiments.route9_online.run plot --run "$RUN"
tail -n 3 "$RUN/training.jsonl"
"$PY" -B -m experiments.route9_online.run select --run "$RUN"

"$PY" -B -m experiments.route9_online.run infer --run "$RUN" \
  --release "$RUN/selected.json" \
  --input /data/maejima/data/ground/8i/loot/loot_vox10_1195.ply \
  --voxel-size 1.75 --output "$RUN/inference_loot_175"
```

訓練実行中に別ターミナルから評価する場合は、評価用の別 `--run` と訓練側の**保存済み** `steps/NNNNNN.pth` を指定する。Native GPU workerは既存の共有ロックに従う。定期評価から公開判定する通常運用では同じ `RUN` を使う。

`training.jsonl` はWhere・Amount分布、実圧縮損失、D1/D2、2軸のRD差、発見数、Actor・採点器の勾配と更新量を保持する。生成図は `progress.png`、表は `training.csv` と `validation.csv`。ステップ完了時に `last.pth` を原子的に保存する。保存内容にはOptimizer・CPU RNG・探索段階・状態の順序・比較バンクが含まれる。異常時のtracebackは `errors.log`、Native詳細は `native_*/stderr.txt` に出力する。

訓練中は端末と `monitor/console.log` に `Epi/Step`、所要秒数、JST日時を出し、`training.csv` と `episodes.csv` を更新する。既定は16更新を1 Episodeとして集計し、グラフは初回・各Episode終了・指定更新数到達・正式評価後に保存する。`progress.png` と `episode_losses.png` は縦並び。`plot` は保存済みcheckpointから表と図を再構成する。Episode幅は `monitor/settings.json` に保存され、再開後の番号を揃える。

公開判定には固定・開発両方の有効な9点Akimaを要求し、D1またはD2が悪化したcheckpointを採用しない。同値や比較未完了の場合は保護済み `top_existing` を選ぶ。PCHIP、フレーム別結果、実bitsと実復号D1/D2は `validation/` に保存する。独立Testはこの実装確認では使用しない。
