# Route12 shared-policy試験版

**正式採用モデルではありません。** 更新0のloot/david全18条件は旧Route10と一致しました。短期Actualで重み更新と保存再開を確認しましたが、学習による安定した推論RD改善は未実証です。旧版を置き換えず、現段階では本格的な長期訓練を推奨しません。

旧編集アルゴリズムと重みを継承し、後段の最大2候補生成・採択を共通化します。最終出力のPlan適用は一回ですが、内部の基本判断とCodec/SRプレビューは複数回あります。

## 実行環境

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA
```

次のCPU専用短期Actualの開始・再開を動作確認しました。他のGPU訓練と競合しません。CPUは独立Native契約で測定し、GPU正式値と混同しません。

```bash
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --episodes 2 --steps-per-episode 2 --max-updates 2 \
  --series loot david --train-widths 1.75 3 \
  --observer-every 1 --observer-lr-scale .1 \
  --credit-estimator expected --second-baseline anchor \
  --validate-every 0 --budget 80
```

CPUでは初回に各系列の無編集9点を実測するため時間がかかります。表示された実際の保存先をRUNへ設定します。`--max-updates 2`は予定4更新の設定を保ったまま停止します。

```bash
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/表示された実際のディレクトリ
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --resume --run-root "$RUN" --episodes 2 --validate-every 0 --budget 100
```

Episode数は累積目標です。再開時は保存したStep数・horizon・学習率・探索設定を復元し、コマンドの既定値で上書きしません。キャッシュ再利用先は新規runのconfigに保存します。

## 評価・推論・グラフ

CPU診断の推論exportと固定条件probeを確認済みです。各出力先はモデルごとに別ディレクトリにしてください。

```bash
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --mode infer --run-root "$RUN" --group train --series loot --width 3 \
  --output "$RUN/infer_loot3" --budget 120
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --mode probe --run-root "$RUN" --group train --series loot david --width 3 \
  --probe-seeds 247 248 --output "$RUN/probe" --budget 140
python -B train.py --test_route 12 --shared-policy --mode plot --run-root "$RUN"
```

probeは学習前後を同じ入力・探索なし・同じ2候補枠で測定します。BD-rateではありません。全9点の評価には次を使います。評価CLIと更新0のhybridキャッシュ18点は確認しましたが、学習後全9点での改善は未確認です。

```bash
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --mode evaluate --run-root "$RUN" --group train --series loot david \
  --output "$RUN/rd_train" --budget 200
```

CPU診断はhybrid正式基準を満たしたと認定できないため、`--group fixed/development`と定期正式Validationを禁止しています。

## hybrid本経路（GPUが空いてから追加検証が必要）

`--cpu-diagnostic`を外すと従来と同じhybrid Codecを使います。引数と更新0のキャッシュ評価は確認済みですが、今回の新規hybrid Actual訓練・正式4指標評価は未完了です。

```bash
python -B train.py --test_route 12 --shared-policy \
  --episodes 2 --steps-per-episode 100 --validate-every 1
```

`--episodes`と`--steps-per-episode`で予定更新数を指定します。4段階の日程は予定Step数に対応し、`--schedule-steps`で明示もできます。既定LRは初段5e-7、後段5e-5、観測ヘッド倍率0.1、観測学習頻度16更新ごとです。`--validate-every`はEpisode単位です。長期値へ増やす前に、更新0と短期学習後の正式非劣化を確認してください。

hybrid評価では、CPUフラグを付けずに以下を指定します。

```bash
python -B train.py --test_route 12 --shared-policy --mode evaluate --run-root "$RUN" --group fixed --output "$RUN/fixed" --budget 300
python -B train.py --test_route 12 --shared-policy --mode evaluate --run-root "$RUN" --group development --output "$RUN/development" --budget 500
```

全9系列は登録された役割ごとに評価します。引数・分割は確認しましたが、今回この全評価は未実施です。独立Testとして温存するデータを設計調整に使わないでください。

```bash
python -B train.py --test_route 12 --shared-policy --mode evaluate --run-root "$RUN" --group train --output "$RUN/allseries_train" --budget 700
python -B train.py --test_route 12 --shared-policy --mode evaluate --run-root "$RUN" --group calibration --output "$RUN/allseries_calibration" --budget 900
python -B train.py --test_route 12 --shared-policy --mode evaluate --run-root "$RUN" --group internal --output "$RUN/allseries_internal" --budget 1200
```

`--budget`は累積Native新規符号化上限で、必要数はキャッシュによって異なります。`--cache-only`はGPUを起動せず同一契約の既存結果だけを読む診断用で、見つからない場合は停止します。CPU/hybridの結果を同じ契約として偽装しません。

## ログとCheckpoint

`/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/`からtxt/JSONL、training.csv、episodes.csv、各PNGを確認できます。生StepとEpisode平均は別パネル、未測定Validationはその旨を表示します。Pillow検証後のatomic replaceで直前の正常PNGを保護します。

initial/latest/episode、best_d1/best_d2、共同bestを区別します。単軸bestは診断用で、他軸非劣化を保証しません。共同bestだけが固定・開発4指標の非劣化＋1指標改善を条件に保存されます。bestは通常の最小訓練損失では選びません。

旧runのCSVを独立フォルダへ再描画するコマンドも確認しました。

```bash
python -B train.py --test_route 12 --shared-policy --mode plot \
  --run-root "$RUN" --output /data/maejima/log/independent_experiments/新しいプロット保存先
```

## 対照実験

```bash
python -B -m experiments.route12.ablation_suite --root /data/maejima/log/independent_experiments/新しい比較保存先 --cases A B C D E F G
```

各ケース4更新のCPU診断です。`--list`はコマンド一覧だけを保存します。既存ケースを上書きしません。Fは共有2候補＋75/25＋stage clipの対照であり、目的関数を完全に旧版のまま保った「統一だけ」の厳密な単因子対照ではありません。Actual使用数も必ず併記してください。

## 旧経路

```bash
python -B train.py --test_route 12 --integrated-plan --episodes 2 --steps-per-episode 100
python -B train.py --test_route 10 --help
```

旧Route12の実行は従来どおりです。Route10の設定は既存READMEと`--help`を参照し、新経路の引数を流用しないでください。`--shared-policy`を付けないRoute12は、さらに以前の第2段単独の試験経路なので混同しないでください。

設計資料：[論文用資料](../../reports/20261227_route12_shared_design.md)。測定値・未達条件は[検証レポート](../../reports/20261227_route12_shared_validation.md)を参照してください。

## 探索方式の区別

- `--exploration-mode conditional`（既定）：従来の条件付きsoftmax＋一様混合。εは非greedy確率そのものではありません。
- `--exploration-mode stage`：基本Planと後続2候補集合について、確率εで探索し、それ以外は現在の重みでgreedy生成。別途、最終採択の探索枝も記録します。

stage方式は独立対照として実装し、重み固定対照と比較します。greedy枝では初段PGがなく、そのOptimizerをスキップする場合があります。Iteration番号と実際のOptimizer呼出数を別に記録します。これを見かけの学習として扱いません。

例（CPU短期対照）：

```bash
python -B train.py --test_route 12 --shared-policy --cpu-diagnostic \
  --exploration-mode stage --credit-estimator expected --second-baseline anchor \
  --episodes 4 --steps-per-episode 2 --series loot david --train-widths 3 \
  --observer-every 1 --observer-lr-scale .1 --validate-every 0 --budget 80
```

同じ日程で`--learn none`を追加した重み固定対照を実行できます。stage方式を含め、正式なBD-rate非劣化と学習改善は別途確認が必要です。

今回のstage共同学習8回と重み固定8回は同じ行動・RD結果となり、探索なし推論も学習前後で同じでした。重み更新や損失低下だけを改善と判断しません。stage方式の2＋2再開は連続実行4回時点とモデル・Optimizer・CPU乱数・Archiveが一致しました。長期訓練へ増やす前に、独立した校正系列での推論改善を確認する必要があります。
