# Route9 Selector

Route9 Stabilityの候補採点を検証する独立実験。凍結した `top_existing` のPlanを各条件の基準にする。候補生成Actorも凍結し、採点器の学習だけを比較する。

```text
入力点群・Voxel Size → 凍結Root → 保護済みPlan
    → 同じ条件から最大4件の合法な近傍候補 → D1/D2同品質レート差の推定
    → リスク校正と既存の採択マージン → 保持または1候補を実符号化
```

候補は既存近傍とActor提案から最大2件ずつ。量子化幅1.25、1.5、1.75、2.25、2.5、3.0で候補を比較する。正式評価ではその他の幅も含めて全9点を使う。推論では候補の実復号品質を参照せず、採択したPlanをNative Codecで符号化する。

学習は同一形状・同一幅・同一Rootの基準と近傍候補の物理bitsとMPEG D1/D2を使う。各品質軸のGT補間レートに対する、候補と基準の対数レート差を教師とする。両軸を直接回帰するモデルと、物理レート差および品質由来の差を別々に予測して足し合わせるモデルを比較する。各モデルで保持候補との順位も学習する。補間範囲外は無効理由を記録する。採択は既存値の0.04を使用し、過大評価を未学習形状の残差で補正する。

比較では形状別と系列別の外部foldを使い、それぞれ学習・校正・採点の形状を分ける。正式Validationは固定・開発それぞれ4フレーム×9点で、全フレームが有効なAkimaで判断し、PCHIPも出力する。checkpointと対照記録の対応を照合し、両ValidationのD1/D2が保護済みの最良値以上で、少なくとも一つ改善した場合だけこの実験内の選定を更新する。外部foldの採点結果も選定記録に併記する。

`--mode residual_linear` と `residual_local_linear` は旧採点器の重みを凍結し、今回のActual測定値との差を学習する。`--calibration cross_fit` は、外部foldの学習側だけで、各形状群を外したモデルによる校正残差を統合する比較設定。採択マージンは共通。

## 実行手順

以下は既存成果物を読み取り、新しい作業先を作る例。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
BASE=/data/maejima/log/independent_experiments/route9_stability_20261212
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_selector_XXXXXX)

"$PY" -B -m experiments.route9_selector.collect \
  --run "$RUN/bank" --actor "$BASE/short/steps/000008.pth" --budget 40
"$PY" -B -m experiments.route9_selector.train \
  --bank "$RUN/bank" --output "$RUN/fit" --legacy "$BASE/short/steps/000008.pth" \
  --updates 32 --audit-updates 64
"$PY" -B -m experiments.route9_selector.train \
  --bank "$RUN/bank" --output "$RUN/fit" --updates 64 --resume
"$PY" -B -m experiments.route9_selector.evaluate validate \
  --run "$RUN/formal" --checkpoint "$RUN/fit/checkpoint.pth" \
  --audit "$RUN/fit/study.json" --budget 80
```

`collect` は各条件を原子的に保存する。同じ引数で再実行すると測定済み条件を再利用できる。`--extra` と追加後の累積 `--budget` で事前固定した追加の訓練条件を測定できる。測定bankを変えた場合は別の `--output` で学習する。`train --resume` は測定bankと方式を照合し、checkpointからAdamW・RNGと更新履歴を復元する。`--audit-updates` と正式採用するcheckpointの更新数を一致させる。採否は `formal/selected.json`、学習と対照比較は `fit/train.json` と `fit/study.json`、各RD点は `formal/validation/` に保存される。

新たな測定条件を登録する場合、`--states` で `[{"frame": "8i_soldier_soldier_vox10_0638_2eb66676", "voxel": 1.75}]` の形式を指定できる。保護済み分割の訓練フレームと対応済み量子化幅のみが有効。

`--input` にPLYのパスを渡し、`--output` に新規ディレクトリを指定すると、選定済みモデルを使える。8iの評価スケールでの例。

```bash
"$PY" -B -m experiments.route9_selector.evaluate infer \
  --run "$RUN/formal" --input "$INPUT_PLY" --voxel-size 1.75 \
  --output "$RUN/inference"
```

未採用の試験モデルを調べる場合だけ `--checkpoint "$RUN/fit/checkpoint.pth"` を指定する。成果物の `result.json` に選択index・スコア・物理bitsと通常のNative streamへのパスが入る。
