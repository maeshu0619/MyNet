# Route9 方向別D1とD2の共同採択試験

Actor64＋採点器64の採択Planを固定し、合法なN0/N1調整候補を比較する。`data.py` は保存済み160候補のActual教師と推論特徴を分離する。`head.py` は対称D1、双方向D1、局所穴、順位損失、基準MSE差を用いる6方式を比較する。方向別では、両方向の予測MSEの最大値の比でD1の改善方向を求め、D2を別に予測する。物理総bitsが一致する候補で使用する。

系列を評価・校正・訓練の各集合へ分ける。短期学習は保存済みのActual教師に対する12 optimizer更新。追加実測の評価前にモデルと採択規則を固定し、固定・開発Validationと独立Testを学習・校正に使わない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_joint_prediction_XXXXXX)
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_joint_prediction.compare --run "$RUN"
OPENBLAS_NUM_THREADS=2 "$PY" -B -u -m experiments.route9_joint_prediction.collect --run "$RUN/new_actual"
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_joint_prediction.compare --run "$RUN" --evaluate-new
"$PY" -B -m unittest experiments.route9_joint_prediction.test_head
```

初回比較で `results_frozen.json` と `preregistered.json` を書く。追加評価では保存済みの採択規則を使用し、`results_with_new.json` と `decision.json` を作る。`folds/` のCheckpoint、optimizer、RNG、CSV、JSONLは診断用。標準Route9からこの試験ヘッドを読み込む経路はない。

`decision.json` の `eligible_for_integration` が真の場合、独立した正式評価を起動できる。幅2.25・3.0で8候補の直接SRを比較し、選んだPlanを固定してからActualを測る。その他の幅は従来の実測点を再利用する。

```bash
OPENBLAS_NUM_THREADS=2 "$PY" -B -u -m experiments.route9_joint_prediction.formal --run "$RUN"
```

`formal/frozen.json` に採択規則・重みのハッシュ、`formal/plans_frozen.json` に符号化前に確定した全72点の採択を保存する。`formal/summary.json` は両ValidationのAkima・PCHIP、曲線の有効性、正式採用可否を含む。
