# Route9 D1の局所幾何診断

前回の主実験128候補と半量32候補を読み、MPEG D1の双方向MSEを保存済み復号座標から再計算する。`measure` はラベル・原因分析用のGT計算と、Actor64が選んだX0および復号座標だけを使う予測特徴を分けて扱う。`explain` の対照はGTを用いて点を戻す原因検証であり、符号器の編集候補には使用しない。

`predict` は4系列のうち評価対象系列を丸ごと除外する。半量の評価でも対象系列の主実験を学習・校正から除外する。既存8i評価の座標単位を使う。現在のデータは原点0で、幅は2.25と3.0。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_d1_geometry_XXXXXX)
"$PY" -B -m unittest experiments.route9_d1_geometry.test_spatial
OPENBLAS_NUM_THREADS=2 "$PY" -B -u -m experiments.route9_d1_geometry.measure --run "$RUN"
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_d1_geometry.explain --run "$RUN"
OPENBLAS_NUM_THREADS=2 "$PY" -B -m experiments.route9_d1_geometry.predict --run "$RUN"
```
