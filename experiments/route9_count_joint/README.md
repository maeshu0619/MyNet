# Route9 N0/N1共同調整の独立診断

凍結Actor64＋採点器64で選んだ整数X0を基準にする。AE=0/SR=2では、復号順序を保ったX2からN1を選び、その結果からN0を選ぶ。候補はX2と境界を保った整数X0で実現する。N0を±0.75%、N1を±0.4%調整し、単独4候補と共同4候補を比べる。保存済みActualの単独候補は、復号条件・整数座標・side情報を照合して再利用する。

第1段階では同一形状・同一Voxel Sizeの単独最良に対する二軸の改善を検査する。第2段階の系列単位交差評価は、幅と点数比、X3占有、復号形状の局所被覆、復号点からの局所平面近似を比較する。Original GTとGT法線はMPEGラベルのみに使う。Actualの復号形状から計算した幾何特徴を直接SRで置き換える場合は、独立照合の結果を確認する。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_count_joint_XXXXXX)

"$PY" -B -m unittest experiments.route9_count_joint.test_joint
"$PY" -B -u -m experiments.route9_count_joint.collect --run "$RUN" --budget 100
"$PY" -B -m experiments.route9_count_joint.analyze --run "$RUN"
```

`stage1.json` の `gate` が真か、同じ幅で複数系列に共同調整の効果があれば、特徴の対照と直接SRの検証を行える。Actual符号化回数には直接SRの計算を含めない。

```bash
"$PY" -B -m experiments.route9_count_joint.diagnose --run "$RUN"
"$PY" -B -m experiments.route9_count_joint.diagnose --run "$RUN" --plan-coverage
"$PY" -B -m experiments.route9_count_joint.preview --run "$RUN" --backend gpu
```

幅2.25の主実験で効果が単一系列以下だった場合は、訓練分割内の別4形状で調整幅を半分にした対照を保存できる。

```bash
HALF="$RUN/half_width"
"$PY" -B -u -m experiments.route9_count_joint.refine --study "$RUN" --run "$HALF"
"$PY" -B -m experiments.route9_count_joint.diagnose --run "$RUN" --confirm "$HALF"
```

標準Route9と明示Checkpointの推論はこの診断を使用しない。
