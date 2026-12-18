# Route9の上位親削減と移送先の対照

Actor64＋採点器64を凍結し、前回の訓練分割の比較元を読む。上位親の単一X2子を別の親へ移送し、X4/X5まで占有が連鎖して減る候補を比較する。同じ移送元を維持した既存X2内の配置、別の空きX2を活性化する配置、単一子条件を緩めた親全体の移送を扱う。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_cascade_XXXXXX)
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ROUTE9_JOINT_NATIVE_MEMORY_MIB=6144

"$PY" -B -u -m experiments.route9_cascade.run --run "$RUN"
"$PY" -B -u -m experiments.route9_cascade.run --run "$RUN" --stage activation
"$PY" -B -u -m experiments.route9_cascade.run --run "$RUN" --stage sequence
"$PY" -B -u -m experiments.route9_cascade.run --run "$RUN" --stage block
"$PY" -B -u -m experiments.route9_cascade.curve9 --run "$RUN" --budget 112
"$PY" -B -u -m experiments.route9_cascade.scale --run "$RUN"
"$PY" -B -u -m experiments.route9_cascade.run --run "$RUN" --stage amount --budget 112
"$PY" -B -m experiments.route9_cascade.study --run "$RUN"
"$PY" -B -m unittest experiments.route9_cascade.tests experiments.route9_patch_rd.tests experiments.route9_rd_explore.test_swaps
```

`curve9` はphilとBlueBackpackを使う。規則と全18点の採択を保存してから、変更点だけをActual符号化する。元のモデルの訓練分割にある系列での診断である。内部の候補学習はActual済みの有限候補環境上の12更新で、独立したActorの訓練には使用しない。正式Validationは試験・学習・しきい値調整の対象外とする。
