# Route9の親間X0移送と確定的SOPA長計数

凍結Actor64＋採点器64から開始する。前回と同じRoot、Voxel Size、実X0編集費用で、親内対照と親間移送、局所被覆補正、分散Add/Prune、単一子を持つX3親の削除を比較する。編集はX1に空きがある場合のみ成立し、構造編集でN0/N1は固定する。X1集合、X2集合、X3集合は個別に照合する。

`rate` はNativeの各階層8段の確率を再計算し、CDFから区間更新と出力長を数える。候補streamを書き出さず、各段のpayload、最粗座標、固定AE0/SR2 sideを計上する。Nativeモデル、Codecソース、既存モデルは共有参照する。評価用の係数は学習系列で求め、校正系列の誤差と別に保存する。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
SP=/home/maejima/miniconda3/envs/sparsepcgc/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_patch_rd_XXXXXX)
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 ROUTE9_JOINT_NATIVE_MEMORY_MIB=6144
"$PY" -B -u -m experiments.route9_patch_rd.run --run "$RUN"
"$PY" -B -u -m experiments.route9_patch_rd.run --run "$RUN" --stage distributed
"$PY" -B -u -m experiments.route9_patch_rd.run --run "$RUN" --stage secondary
"$PY" -B -m experiments.route9_patch_rd.analyze --run "$RUN" --plan
"$SP" -B -m experiments.route9_patch_rd.rate --plan "$RUN/rate_plan.json" --output "$RUN/rate_actual.json"
"$PY" -B -m experiments.route9_patch_rd.verify_sr --run "$RUN"
"$PY" -B -m experiments.route9_patch_rd.anchors --run "$RUN"
"$PY" -B -m experiments.route9_patch_rd.analyze --run "$RUN"
"$PY" -B -m unittest experiments.route9_patch_rd.tests experiments.route9_rd_explore.test_swaps experiments.route9_domain_audit.test_summary
```

3つの符号化ステージには共通の `actual.json` 台帳を使用する。9点基準探索の追加符号化枠は0件。正式Validationと独立Testは評価データに含めていない。
