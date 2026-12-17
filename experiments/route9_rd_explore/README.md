# Route9の同額X2編集とSR後の候補採点

標準のActor64＋採点器64を固定する。各比較点の全候補で同じX0編集数、N0・N1、X3親集合を維持する。兄弟X2の置換と、別の子へX1を重複なく移してX2を一つ減らす操作を分けて測る。候補枠の合成はRootと選択済みPlanから行う。診断用のSOPA確率は保存値を読み、正式評価では候補確定前のCNN再計算を使う。

- `run` は候補の階層別物理bits、MPEG D1/D2、双方向MSE、局所被覆を記録する。
- `context_probe` は算術符号化・復号を省いてNative CNNを実行し、ordered X2と確率を照合する。
- `proxy_audit` はRootとSR座標から候補の代理特徴を作り、保存済みActualで整合性を調べる。
- `rank` はloot・redandblackで回帰と12更新の順位学習を比較し、BlueBackpackで校正する。
- `formal` は軽量回帰の重みと幅を固定して候補3件を直接SRで評価する。選択を保存した後、採択候補だけをActual符号化する。独立Testは参照しない。外部比較の4フレームは元のRoute9の既存訓練分割にある。

## 再現

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
NATIVE=/home/maejima/miniconda3/envs/sparsepcgc/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_rd_explore_XXXXXX)
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 ROUTE9_JOINT_NATIVE_MEMORY_MIB=6144

"$PY" -B -u -m experiments.route9_rd_explore.run --run "$RUN"
"$PY" -B -u -m experiments.route9_rd_explore.run --run "$RUN/collapse" --anchors-run "$RUN" --ledger "$RUN/actual.json" --collapse --actions 4
"$PY" -B -u -m experiments.route9_rd_explore.run --run "$RUN/collapse" --anchors-run "$RUN" --ledger "$RUN/actual.json" --collapse --actions 4 --count
"$PY" -B -u -m experiments.route9_rd_explore.holdout --run "$RUN/holdout" --ledger "$RUN/actual.json"
"$NATIVE" -B -m experiments.route9_rd_explore.context_probe --run "$RUN"
for FOLDER in "$RUN" "$RUN/collapse" "$RUN/holdout"; do
  "$PY" -B -m experiments.route9_rd_explore.summarize --run "$FOLDER"
done
"$PY" -B -m experiments.route9_rd_explore.proxy_audit --run "$RUN/collapse"
"$PY" -B -m experiments.route9_rd_explore.proxy_audit --run "$RUN/holdout"
"$PY" -B -m experiments.route9_rd_explore.rank --run "$RUN/collapse" --extra "$RUN/holdout"
"$PY" -B -u -m experiments.route9_rd_explore.formal --run "$RUN"
"$PY" -B -u -m experiments.route9_rd_explore.formal --run "$RUN" --external
"$PY" -B -m experiments.route9_rd_explore.export --run "$RUN"
```

各符号化処理は共通台帳を使うため、上記の順に実行する。保存済みの完了行は同じ条件で再利用する。実験に必要な旧出力とCheckpointは `run.py`、`formal.py`、`Foundation` から読み取る。
