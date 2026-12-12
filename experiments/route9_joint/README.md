# Route9の分散PruneとGlobal Scalingの比較実験

`myNet` から実行する。既存Route9の起動経路とは独立しており、保護済みAmount条件付きWhereのcheckpointと既存の固定Train/Validationを再利用する。実測による採否と結果はRun出力の報告書を参照する。

## 構成

- `audit_probability.py` は保存済み訓練状態を再現し、Family・Amount・Whereの条件付き確率から分散Pruneの確率を算出する。
- `diagnose.py` は連続Pruneと分散PruneでX2セル数と実X0削除数を合わせる。同じ訓練フレームで無編集のScaling対照も測定する。
- `value.py` と `run.py` は凍結Rootの後ろで合法な分散Pruneを少数生成する。24次元の被覆・配置・密度等からD1/D2の対数等品質レート差を回帰し、推論では悪い方の予測値を最小化する。Count補正は削除X2を復活させず、近隣の既存X2内でN0/N1を回復する。
- `replay.py` は訓練区分のActualをRoot相対の回帰ラベルとして読み取る。未観測候補のラベルを生成せず、過去の観測を方策勾配には使用しない。
- `scaling.py` はOriginal GTから作る16次元の格子統計で `q_eff = alpha * q` を決定する。候補は 0.97、1.0、1.03。元の量子化幅の両端を固定し、選択した1幅だけを符号化する。実効幅は既存のsideの浮動小数点フィールドに入る。
- `joint.py` は訓練用のScaling＋Root＋局所編集の対照実験。予備実測で抽出した倍率を使うため、単独推論や採用判定には使わない。

予測の教師は実符号化・実復号から計算した指標。Original GT・物理総bits・MPEG D1/D2、Akima/PCHIP、全9点は従前どおり。品質がGT曲線外の候補は外挿せず回帰標本から外し、Validationでは9点を全て保存する。学習済み採点器にOriginal GTのMPEG測定値・Teacherの最良行動は入力しない。

## 再現

`myOA` 環境で実行する。出力先は新しいパスを指定する。同じ設定と出力先で実行すると完了した学習更新から再開する。

```bash
python -B -m experiments.route9_joint.audit_probability --output "$RUN/probability"
python -B -m experiments.route9_joint.diagnose --output "$RUN/diagnosis"
python -B -m experiments.route9_joint.diagnose --output "$RUN/count_paired" \
  --compensate-from "$RUN/diagnosis/summary.json"
python -B -m experiments.route9_joint.run --output "$RUN/coarse_compound" --updates 7 \
  --root-anchor --coarse-training --compound --min-edit-voxel 2.0
python -B -m experiments.route9_joint.replay --output "$RUN/replay" --validate --min-edit-voxel 2.0
python -B -m experiments.route9_joint.scaling --output "$RUN/scaling_pilot" \
  --updates 8 --pilot --min-scale-voxel 2.0
python -B -m experiments.route9_joint.joint --output "$RUN/joint_pilot" \
  --diagnosis "$RUN/diagnosis/summary.json"
python -B -m experiments.route9_joint.inference --release "$RUN/selected.json" \
  --input ORIGINAL.ply --output "$RUN/inference" --voxel-size 3
python -B -m unittest experiments.route9.tests experiments.route9.tests_speed \
  experiments.route9.tests_monitor experiments.route9.tests_log_paths \
  experiments.route9_refine.tests experiments.route9_refine.tests_coverage \
  experiments.route9_joint.tests
```

`--min-edit-voxel` と `--min-scale-voxel` は細かい条件で新規Native復号がメモリ上限に達した場合の対照設定。指定幅未満では前者はRootを使用し、後者は公称幅で無編集とする。点の除外やレートの変更を行わず、別の設定として出力する。採用条件は同じ固定Validation上で全曲線が有効であり、保護済みモデルのD1/D2に平均で同時に非劣化であること。

追加学習では `--warm-start` を指定して既存候補の重み・optimizer・乱数状態・訓練観測を新しい出力先に引き継ぐ。元checkpointはそのまま参照できる。推論コマンドは公開manifestの量子化幅制限を使用し、最終streamと復号座標を保存する。

Native workerの割当上限は `ROUTE9_JOINT_NATIVE_MEMORY_MIB` で指定できる。既定は3072 MiB。起動時に保護済み実測と同じNative契約であることを照合する。
