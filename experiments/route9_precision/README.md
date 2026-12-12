# Route9 分散Prune精密化

保護済み分散Prune checkpoint `bcf0dfe7a577` と凍結Rootを使用する。旧Route9の学習関数は比較・初期化に使用しない。

## 実行

```bash
export ROUTE9_JOINT_NATIVE_MEMORY_MIB=8192
python -B -m experiments.route9_precision.study --output "$RUN"
python -B -m experiments.route9_precision.evaluate --output "$RUN"
python -B -m experiments.route9_precision.report --output "$RUN"
```

`plan.py` は初期の12訓練状態、10試行、固定・開発Validationの分割、Actual上限を事前定義する。全試行で実測済み候補の比較を共有する。学習の反復ごとに実符号化をやり直す必要はない。補間範囲外の測定は生のRD点を保存し、教師ラベルにはしない。

同じRootから複数Amount、空間配置、X0予算一致のWhere交換、少量AddとCount補正の候補を生成する。全候補は整数格子でX0の編集予算と境界を検査する。候補の採点は従来の近傍特徴を含む43特徴から予測するD1/D2の等品質log-rate差。保護済みPlanを費用0とし、最悪側の予測費用を比較する。ネットワークが選んだ有望候補の周辺を二巡目に再採点する。推論の選択にActual結果や実測PSNRを入力しない。

損失はHuber回帰、ペア順位＋Huber、固定された実測候補集合での期待報酬勾配＋Huberを比較する。最後の方式は期待値を直接求めるため、過去の実測をon-policy標本として扱わない。学習中の順位精度は訓練内の診断である。独立した開発Validationの4形状は学習バンクから外す。採用判定は全曲線が厳密に有効な固定Validationと開発Validationを併用する。

## 延長

両指標の改善を確認した方式に対し、新しい訓練フレーム・量子化条件のバンクに保護済み候補とNetworkからsampleした候補を追加する。

```bash
python -B -m experiments.route9_precision.study --output "$RUN" --extension --from-model MODEL_NAME
python -B -m experiments.route9_precision.evaluate --output "$RUN" --stage extended --from-model MODEL_NAME
python -B -m experiments.route9_precision.report --output "$RUN"
```

出力は実験専用。旧Native/MPEGの一致するキャッシュを読み取り専用で再利用し、新規実測は実験ディレクトリへ保存する。再開時は比較計画・参照checkpoint・観測データ・optimizer・RNGの一致を確認する。評価時は実測前に各Policyの採択を確定し、全9点を保存する。

## 追加の細かい幅と単独推論

`fine_probe` は訓練用の細かい幅で64・80・96・128セルを比較する。複数形状で両指標に実測の改善があった場合に限り、細かい幅の候補を広げた追加モデルを学習する。

```bash
python -B -m experiments.route9_precision.fine_probe --output "$RUN"
python -B -m experiments.route9_precision.report --output "$RUN"
python -B -m experiments.route9_precision.inference --release "$RUN/selected.json" \
  --input ORIGINAL.ply --output "$RUN/inference" --voxel-size 1.75
```

公開manifestのcheckpointで候補を採点して一つの編集Planを選ぶ。結果のstreamと座標は推論ディレクトリへ保存する。

`python -B -m experiments.route9_precision.combine --output "$RUN"` は幅2.0未満に精密化Policy、幅2.0以上に同予算Where比較で有望だったPolicyを適用する構成を評価する。両Policyが同じ幅で選び直す処理はない。評価には各Policyがすでに生成した実streamを使う。
