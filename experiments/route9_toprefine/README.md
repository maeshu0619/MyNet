# Route9 上位候補の再校正と同予算の精密化

採用済み `11_fine_plus` と凍結Rootを比較基準として読み込む。作業開始時にcheckpointのSHA-256と固定・開発Validationを照合し、独立出力に復帰用の読み取り専用コピーを作る。新規実験は幅1.25～1.75のみ。ほかの幅は保護済みPolicyを使う。

既存Headが選んだPlanを差分ゼロに置く。整数編集費用や既存の43特徴の差、凍結HeadのD1/D2予測差、GT格子から推定した局所バックアップ距離など52特徴を使い、1,322パラメータの差分Headで実測等品質log-rate差を2軸で予測する。初期出力は差分ゼロ。改善を予測した場合にのみ一つの候補を採択する。

初期バンクは既存Headの上位候補、同X0予算交換、近傍補正、局所被覆を用いた新規配置を共通Actualで測定する。Huber対照と、Actual最良候補に対する上位予測候補のRegretを重みとする順位損失を比較する。上位損失には候補集合での期待報酬とD1/D2回帰を加える。追加バンクでは新Headが優先する候補と、親セル内の同X0交換を測定する。追加学習ではHuberと採択境界付近を重視する順位損失を比較し、形状単位で訓練から除いた候補で採択閾値を比較する。開発・固定Validationを追加教師には使わない。

```bash
export ROUTE9_JOINT_NATIVE_MEMORY_MIB=8192
python -B -m experiments.route9_toprefine.actual --output "$RUN"
python -B -m experiments.route9_toprefine.run --output "$RUN" --stage short
python -B -m experiments.route9_toprefine.run --output "$RUN" --stage follow
python -B -m experiments.route9_toprefine.report --output "$RUN"
python -B -m experiments.route9_toprefine.inference --release "$RUN/selected.json" \
  --input ORIGINAL.ply --output "$RUN/inference" --voxel-size 1.5
```

学習状態の分割、Actual上限、復帰用のhashは `plan.json`。Actual bankと評価点は条件単位に保存する。凍結Headと既存のNative観測を使い、新候補の符号化を推論時の比較に用いない。全9点のAkimaとPCHIPの両方を保存し、非単調・範囲不一致の曲線を無断で除外しない。
