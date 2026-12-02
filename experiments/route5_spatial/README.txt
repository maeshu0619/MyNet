Route5 配置条件付きBundle（明示実験経路、性能採用は未合格）

場所: /home/maejima/MasterEx/myNet、環境myOA。
新しい出力先を指定する。旧Route1～4、旧Route5、Codec、既存checkpoint/logを上書きしない。

構成:
 X0～X4 GT階層/GT Native観測
 -> 既存Hierarchical Sparse Encoder (7,296)
 -> Rate専用/品質補正専用の合法候補配置
 -> 各X1位置の具体的X0変更bit、X2/X3 mask、26近傍、ΔN0/N1/N2
 -> 同じEncoder.stemの局所before/after差分
 -> 同じPolicy MLP (10,816)を各位置トークンへ適用
 -> log-mean-exp集約 -> categorical -> 最大8 Bundle -> 合法X0 Add/Prune
 -> Actual Rate + 編集CD -> score-function更新

学習モジュール2、計18,112パラメータ、PyTorch子module数18で旧方式と同じ。
新Attention/Critic/Surrogate/Head/損失は追加していない。Adjustなし。
全点Encoderを編集後に再実行したものではなく、共有stemで局所構造差分を条件付ける。
編集後SOPA確率は予測/再計算していない。GT確率は参照特徴でありActual gainではない。

重要な区別:
 候補生成乱数はtheta非依存。候補の具体的配置をPolicyが選び、その選択logpを学習する。
 候補内部をさらにVoxelごとのcategoricalで選ぶ構造ではない。
 位置の選択確率は、その位置を含む候補のPolicy確率の和としてthetaに依存する。
 未実行候補のlogpを損失に足さない。softmaxの分母を通る対照勾配は通常の方策勾配。
 log-mean-expのtoken数正規化は特徴集約であり、trajectory勾配を選択回数で割る処理ではない。

Native確率帯被覆:
 --route5-native-coverage は旧Bundleの既存機構を再利用する比較option。
 Uniform候補も残す。初期候補と中心を確率帯から被覆し、quota補充には合法候補も使う。
 固定確率をActual gainとして扱ったり、操作を強制採択したりしない。
 False/Trueの両比較とも改善は確認できていない。既定では無効。

既存重みを転用した初期モデルの固定Validation（新方式の学習済み成果ではない）:
 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
 /home/maejima/miniconda3/envs/myOA/bin/python -B train.py \
   --test_route 5 --route5-design spatial-bundles --route5-mode validate \
   --route5-checkpoint /data/maejima/log/20261202/route5_spatial_followup01/transferred_initial_000000.pth \
   --route5-output /data/NEW_spatial_validation \
   --route5-reuse-frames /data/maejima/log/20261202/route5_x2_run03/frames \
     /data/maejima/log/20261202/route5_x2_run02/frames /data/maejima/log/20261202/route5_x2_run01/frames

実験用訓練CLI（今回の比較gateは不成立。本訓練の推奨/性能保証ではない）:
 python -B train.py --test_route 5 --route5-design spatial-bundles --route5-mode train \
   --route5-output /data/NEW_spatial_train --route5-steps 16 --route5-method single
 --route5-initial-checkpoint に旧重みを明示すると、重みだけ転用しAdam/過去Planは使わない。
 --route5-native-coverage は上記の既存被覆機構。--route5-validation-every 8で周期Actual復号/MPEG。
 --route5-resume はroute5_spatial_v1 schemaのcheckpointだけを受け付ける。
 保存するのはNN/Adam/RNG/GT別EMA/圧縮条件/候補設定/split。合計128更新以内。
 既存route5_bundles_v1/旧schemaと混同して読み込まない。

Actual比較の再現（2訓練frame、128編集、Add share 1/8と1、各方式4 Actual）:
 python -B experiments/route5_spatial/compare.py --output /data/NEW_spatial_comparison
 旧Bundle/新配置条件付き/同一新候補の平均対照の3方式。初期重みは同一checkpoint。
 --native-coverage で被覆あり。--reuse-baselines に完了済み比較出力を指定するとGT 3点を再利用。
 外部固定quotaの条件付き位置更新probeであり、未sampleの予算/配分logpは0にする。
 各caseの一更新後は重みとAdamをリセット。本訓練の継続学習とは扱わない。
 GT曲線はvoxel1/1.5/2、Original GT基準。MINEはvoxel1のみ。3点診断をBD-rateと呼ばない。

SR直接復元:
 experiments/route5_spatial/sr_worker.py はNative coder.upscaleをそのまま呼ぶ。
 AE0/SR2で Native X2座標・保存[N0,N1]・同じ重み/top-kを使う。
 Nativeと同じX2並びを一度Actual復号から保存し、その後の同一X2 count比較で再利用する。
 この初回の復号コストは省略して報告しない。任意の新X2のNative順序を無料で得たとはしない。
 Canonical入力でも2例で座標集合は一致したが入力順序は異なり、一般保証はしない。
 SR qualityの直接診断を、未実行のActual encode結果として記録しない。
 X2+countsが同じならSRへの入力は同じ。X0細部Whereだけを変えても復号品質は変わらない。

完了済み実測（全て新規出力先）:
 /data/maejima/log/20261202/route5_spatial_compare01    被覆なし12 MINE+共有GT4 Actual
 /data/maejima/log/20261202/route5_spatial_compare02    被覆あり12 MINE Actual、GT再利用
 /data/maejima/log/20261202/route5_spatial_sr03         保存済みRate PlanとN0補正（sr01/02の実測を再利用）
 /data/maejima/log/20261202/route5_spatial_ordered01    Native順序一致とcounts補正、1 Actual確認
 /data/maejima/log/20261202/route5_spatial_n1control01  N0固定/N1変更、1 Actual確認
 /data/maejima/log/20261202/route5_spatial_followup01   転用初期モデルの固定Validation。主学習0。
 /data/maejima/log/20261202/route5_spatial_benchmark01  Actual/MPEGを除くCPU推論時間
 SRの追加Actualはsr02の1件を含め計3件。過去のcached符号化を新規回数へ混ぜない。

検証:
 python -B -m unittest discover -s tests
 python -B experiments/route5_phase26/test_helpers.py
 既存646+新規7=653テスト。fixtureのダミーCodec/PSNRをActual結果へ混ぜない。
 baseline.jsonは開始HEAD b8cfccf1628c0449516d1e13a8be226868f39127と保護SHA。
 旧ファイルの変更はroute5_phase1.pyの明示dispatcherだけ。
 version_uniform/は最初の比較の計算コード。後の変更は被覆option追加とJSON整数の保存修正。

結果・採否:
 配置識別/勾配/保存再開は検証済み。Actual圧縮性能の改善は未確認。
 比較gate不成立のため本訓練/未知Test/9点BD-rate/512更新へ進めない。
 圧縮損失-10%、D1/D2 BD-rate-5%は未達。通常Routeの代替として採用しない。
 詳細はfinal_report/REPORT.txt、results.xlsx、図/CSV/manifestを参照。
