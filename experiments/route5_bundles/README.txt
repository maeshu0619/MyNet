Route5 少数X2 Bundle方式（実験設定、旧Route5とは独立）

場所: /home/maejima/MasterEx/myNet、環境 myOA
全出力先は存在しない新規ディレクトリにする。既存結果は上書きしない。

構成:
 固定GT整数階層・Native GT Context（静的cacheのみ）
 -> Hierarchical Sparse Encoder (7296)
 -> 同一Policy MLP (10816): 予算 / Add-Prune配分 / Bundle categorical
 -> 最大8 Bundle選択、X1-X4 maskと残予算を更新
 -> 合法整数X0 Add/Prune合成、実編集数で課金
 -> 総物理stream Actual Rate + 既存対称CD
 -> score-function勾配 -> 同じAdam / global L2 clip=1

新Critic/Surrogate/Attention/BCE/Adjustは追加しない。
Bundle内部の候補配置は固定乱数の局所生成。そこからPolicyが確率的に選択する。
GT Native確率は候補被覆と入力特徴。編集後のActual確率とは扱わない。
最大8は学習する選択数で、内部のX0合成数や候補生成CPU計算数の上限ではない。

等Actual予算の予備比較:
 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
 /home/maejima/miniconda3/envs/myOA/bin/python -B train.py \
   --test_route 5 --route5-design bundles --route5-mode compare \
   --route5-actual-budget 16 --route5-pool-size 8 \
   --route5-native-coverage --route5-output /data/NEW_bundle_comparison
 Keepも同一GTで実符号化する対照を含め、両方式16 Actualずつ。

単一Planの研究用訓練（性能改善・長期収束を保証する推奨設定ではない）:
 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
 /home/maejima/miniconda3/envs/myOA/bin/python -B train.py \
   --test_route 5 --route5-design bundles --route5-mode train \
   --route5-method single --route5-native-coverage --route5-pool-size 8 \
   --route5-steps 64 --route5-output /data/NEW_bundle_single

条件付き2 Plan:
 上記の --route5-method conditional を指定する。
 同一GT・共有予算/配分を1回sample、条件付き位置列を2回独立sampleする。
 --route5-force-encode は等Actual予算対照用で、Keepの物理再符号化を実施する。
 通常学習ではKeepの既知GT測定値を再利用できる。

損失・推定式:
 R=100*(B_MINE/B_GT-1), C=3*R+150*CD
 z=(予算,配分), t1,t2=同じzから独立した条件付きBundle選択列
 g=((C1+C2)/2-b(GT))*grad(log p(z))
   +(C1-C2)/2*(grad(log p(t1|z))-grad(log p(t2|z)))
 bは前更新までの同じGTのCost EMA。現在actionは参照しない。
 共通選択を単純な差分log probabilityから消してしまう方式は使わない。
 勾配を選択回数や任意倍率で縮小していない。

固定ValidationとCodec-in-loop比較:
 python -B train.py --test_route 5 --route5-design bundles --route5-mode validate \
   --route5-checkpoint /data/.../checkpoint_000064.pth \
   --route5-loop-candidates 4 --route5-output /data/NEW_bundle_validation
 Keep+greedy+3 sampleをActual Rate+編集CDで選ぶ。学習済みgreedy単独とは別方式。
 1 frameの新入力ではGT baseline符号化1回が別途必要。cached GTでは省略する。
 今回は候補decodeも行い、全探索時間・Actual回数を保存する。
 PSNRはOriginal GTに対してMPEG測定し、選択には使わない。

再開:
 --route5-resume /data/.../checkpoint_000032.pth と追加 --route5-steps 32 を指定。
 method/seed/Native重み/比率/pool/Native被覆/splitを一致させる。
 合計128更新以内。過去の結果の続きは必ず新出力先へ保存する。
 --route5-reuse-frames /data/.../frames は入力SHA/stream SHA/重み/deviceが
 一致する固定GT観測・topologyだけを再利用する。勾配付き特徴は再利用しない。
 schemaはroute5_bundles_v1。旧route5_x2_v1/旧Phase1/2とは混同しない。

今回の実験:
 /data/maejima/log/20261202/route5_bundle_compare02 (uniform,16 Actualずつ)
 /data/maejima/log/20261202/route5_bundle_compare03 (Native被覆,8 Actualずつ)
 /data/maejima/log/20261202/route5_bundle_train01 (single64更新)
 /data/maejima/log/20261202/route5_bundle_train_conditional01 (conditional32更新)
 /data/maejima/log/20261202/route5_bundle_equal64 (各64 Actualの対照集計)
 /data/maejima/log/20261202/route5_bundle_evaluation01 (凍結checkpoint実復号診断)

主学習は計96 optimizer更新。Single64 + conditional32*2 Planで各64 Actual。
 SingleのKeep4件は学習後にidentity encodeでbits再現を照合し64 Actualに合わせた。
 Keepの照合で追加のoptimizer更新やReplay学習はしない。
 Singleは64更新後Validationを保存して自分の実験だけ計画停止した。
 failure.jsonにKeyboardInterruptが残るが数値エラーではない。記録は改変していない。
 prototype compare01は6 Actual後に候補familyの区別を修正するため停止し、主比較から除外。

検証:
 python -B -m unittest discover -s tests
 python -B experiments/route5_phase26/test_helpers.py
 新Bundleの5テストを含む本体644+独立helper2。fixtureは実測に数えない。
 旧Route1-4の初期重み/buffer・ゼロ編集・Where gradient/Adamの比較はlegacy_route*.pth。
 baseline.jsonには旧ソース・重み等281ファイルのSHA。許可差分は明示dispatcherのみ。

報告再生成（新しい出力先を指定）:
 python -B experiments/route5_bundles/make_report.py \
   --single /data/maejima/log/20261202/route5_bundle_train01 \
   --conditional /data/maejima/log/20261202/route5_bundle_train_conditional01 \
   --evaluation /data/maejima/log/20261202/route5_bundle_evaluation01 \
   --output /data/NEW_bundle_report

圧縮損失-10%、D1/D2 BD-rate-5%は未達を含めて実測で判断する。
本方式の明示実装は既存最良方式の代替採用を意味しない。
最終の数値・限界・採否判断は final_report/REPORT.txt と results.xlsx を参照。
