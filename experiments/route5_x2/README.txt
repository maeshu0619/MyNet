Route5 X2構造対応経路（旧Phase1～2.6とは明示的に分離）

実行場所: /home/maejima/MasterEx/myNet
環境: myOA。Native Actualのみ既存sparsepcgc環境。
全出力先は存在しない新しいディレクトリを指定する。

本訓練:
 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
 /home/maejima/miniconda3/envs/myOA/bin/python -B train.py \
   --test_route 5 --route5-design x2 --route5-mode train \
   --route5-output /data/maejima/log/NEW_route5_x2 --route5-steps 128

既定では4更新ずつの単一/独立2 Plan予備比較を行い、その後seed42から本訓練を開始する。
2 Planは同じGTの独立sample。予備比較は本訓練128更新に含めない。
事前条件: Actual回数あたり勾配分散が小さく、負Rate発見率も非悪化なら2 Plan。
明示指定は --route5-views 1 または2。--route5-pilot-steps 0で予備比較なし。
今回の再開実行は既存pilot結果のviews=1を明示した。重複Actual比較は実施しない。

保存再開:
 同一引数・データ・圧縮条件で、別の新出力先と
 --route5-resume /data/.../checkpoint_000128.pth --route5-steps 32
 を指定。Step数は追加更新数。保存済みviews/RNG/Adamを復元する。
 --route5-reuse-frames /data/.../frames は入力・Native重み・stream hashが一致する
 固定GT topology/Native観測だけを再利用する。学習特徴やautograd graphは保存しない。

推論・固定Validation:
 python -B train.py --test_route 5 --route5-design x2 --route5-mode validate \
   --route5-checkpoint /data/.../checkpoint_000128.pth \
   --route5-output /data/NEW_validation \
   --route5-input /data/.../frame.ply
 checkpointにはschema route5_x2_v1を使用。旧Route5とは意図的に別schema。
 推論ではReplay/過去の最良編集/Actual候補探索を使用せず、greedy NN選択を行う。

代表3条件の実復号評価（3点を全域BD-rateとは呼ばない）:
 python -B experiments/route5_x2/evaluate_rd.py \
   --run /data/.../training_run --output /data/NEW_rd \
   --voxels 1 1.5 2 --old-route4
 Native unit-grid streamへ既存sideのvoxel_sizeをserializeし、元GT物理座標でMPEG評価。
 GT/MINE双方のbpp分母は元GT点数。D2法線は共通Original GTのOpen3D KNN16推定。
 公式CTC法線とは異なるため、先行論文との直接優劣の断定に使用しない。
 独立decoderがmain/side/Codec重みだけで非単位尺度を復元する対照を含む。

旧Route4推論の事前計算（任意、比較設定は42.pth/全操作で固定）:
 python -B experiments/route5_x2/prepare_old.py --output /data/NEW_old_plans
 evaluate_rd.pyの --old-plans /data/NEW_old_plans でhash確認付き再利用。
 共有GPUの容量不足を避けるため旧Network比較推論はCPUで行う。

CSV/Excel/図の再集計:
 python -B experiments/route5_x2/summarize.py --run /data/.../training_run \
   --rd /data/.../RD_run --output /data/NEW_report

設定と目的関数:
 AE=0, SR=2, Voxel Size=1, Encoder7296+Policy10816=18112 parameters。
 予算上限floor(0.006*N0)、既存multiscale予算（Keep含む）。
 Add配分は0,1/8,1/4,1/2,3/4,1から同じMLPで確率的に選ぶ。
 Add/Pruneの共同Planを構築し、X0の実編集数を課金する。Adjustなし。
 C=3*100*(B_MINE/B_GT-1)+150*CD。
 CDは元GTと編集後X0の双方向二乗Chamfer和。復号CD/PSNRと混同しない。
 単一: (C-b_frame)*grad logπ(a|GT)。b_frameは現在actionより前のEMA。
 独立2 Plan: (C1-C2)/2 * (grad logπ1-grad logπ2)。
 Actualは非微分、固定GT/SOPA観測も非微分。Encoder/Policyにはscore-function勾配。
 Global L2 clip=1、Adam lr=3e-4。既存Routeの勾配置換やSurrogateは使用しない。

保護:
 --test_route 5だけの従来Phase1 dry-run、旧--route5-mode経路は残す。
 既存ファイルの変更はRoute5 dispatcherの明示分岐のみ。既存Native本体は変更しない。
 新Actual wrapperは未使用CUDA予約メモリを要求間に返すだけで符号化計算を変更しない。
 source_snapshot/、入力hash、固定分割、checkpoint、steps.jsonlを実験出力へ保存。
 Route1～4の回帰テストと保護hashを確認する。

圧縮損失-10%、D1/D2 BD-rate-5%は目標であり、このREADMEは達成を主張しない。
 実測結果・未達項目・計算時間・延長の判断はfinal_report/REPORT.txtを参照。

今回の最終成果物:
 final_report/REPORT.txt                       詳細報告（最終版）
 final_report/results_with_matched_quality.xlsx 実測/勾配/Validation/代表RD/同品質診断
 final_report/architecture.png, .svg           構成図
 final_report/learning.png                     生の実測値と8更新移動平均
 final_report/test_RD_representative_points.png 3点の代表RD図（BD-rateではない）
 report_data/ は最終確認前のdraft。最終版は final_report/ を使用する。

完了済み実行:
 /data/maejima/log/20261202/route5_x2_run03     本訓練（初回1更新回復+127更新）
 /data/maejima/log/20261202/route5_x2_final     最良sample診断とActual代表3条件評価
 最良checkpoint: route5_x2_run03/checkpoint_000128.pth
 128更新後もgreedy Validation/TestはKeep。性能目標は未達であり、512更新へ延長しない。
 代表3条件はvoxel1/1.5/2。訓練はvoxel1のみで、残り2条件は量子化grid上での未学習尺度評価。

現在の修正版で本訓練の条件を再現する場合は、新出力先で
 --route5-views 1 --route5-pilot-steps 0 --route5-steps 128
 を指定する。既存結果を上書きしない。
 詳細報告の再生成:
 python -B experiments/route5_x2/make_report.py --run /data/maejima/log/20261202/route5_x2_run03 \
   --final /data/maejima/log/20261202/route5_x2_final --output /data/NEW_final_report
