Route5 Phase2.5 最終診断（2026-12-02、開始12-01）

Phase3の長期訓練には進まない。圧縮損失−10%、BD-rate−5%は未達。
172テスト合格、実データの追加更新は合計10 Step、Actual新規encode31回。
詳細: REPORT.txt / summary.json / final_acceptance.json
数値: actual_cases.csv / training_steps.csv / gradients.csv / actual_ledger.csv

Phase1は従来通り:
  python -B train.py --test_route 5

Phase2の従来訓練はuniform候補・fractional予算のまま変更しない。
Phase2.5の2機能は明示オプション:
  --route5-menu-mode context-stratified
  --route5-amount-mode multiscale
前者はNative確率帯の被覆を広げ、候補のNative pを既存入力スロットへ渡す。
後者はKeep/既存割合予算に1,2,4,8,...の整数予算を追加する。最適割合の固定ではない。
Encoder/Policyのパラメータ数・損失重み・PG・clip・Adamは変更していない。

標準CLIでの2 Step動作確認例（新規初期重み。長期訓練を推奨するコマンドではない）:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode train --route5-menu-mode context-stratified --route5-amount-mode multiscale --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply /data/maejima/data/ground/8i/loot/loot_vox10_1001.ply --route5-validation /data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply --route5-max-ratio .002 --route5-family-limit 512 --route5-steps 2 --route5-output experiments/route5_phase25/NEW_train

Phase2.5 checkpointの推論（保存されたmenu/amountモードを自動復元）:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode infer --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply --route5-checkpoint experiments/route5_phase25/multiscale_training/context-stratified/inference.pth --route5-output experiments/route5_phase25/NEW_infer

同じモード・入力順・上限・seed等による再開:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode train --route5-menu-mode context-stratified --route5-amount-mode multiscale --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply /data/maejima/data/ground/8i/loot/loot_vox10_1001.ply --route5-max-ratio .002 --route5-family-limit 512 --route5-resume experiments/route5_phase25/multiscale_training/context-stratified/diagnostic_step_000007.pth --route5-steps 1 --route5-output experiments/route5_phase25/NEW_resume
上の比較runnerは共通乱数による独立step seedを用いた。標準CLIでの再開後は通常の
連続generatorとglobal stepによる入力巡回へ移る。訓練再開単体の完全同一性は、同じ
入力・モードでの単体テストで確認している。性能を保証するcheckpointではない。

独立Actual実験の再現（保存済み結果を不用意に再実行しないこと）:
  python -B experiments/route5_phase25/diagnose.py --output experiments/route5_phase25/NEW_family --input /data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply /data/maejima/data/ground/8i/loot/loot_vox10_1001.ply --checkpoint experiments/route5_phase2/fast_smoke/inference.pth
  python -B experiments/route5_phase25/contrast.py --output experiments/route5_phase25/NEW_contrast --budget 64
  python -B experiments/route5_phase25/contrast.py --output experiments/route5_phase25/NEW_expanded --budget 32 --context-stratified --extremes
  python -B experiments/route5_phase25/short_compare.py --output experiments/route5_phase25/NEW_compare
  python -B experiments/route5_phase25/short_compare.py --output experiments/route5_phase25/NEW_multiscale --multiscale-only
Nativeはsparsepcgc環境のPython、Network/監督runnerはmyOAを使う。OMP/MKL=2、-B推奨。
比較runnerのOracle Plan参照は確率の診断だけであり、方策更新・推論へ流していない。
現在の再現コードは最後のAmount支持集合診断も含むため、古いpaired_trainingの
仮想cap=32確率probeとは出力形式が異なる。REPORT.txtの訂正を参照。

テスト:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -m unittest tests.test_route5_phase1 tests.test_route5_phase2 tests.test_route5_phase25 tests.test_readable_voxel_api tests.test_executable_voxel_plan tests.test_grid_route tests.test_simple_route tests.test_bdrate_evaluation tests.test_bdrate_fixed_scales tests.test_bdrate_diagnostics tests.test_sparsepcgc_actual_semantics -q

既存Phase2 checkpointのFractional/Uniform設定はそのまま。モードを変えての厳密resumeは
設定不一致として拒否する。候補分布を変える比較は独立runnerで初期状態を揃えた。
すべての標準出力先は新しい名前を指定し、既存checkpoint/ログを上書きしない。
