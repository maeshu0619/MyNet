Route5 Phase2（2026-12-01）

Phase1の起動方法は変更していない:
  python -B train.py --test_route 5
これはEncoder単体の診断で終了し、編集・Actual・本訓練は行わない。

Phase2は --route5-mode を明示する。myNetディレクトリ、myOA環境で実行する。
既存出力先は上書きしない。以下のNEW_*は新しい出力ディレクトリ名。
入力は非負の整数Native単位格子上のPLY。自動スケーリング・丸め・間引きはしない。
条件はSparsePCGC AE=0/SR=2/Voxel Size=1に限定。

短期訓練（既に実測した条件と同じ設定、3 Step）:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode train --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply --route5-validation /data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply --route5-steps 3 --route5-family-limit 128 --route5-max-ratio .002 --route5-output experiments/route5_phase2/NEW_train

再開（同じ入力・seed・学習設定・Codec/device。新しい出力先へ追加1 Step）:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode train --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1052.ply --route5-resume experiments/route5_phase2/NEW_train/step_000003.pth --route5-steps 1 --route5-family-limit 128 --route5-max-ratio .002 --route5-output experiments/route5_phase2/NEW_resume

未知点群への推論（inference.pthは重み・設定のみ。訓練EMA/観測cache不要）:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode infer --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1054.ply --route5-checkpoint experiments/route5_phase2/fast_smoke/inference.pth --route5-output experiments/route5_phase2/NEW_infer

Actual復号D1/D2評価:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B train.py --test_route 5 --route5-mode validate --route5-input /data/maejima/data/ground/8i/longdress/longdress_vox10_1053.ply --route5-checkpoint experiments/route5_phase2/fast_smoke/inference.pth --route5-output experiments/route5_phase2/NEW_validate

デフォルトはNetwork CPU、Actual Codec CUDA。Network GPUは --route5-device cuda。
Codec側Pythonは既定 /home/maejima/miniconda3/envs/sparsepcgc/bin/python。
デフォルト操作上限0.6%、各候補family512。本短期実験は上限0.2%、各family128。
上限は強制操作数ではない。単一PolicyがKeepと各操作予算を選ぶ。
複数入力PLYは --route5-input の後に並べる。1 Step=1フレーム=1 Plan。

成果物:
  steps.jsonl / step_*/measurement.json: Actual総bits、CD、操作、勾配・更新・時間
  step_*.pth: 重み、Adam、乱数、state-only EMA、固定観測の参照先
  inference.pth: 重み・設定のみ（再開には使えない）
  validation_before/after: Actual復号に対するMPEG pc_error結果
  completed.json / failure.json: 完了状態または失敗原因

テスト:
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -B -m unittest tests.test_route5_phase1 tests.test_route5_phase2 tests.test_readable_voxel_api tests.test_executable_voxel_plan tests.test_grid_route tests.test_simple_route tests.test_bdrate_evaluation tests.test_bdrate_fixed_scales tests.test_bdrate_diagnostics tests.test_sparsepcgc_actual_semantics -q

ベンチマーク（8,192合成VoxelのEncoder診断。Actual Step速度ではない）:
  python -B experiments/route5_phase2/benchmark.py --device cpu --output experiments/route5_phase2/NEW_cpu.json
  python -B experiments/route5_phase2/benchmark.py --device cuda --output experiments/route5_phase2/NEW_cuda.json

性能目標の達成を示すcheckpointではない。
5 StepのActual圧縮損失は全て正、greedy ValidationはKeep。
BD-rateは未測定。結果・制約・Phase3判断はREPORT.txt参照。
