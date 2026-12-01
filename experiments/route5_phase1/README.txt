Route5 Phase1の実行（myNetディレクトリ、myOA環境）

python -B train.py --test_route 5

これはEncoder単体の小規模dry-runで終了する。Policy/本訓練/Actual/PSNRは実行しない。
一時的なテストHeadによる1回の勾配・Adam更新診断を行い、モデルは保存しない。
デフォルトCPU、411個の合成整数Voxel、width32、X0～X4。出力はstdoutのみ。
通常のpython train.pyと--test_route False/True/1/2/3/4は従来経路を維持する。

GPUと新しい診断JSONを明示する例（出力先が既存なら上書きせず停止）:
python -B train.py --test_route 5 --route5-device cuda --route5-output experiments/route5_phase1/NEW_dry_run.json

既存人工GTと保存済みNative観測を使う例（Actualの再実行なし）:
python -B train.py --test_route 5 --route5-input experiments/20261201_sparse_occupancy_study/runs/synthetic_z_bbwe77/clusters_seed0/baseline/input_grid.ply --route5-native-context experiments/20261201_sparse_occupancy_study/runs/synthetic_z_bbwe77/clusters_seed0/baseline/codec/sopa_context.npz

任意のPLYは、すでにNative単位整数格子上にあるX0を--route5-inputへ渡す。
非整数PLYを自動丸めしない。--route5-width、--route5-max-levelでEncoderの幅/深さを変更できる。
古いNative NPZがAE/SR metadataを持たない場合は、対象Codecで検証した--route5-native-fingerprintも必要。
このfingerprintはNPZ内の値を無条件にコピーしてよいという意味ではない。

テスト:
python -B -m unittest tests.test_route5_phase1 tests.test_readable_voxel_api tests.test_executable_voxel_plan tests.test_grid_route tests.test_simple_route -v

Native pooling/実ME adapter照合（新規Actual0、出力先は新しいファイル名）:
/home/maejima/miniconda3/envs/sparsepcgc/bin/python -B experiments/route5_phase1/native_pool_check.py experiments/route5_phase1/NEW_native_check.json

特徴経路ベンチマーク（本訓練Stepの速度ではない）:
python -B experiments/route5_phase1/benchmark.py --mode route5 --device cpu --points 8192 --output experiments/route5_phase1/NEW_benchmark.json
旧側は--mode legacy。最終policy-guidance付加は実験process内で除外する。既存processやソースには影響しない。
再現時はPYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2を推奨。

Encoder API:
from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
encoder = HierarchicalSparseEncoder(width=32, max_level=4)
encoded = encoder(coordinates, input_features=features, native_context=context)
# coordinates: integer [N,3]または[batch,x,y,z]の[N,4]
# features: optional [N,1]（省略時ones）、context: optional NativeSOPAContext
# encoded.level_features[l]とencoded.hierarchy.levels[l].coordinatesの行は一致。
# encoded.input_featuresは重複を含む元入力行順。countsはencoded.hierarchy.counts。

prepared = encoder.prepare_hierarchy(coordinates)
encoded = encoder(coordinates, hierarchy=prepared)
# 同じ整数GT/行順/device/depthの場合だけ再利用可能。embeddingは毎回再計算。
delta = encoder.plan_structure_difference(before_coordinates, after_coordinates)
# deltaは構造差分のみ。Actual gain、報酬、編集後のNative確率は返さない。

Phase1で圧縮損失-10%やBD-rateの改善を測定したとは扱わない。詳細はREPORT.txt。
