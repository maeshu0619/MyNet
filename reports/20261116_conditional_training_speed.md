# 複数条件SparsePCGC訓練の重複計算削減と実測照合

2026-11-16。対象は `python train.py --test_route True`。実圧縮・復号と復号品質の教師を維持した最適化である。

## 結果と確認範囲

同じ初期重み・データ順・乱数設定・GT Native観測を用いて、編集前後それぞれ6 Stepの実訓練を実行した。6条件を1回ずつ通過し、各Stepで実ビットストリームの生成・復号・GT基準の品質測定・backward・Adam更新を行った。

| 条件 | 編集前 | 最適化後 |
|---|---:|---:|
| Step 1（CUDA・worker初期化を含む） | 17.4455秒 | 16.7031秒 |
| Step 2 | 9.2114秒 | 6.8260秒 |
| Step 3 | 7.6736秒 | 6.0379秒 |
| Step 4 | 7.6849秒 | 7.1844秒 |
| Step 5 | 9.0980秒 | 7.2099秒 |
| Step 6 | 8.7874秒 | 7.3815秒 |
| Step 2〜6平均 | **8.49106秒** | **6.92794秒** |

この比較で18.409%短縮。同じ編集前コードの再実行ではStep 2〜6平均7.93798秒だったため、そちらを基準にすると12.724%短縮である。共有GPU上の短時間測定なので、**現時点の根拠は約13〜18%の短縮**であり、全Episodeに対する固定の高速化率ではない。

GT Native観測は事前生成済み、最適化後の座標対応キャッシュも生成済みの比較である。最適化後6件すべてで対応キャッシュhitを確認した。新しいframe・AE/SR組合せの最初のGT実符号化・復号・Native観測生成は依然必要であり、そのコストが消えたという結果ではない。初回の対応キャッシュ生成・圧縮保存にも時間が必要である。

### 数値の照合

| 確認対象 | 結果 |
|---|---|
| StepLoss全行 | 6/6一致（表示精度） |
| StepGeometry全行 | 6/6一致（表示精度） |
| StepBits全行 | 6/6一致 |
| StepOps全行 | 6/6一致 |
| CompressionConditionStep JSON全行 | **6/6完全一致** |
| JSON内のActual削減率、実bits、Add/Prune/Adjust数、編集前圧縮幾何損失、復号D1 MSE/PSNR・Chamfer・最大距離 | **丸め前の出力値まで一致** |
| Surrogateのstate_dict | 6回すべて一致（同じNaN buffer位置を同値として比較） |
| Networkのstate_dict | 最大絶対差8.1956386566e-8、完全bit一致ではない |
| Adam状態 | 最大絶対差2.4526158882e-11 |
| 編集前コード同士の再実行 | 損失・bits・操作・品質JSON一致。重み最大差4.4703483582e-8、Adam最大差3.5797143028e-11 |

重みの差は主にPoint Transformer Feature Adapter、一部は後続student headで発生した。未変更コードの再実行にも微小差が存在する。今回の結果を「全パラメータがbit一致した」「長期間の訓練軌跡が一致すると証明した」とは扱わない。CUDA実装の再現性の影響があると考えられるが、各差分の発生kernelまで断定していない。

### 実符号量・幾何損失の例

以下は編集前後で一致した値。新規学習の初期6 Stepであり、学習済みモデルの到達圧縮性能を示す表ではない。Voxel Sizeは全条件1。

| AE/SR | GT bits | MINE bits | Actual [%] | 編集後圧縮前の幾何損失 | GT対復号MINE D1 MSE |
|---|---:|---:|---:|---:|---:|
| 1/0 | 196864 | 286376 | +45.468953186 | 0.039389520884 | 0.085149140596 |
| 0/1 | 125776 | 150328 | +19.520417250 | 0.023652449250 | 0.129595962027 |
| 1/1 | 59800 | 64432 | +7.745819398 | 0.013483109884 | 0.201200576439 |
| 0/2 | 40208 | 38824 | −3.442101074 | 0.022886531428 | 0.361398139799 |
| 1/2 | 19928 | 23504 | +17.944600562 | 0.031462881714 | 0.738566309245 |
| 0/3 | 14392 | 18288 | +27.070594775 | 0.058743089437 | 1.517637993036 |

## 計算時間が増えた原因

複数条件ルートは、以前の単一条件のencode中心の評価に加え、各条件の実decode・upscale・GT対復号品質を使用している。新しいframe/条件ではGTについてもこの処理を行う。6条件を毎Stepすべて実行しているわけではないが、比較教師と編集結果それぞれのroundtripが必要になる。

最初のcold実測では、最初のGT roundtripが約3.70秒、MINE roundtripが約3.00秒だった。GTの例ではlow-resolution encode約0.46秒、decode約0.35秒、downscale約0.23秒、upscale約0.43秒であり、符号化Network以外のwrapper・入出力・検査・品質計測にも時間があった。これらはinclusive計測を含むので、親子の値を足し合わせない。

Network側にも次の重複があった。

1. Native NPZの全配列を展開し、実際にCondition Adapterが使わないstage診断配列まで読み込む。
2. 不変のGT観測に対し、occupancy座標のsort/searchとSLNE最近傍対応を毎forwardで作り直す。
3. 同じlatentを多数voxelが参照するのに、全voxelへ展開した後で同じ `tanh(feature/10)` を繰り返す。
4. 既にresidentなencoderを渡していても、BD wrapperがcodecモジュール定義を再importする。
5. 呼び出しごとのcodec checkpoint SHA計算、入力・復号点群の再読込、4列座標の重いsortによる一致検査。
6. GTと復号点群で完全一致するvoxelにも最近傍探索を行い、GT treeを作り直す。
7. Actual方策勾配の一時captureで、後で破棄する上流特徴勾配まで計算する。これは通常の全体損失backwardとは別処理。

## 採用した最適化

### Condition Adapterの固定対応と観測の再利用

根拠: [compression_condition_adapter.py](/home/maejima/MasterEx/myNet/models/modules/compression_condition_adapter.py:29) の `_context_identity`, `_arrays`, `_caches`, `forward`, `_prepare_correspondences`。

- 使用するNPZフィールドだけ展開する。
- 座標対応、局所occupancy観測、固定costをRAM最大128 MiB/600件と既存のchecksum付きdisk cacheで再利用する。
- キーには順序を含む入力座標全体のSHA、Native NPZ全体のSHA、AE/SR、Voxel Size、dtypeを含める。単なるframe名・点数による使い回しはしない。
- Nativeファイルのhash memoはpath/device/inode/size/mtime/ctimeで無効化する。GT観測配列は最大2ファイル保持する。
- SLNEの同じelementwise変換はlatentごとに一度だけ行い、その後でvoxel対応のindexをgatherする。実Native AE観測3件でも、展開後に変換する旧計算と配列の完全一致を確認した。
- **学習可能なprojection出力・計算graphは保存しない。毎forwardでprojectionを実行し、その勾配を維持する。**

cold/RAM/diskそれぞれで出力とprojection勾配を照合し、projection重み変更が出力に反映されること、点順序変更時にcache missになることをテストした。実AE観測を用いた旧AdapterとのCPU比較でも出力・全projection勾配が一致した。

### 実圧縮wrapperの重複削減

根拠: [learned_worker.py](/home/maejima/MasterEx/myNet/utils/bdrate/learned_worker.py:107) の `_same_sparse_coordinates`, `_checkpoint_hash`, `sparsepcgc`、[conditional_codec.py](/home/maejima/MasterEx/myNet/models/utils/loss/conditional_codec.py:12) の `encode_condition`。

- resident encoderがあればcodecモジュールの再定義を省く。既存のencode/decodeモデルを使用する。
- checkpointファイルの同一性情報を確認してSHAをmemo化する。最大16件。
- wrapper内にある入力・復号XYZをobserverで渡す。実decode後の点群保存は従来どおり行い、その点群を直後に再読込する重複だけ省く。保存はfloat64であり、observerも同じ座標値を渡す。
- lossless low-resolution roundtripの占有集合一致検査を、衝突しないmixed-radix整数キーで実行する。範囲積がint64に収まらない場合等は旧 `np.unique(axis=0)` 検査へ戻す。
- SOPA・SLNE・wrapperの物理streamを実際に生成する。bit計算の定義は維持する。

### 復号品質の厳密計算を再利用

根拠: 新規 [exact_geometry_reference.py](/home/maejima/MasterEx/myNet/models/utils/loss/exact_geometry_reference.py:31) の `ExactGeometryReference.measure`, `GeometryReferenceCache`。

- GT座標・整数キー・必要時のGT cKDTreeを再利用する。cacheは最大8 GT、256 MiBを目安にevictする。単一GTが上限を超える場合は1件を保持する。
- 整数座標が厳密一致する点の距離は正確に0なので、そのqueryだけ省く。
- その他は従来と同じEuclidean cKDTree query、float64二乗距離を使用する。元の全点配列・点順序へ結果を戻してからmean/maxするので、平均の分母やreduction順を変えない。
- 非整数やpacking範囲外は全点queryへ戻す。両方向queryを実行する大きな点群では、計2 CPU threadの範囲で方向ごとのtree構築/queryを並列化する。
- 同一復号配列のSHAが一致した場合のみ、前回qualityを再利用する。

独立の実復号6条件で、D1 MSE・対称Chamfer・最大距離のfloat64結果が旧計算と全て一致した。この計測時点のquality処理単体は約0.72〜0.81秒から約0.44〜0.73秒だった（その後の2方向並列化前）。条件によって省けるquery数は異なる。

### Native観測の可逆圧縮保存

根拠: [autonomous_codec_context.py](/home/maejima/MasterEx/myNet/models/utils/loss/autonomous_codec_context.py:17) の `_write_lossless_observation` と `NativeContextRecorder` のextended分岐。

複数条件のextended Native観測だけ、NPZのDEFLATEをlevel 1にする。配列名・dtype・値は保存・復元で一致する。主ルートは従来の `np.savez_compressed` を維持する。保存容量は従来より増える可能性があり、未使用配列を削除した形式ではない。

### 一時Actual勾配captureの不要な上流計算を削除

根拠: [train_runtime.py](/home/maejima/MasterEx/myNet/models/utils/training/train_runtime.py:5181) の `capture_joint_policy_gradients`。

`multi_condition_training=True` のときだけ、一時backwardの `inputs` を、実際にsnapshotして使うjoint-policyパラメータとretained decision tensorへ限定する。この一時処理では上流featureパラメータの勾配を後でclearしていたので、その不要な計算を省いた。

通常の全体目的関数backwardは従来どおり実行する。非reentrant activation checkpointを含む単体テストで、旧処理とcapture値・decision勾配・その後の全体backward・Adam後パラメータがCPUで完全一致することを確認した。main-routeの一時captureは変更していない。

## 試したが採用しなかった並列化

同じGPU上でActual roundtripとNetwork側幾何/Surrogate計算を重ねる試作は、Step 2〜6平均8.91696秒だった。通常の最適化後serial版より遅かったので撤回した。GPU競合を増やす追加workerは本実装へ入れていない。試行diffと結果は実験ディレクトリに保管した。

## 従来ルートと保護対象の確認

- 旧単一条件main-routeも編集前後3 Step実行し、StepLoss/Geometry/Bits/Ops全行が一致した。重みの最大差は5.5879354477e-8であり、こちらも完全bit一致ではない。ここでの時間差はcache/共有負荷条件が揃わないため、従来ルートの高速化率として採用しない。
- 今回開始時のファイルSHAと照合し、`train.py`, `test.py`, `test_BDrate.py`, `args.py`, `network.py`, `compression.py` は変更していない。
- codec自体のソース95ファイルは既存BD評価の記録SHAとも一致した。SOPA/SLNE/SRのモデル・アルゴリズムは変更していない。
- 元の訓練PID 1020961とteacher PID 1021328は継続稼働している。停止・再起動・checkpointの書換えは行っていない。
- 実験の出力先・cache・checkpoint・Surrogate registryを独立ディレクトリへ分離した。
- 調査開始時HEADは `95a56f88e11b658a2d6ea6e6d3e2a0fd2abb89e4`、途中で外部更新された現HEADは `a1cccce59b683168a2eb4d3ee92e7bec00513d3a`。比較の基準は開始時に保存したソース一式とSHA manifestであり、移動したGit HEADそのものではない。

## 検証・再現用成果物

実験root:
`/data/maejima/log/independent_experiments/20261116_conditional_speed_ejz0a596/`

- `before/`, `source_sha256_before.json`, `existing.diff`: 開始時ソースと差分。
- `shared_before/`, `final_after/`: 正式な6条件前後比較。各Stepのmodel/Adam/Surrogate状態を保存。
- `final_comparison.json`: 数値・各Step時間・全state差分。
- `unchanged_repeat/`, `unchanged_comparison.json`: 未変更コード同士の再現性確認。
- `main_before/`, `main_after/`, `main_comparison.json`: 従来ルートの3 Step比較。
- `geometry_microbenchmark.json`, `adapter_reference_equivalence.json`: 独立精度照合。
- `source_change_audit.json`, `native_source_verified.json`: 非変更対象の照合。
- `tests_final.log`: 関連122テスト合格。
- [profile_conditional_speed.py](/home/maejima/MasterEx/myNet/experiments/profile_conditional_speed.py:1): 実trainを呼ぶ独立計測wrapper。
- [summarize_conditional_speed.py](/home/maejima/MasterEx/myNet/experiments/summarize_conditional_speed.py:1): 実験state/ログの比較。出力先が存在したら停止し、既存結果を上書きしない。
- [test_conditional_exact_speed.py](/home/maejima/MasterEx/myNet/tests/test_conditional_exact_speed.py:1): 可逆保存・厳密quality・座標集合一致・Adapter cache/勾配・一時backwardの等価性検証。

再集計例（新しい出力ファイル名を使う）:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/maejima/miniconda3/envs/myOA/bin/python -B experiments/summarize_conditional_speed.py \
  --before /data/maejima/log/independent_experiments/20261116_conditional_speed_ejz0a596/shared_before \
  --after /data/maejima/log/independent_experiments/20261116_conditional_speed_ejz0a596/final_after \
  --output /tmp/conditional_speed_comparison_new.json
```

計測wrapperはCUDA同期を追加し、各Step後に比較用stateを保存する。表はtrain内のStep計時値であり、wrapper全体の実行時間ではない。同期による待ち時間も含む。inclusiveなadapter/forward profiler値を独立module時間として足し合わせてはいけない。

## 残る制約

1. 今回は短時間の初期訓練比較であり、学習済みcheckpointの長期継続・全Episodeの収束・最終BD-rateを再検証したものではない。
2. 既存CUDA実装の微小な実行間差があり、完全な数値再現性は証明していない。
3. 各frame/条件の初回Native GT観測とActual encode/decodeのコストは残る。GT観測は圧縮条件間で無条件に共有できない。
4. 6条件を並行に毎Step評価する設計にはしていない。1 Stepにつき1条件、条件scheduler・損失重み・学習率・探索分布は変更していない。
5. Native codecを変更せず実encode/decodeと品質教師を維持する範囲では、まだ1秒/Stepは達成していない。今回の結果は精度を落として達成した高速化ではなく、既存計算の重複削減である。
6. 実行中の既存訓練は変更前にimport済みのため、今回の高速化は次回起動から適用される。
