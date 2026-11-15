# Actual BD-rate evaluation utilities

Entry point: `../../test_BDrate.py` (from the repository root, `test_BDrate.py`).
No training/codec source is changed. Modules are intentionally independent:

- `inputs.py`: explicit GT-directory selection, stable ordering and matching normal paths.
- `io.py`: existing binary PLY IO, exact coordinates, durable exclusive artifacts/hashes.
- `codecs.py`: existing G-PCC/Draco command builders plus independent native decode.
- `learned_worker.py`: isolated OA / SparsePCGC physical-stream encode/decode wrappers.
- `metrics.py`: MPEG `pc_error`, fixed GT normals/resolution and duplicate policy.
- `curves.py`: strict Akima log10-rate integration and dense/coarse comparison.
- `inference_worker.py`: original `test.py` inference, with strict checkpoint validation.
- `runner.py`: streaming runs, per-point JSONL failures, immutable output directories.
- `report.py`: Excel, full-precision JSON, aggregate completeness and RD plots.

Python environments need numpy, scipy, openpyxl, matplotlib and plyfile. The
existing network and learned codecs retain their original runtime requirements.
The codec-only SparsePCGC environment can use existing binary PLY IO without
plyfile. No automatic environment installation or CUDA-process management occurs.

## AE/SRを訓練時の値へ固定する（現在の既定）

`test_BDrate.py`冒頭で次を設定する。

```python
sparsepcgc_scale_ae = 0
sparsepcgc_scale_sr = 2
sparsepcgc_native_bit_depth = 10
sparsepcgc_voxel_sizes = [1.0, 1.25, 1.5, 2.0, 3.0, 4.0]
```

`20261104/174041`の訓練条件はAE=0、SR=2、m=8。
MINE推論へも同じAE/SRを渡し、`m = native_bit_depth - AE - SR`を導出する。
矛盾したmを渡したり、Networkだけ別のAE/SRにしたりしない。
bit depthはPSNRのpeak値やbboxから推測せず、学習時のNative設定に合わせる。

RD曲線はAE/SRを変えず、Native Codecに実在する`voxel_size`で6点測定する。
これはユーザーが選択した評価方式であり、従来のAE/SR混合6点とは異なるRD条件。
`voxel_size=1.0`だけが訓練時の量子化条件に一致する。
MINEの前処理出力は従来通り元GTから1回生成して共通使用し、Codec側で量子化条件を変える。
全点を訓練時と完全に同じ量子化に固定して、同一設定6回からBD-rateを作ることはしない。

CLIでの上書きも可能:

```bash
python test_BDrate.py --sp-scale-ae 0 --sp-scale-sr 2 \
  --sp-native-bit-depth 10 --sp-voxel-sizes 1 1.25 1.5 2 3 4
```

引数なしでも同じ設定を使う。各RD設定は起動時の`[RD ...]`とExcelの`parameters`に記録する。
`rate_points`または`--points-json`を明示した場合はそのRD設定listを優先し、
起動表示・provenanceへ上書き元を記録する。以前のAE/SR混合presetを再現する際もこの明示指定を使う。
少なくとも4つの異なるRD点が必要であり、1点・重複点のBD-rateを捏造しない。

変更後の確認: 評価関連62テスト成功、全体500テスト成功（CUDA用5件skip）。
実MINE推論でAE=0/SR=2/m=8を確認した。
longdress1201の固定AE/SR・6 voxel_sizeで12件の実測点とExcelを検証した
（新規8 codec roundtripと既存4実測点を使用。保存済みMINEを共通使用）。
出力: `/data/maejima/log/independent_experiments/20261115_fixed_scales_six_points_3pm_zgqf/`。
この1フレームのD1 BD-rateは+0.257436%。4系列の新条件全体を再測定した結果ではない。
以前のAE/SR混合curveとはPSNR範囲も違うため、数値差をそのまま性能改善とは扱わない。

## 引数なしで起動する（2026-11-15更新）

```bash
cd /home/maejima/MasterEx/myNet
python test_BDrate.py
```

`test_BDrate.py`冒頭に、モデル・評価フレーム・指標・Codec・出力の設定をまとめた。
現在の既定値は次の通り。

| 設定 | 値 |
|---|---|
| モデル日時 | `20261104 / 174041`（ユーザー指定を維持） |
| checkpoint名 | `candidate_loss_joint.pth`。このrunには`best_loss_joint.pth`がないため実在する保存名を明記 |
| Network経路 | `test_route=True`、単一Studentへ強制変更しない |
| Original GT | `data/ground/8i`、4系列の各index150（ファイル名順、0始まり） |
| 選択フレーム | longdress1201 / loot1150 / redandblack1600 / soldier0686 |
| Geometry resolution | `1023`（選択した8i vox10用） |
| 指標 | D1のみ。既定GTに法線がないためD2を捏造しない |
| RD点 | AE=0/SR=2固定、上記6 voxel_size。Baseline/MINE合わせて48回の圧縮・復号・測定 |
| Excel | 従来通り新規logディレクトリの`results.xlsx`へ自動保存 |

選択4フレームが当該runの`174041_training_frames.json`の100訓練フレームに
含まれないことを照合した。他モデルや他の評価集合の独立性まで自動保証するものではない。
`candidate_loss_joint`は保存された学習済み状態であり、名称をbestへ変えたり、
最良性能・論文採用適格性を保証したりしていない。

評価数は`evaluation_frame_indices`で変更する。
例えば`[50, 100, 150, 200, 250]`なら各系列5フレーム、`None`なら全フレーム。
`evaluation_sequences=["loot"]`なら1系列に限定できる。
`point_clouds`へパスを明示すれば、そのlistを優先する。
`evaluation_root`が空なら`data/ground/{network_dataset}`を使用する。
既存`data/test`には`*_Mine.ply`や`*_cd.ply`が混在するため、Original GTとして自動採用しない。

引数なしの指標は冒頭の`d1_only`を使う。法線を用意したD1+D2評価は、
`d1_only=False`と`normals_files`を設定するか、CLIで`--d1-d2 --normals ...`を指定する。
明示CLI入力では従来通りresolutionを指定し、指標の既定もD1+D2のままとする。
引数なしのD1設定を、明示CLI入力へ暗黙に適用しない。

SparsePCGC自律経路の推論にはGTのNative contextが必要である。
評価worker内で既存`prepare_codec_context`と訓練用canonical builderを再利用する。
これによるGT encodeは固定の入力観測であり、編集候補のActual oracle選択や学習更新は行わない。
このencodeの論理bit数をBD-rateへ流用せず、RD評価では従来通り実streamと復号点群を測る。
準備記録は`cloud_XXXX/network/native_context_provenance.json`に保存する。
評価用cacheは当該run配下に置き、訓練用cache・checkpointを変更しない。

## Dense point configuration

`--points-json FILE` accepts a JSON list, not invented codec quality switches:

```json
[{"positionQuantizationScale":0.125}, {"positionQuantizationScale":0.25},
 {"positionQuantizationScale":0.5}, {"positionQuantizationScale":0.75},
 {"positionQuantizationScale":0.875}, {"positionQuantizationScale":0.9375}]
```

Use the corresponding keys `qp` (Draco), `qs` (OA), or `scale_ae`, `scale_sr`
(SparsePCGC; optional `voxel_size`, which explicitly changes voxelization).
No arbitrary continuous quality parameter exists for the official six-preset
SparsePCGC dense codec. Extra settings must use these actual controls and are
not automatically advertised as paper CTC configurations.

With 10–15 points, select six `--coarse-indices 0 3 6 8 11 14` (example for
15 points). The report compares ordinary BD-rates and, separately, both estimates
on their identical intersection. Difference is in percentage points, not percent
relative error. An invalid/nonmonotonic curve is never silently repaired.

## Scientific protocol

- Baseline and MINE share native codec settings; both use **Original** point count.
- One deterministic MINE point cloud per GT is reused across RD points. Network
  args are fixed, independent of the downstream RD sweep. Per-rate retraining or
  conditioning would be a different experiment and must be specified separately.
- D1 and D2 come from the actual decoded cloud against the same unchanged GT.
- D2 uses supplied GT unit normals; no PCA fallback. Float32 normal properties
  are staged separately, because the installed pc_error 0.13.4 misreads binary
  float64 normals. XYZ coordinates are not changed by this format conversion.
- `resolution` is explicit; PSNR convention is `10log10(3*resolution^2/MSE)`.
- `pc_error` defaults are pinned: symmetric, dropdups=2, neighborsProc=1,
  averageNormals=1, one thread. Input vertex count, before metric deduplication,
  remains the bpp denominator.
- Infinite PSNR is recorded as `"inf"`, excluded with a warning from integration.
  Conflicting duplicate PSNR, nonmonotonic rates or fewer than four finite knots
  produce no number. Six finite knots are recommended, not assumed.
- Native tool output has limited textual precision (typically six significant
  digits). We retain its output without further rounding; no false claim of
  inaccessible internal double-precision measurements is made.
- Original `test.py` can adapt old checkpoint tensor shapes. For thesis runs the
  new wrapper rejects missing trainable keys, reshaped weights, unexpected keys
  or changes to saved weights instead of evaluating an implicitly modified model.
- `--identity-control` is an explicitly labelled codec/metric control, NOT a
  trained MINE result. Expected BD-rate is zero only when valid RD curves exist.
- Failures are preserved in per-point JSON and fsynced JSONL. Complete-dataset
  averages are suppressed when a sequence fails; valid-only means are separate.

## Learned codec side information

OA's `.mat` contains source occupancy and is NOT counted as a decoder stream.
The autonomous decoder uses prior decoded symbols only. A **56-byte MYOA0001**
record (`<8sQd3dII`: magic, symbol count, quantizer, XYZ offset, context length,
tree depth) is serialized and included in bits along with actual arithmetic bytes.

SparsePCGC dense lossy `LossyCoderDense.test` has two issues for this task: its
upsampling call receives encoder `x` instead of freshly decoded `x_dec`, and its
stage point-count overhead is only a logical estimate. The wrapper reuses the
same downscale/encode/unpack/decode/upscale functions but upscales the **decoded**
low-resolution tensor. Lossless low-resolution coordinate equality is checked.
**MYSP0001** serializes `<8sBId3dIQ` (magic, AE/SR, voxel size, XYZ offset,
stage count, AE byte count), uint64 stage point counts and actual AE bytes.
All these physical bytes are charged. Checkpoints are fixed shared decoder models,
as usual; their files are hashed but not charged per frame. This wrapper overhead
differs from paper conventions and is explicitly identified in every result.

Neither wrapper changes the underlying codec/checkpoint. A standards-native
container overhead comparison would be a separate protocol, not a free omission
of decoder-required information.

## 実行方法とExcel出力（2026-11-15確認）

日時指定は `--model-date YYYYMMDD --model-time HHMMSS --model-name STEM`。
`STEM`は拡張子を除いたcheckpoint名で、`100`なら`100.pth`を指定する。
既存argsのpath resolverで、例えば次を探す。

```text
/data/maejima/log/YYYYMMDD/MyNetwork_train/pretrained/HHMMSS_SparsePCGC/STEM.pth
```

`--checkpoint`に実ファイルを直接指定することも可能で、その指定が優先される。
`test_BDrate.py`冒頭の `model_date` / `model_time` / `model_name`でも設定できる。
`args.py`の同名変数を編集しても、この評価script独自の既定値は自動更新されない。

データ指定は次の3つを区別する。

| オプション | 意味 |
|---|---|
| `--network-dataset 8i/MVUB/UVG` | 学習済みNetworkに対応する推論設定 |
| `--dataset 任意の名前` | Excelとログに記録する評価セット名。入力の選択は行わない |
| `--input FILE ...` または `--input-dir DIR` | 実際に評価するOriginal GT |

`--input-dir`は明示指定したフォルダ内のPLYだけを選ぶ。
`--input-pattern 'loot/*.ply'`などで絞れ、既定は`**/*.ply`で再帰検索する。
相対パス順に固定し、`--max-clouds 1`なら先頭1ファイルだけを評価する。
上限を省略すると一致した全ファイルを評価する。
訓練・評価splitを推測して自動決定することはない。
GT以外の出力PLYやnormal PLYを同じ入力treeに置いている場合はpatternで除外する。

### SparsePCGCの指定例

次は存在を確認した20261113/150727のMVUB向けcheckpoint `100.pth`を、
8iの10bit GT 1frameで評価する**異なるdataset間の指定例**。
通常の同一datasetでの評価では、checkpoint、`--network-dataset`、入力、resolutionを
研究条件に合わせる。モデルの存在確認を、推論互換性や評価完了の確認とは扱わない。

```bash
cd /home/maejima/MasterEx/myNet
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
/home/maejima/miniconda3/envs/myOA/bin/python -B test_BDrate.py \
  --codec SparsePCGC --network-codec SparsePCGC \
  --model-date 20261113 --model-time 150727 --model-name 100 \
  --network-dataset MVUB --dataset 8i_selected \
  --input-dir /data/maejima/data/ground/8i \
  --input-pattern 'loot/loot_vox10_1150.ply' \
  --resolution 1023 --d1-only \
  --sparse-python /home/maejima/miniconda3/envs/sparsepcgc/bin/python \
  --codec-device cuda \
  -- --test_route true --test_force_single_plan_student false
```

最後の`--`以降は既存test.pyへの設定で、上例では自律探索経路のcheckpointを
評価時のgreedy経路で使用する。学習時の設計が異なる場合はその設定に合わせる。
未学習Studentの検査を無効にしてStudentを評価する指定ではない。

このGTは法線がないことを確認しているため、例は明示的にD1-onlyとした。
また、このファイルが選択モデルの訓練に使われていないことまで自動保証しない。
修論の評価には独立性を確認したGTを指定する。

### D1とD2の両方を評価する場合

上の`--d1-only`を削除し、`--normals GT_NORMALS.ply`を指定する。
ディレクトリ評価では `--normals-dir DIR`も使える。
例えばGTが `GT_ROOT/loot/a.ply`なら、対応normalは
`NORMAL_ROOT/loot/a.ply`という同じ相対パスに置く。
座標・点順序がOriginal GTと一致し、`nx,ny,nz`が単位法線であることを検査する。
normalがない場合に架空のD2値を出すことはない。
GT自身に正しいnormal propertyがある場合は別ファイルを省略できる。

`resolution=1023`は10bit入力の指定例であり、MVUB/UVGへ無条件に流用する既定値ではない。
評価用GTのgeometry resolutionを明示する。実測bboxから勝手に推定しない。

### 出力

既定出力は次の新規ディレクトリ。`--output DIR`で変更可能だが、既存DIRは上書きしない。

```text
/data/maejima/log/YYYYMMDD/MyNetwork_test_BDrate/SparsePCGC/HHMMSS_RUNID/
  results.xlsx
  summary.json
  run_status.json
  rd_points.jsonl
  run.log
  rd_0000.png
  cloud_0000/...       # MINE PLY、実stream、復号PLY、pc_errorの出力
```

Excelのsheet:

- `Run status`: 成功/失敗、完了件数。
- `BD-rate`: D1/D2別、点群別、dataset平均、共通PSNR区間、警告。
- `RD points`: Baseline/MINE、圧縮設定、GT/MINE/復号点数、実bits、bpp、PSNR等。
- `Sampling validation`: 密なRD点と粗いRD点の比較（指定時）。
- `Provenance`: モデル日時・名前・hash、入力条件、Version、Codec設定等。
- `Rate changes`: 同じ圧縮設定での符号量差、PSNR差、MSE比、stream内訳。BD-rateとは別の指標。
- `RD gap analysis`: 同じPSNR共通区間での仮想的な対数rate差の分解。独立した実測性能と混同しない。

通常は6 RD点×Baseline/MINEで1点群につき12回の圧縮・復号・測定を行う。
Networkの編集結果は1点群につき1回生成し、各RD点へ共通して使う。
失敗時もExcelのエラー報告が出るので、`results.xlsx`の存在だけで完了判定しない。
`run_status.json`の`status=success`と最終`[SUCCESS]`表示を確認する。

フォルダ指定追加時は44テストのみだったが、引数なし起動への修正後は
評価関連52テスト、全体490テスト（CUDA用5件skip）が成功した。
AE/SR固定への変更前の2026-11-15評価では、MINE推論4件・Actual encode/decode 48件・PSNR測定48件を
完走し、終了コード0と`[SUCCESS]`を確認した。約21.4分。
出力は `/data/maejima/log/20261115/MyNetwork_test_BDrate/SparsePCGC/074021_1a71ecaa/`。
Excelを再読込し、48 RD行とD1 BD-rate集計、実streamサイズとbitsの一致、
864成果物のmanifest hash一致を確認した。訓練・評価sourceとcheckpointの不変検査も成功した。
この**旧AE/SR混合preset**でのD1平均BD-rateは **+3.9397606719631%（悪化）**。
評価完了を圧縮性能改善の証拠とはしない。D2は法線不足のため未測定で、空欄と理由を保存した。
20260801/072958の旧checkpointは、過去の実ロードで現行構成との不一致が報告されている。
厳密な互換性検査を通るcheckpoint・推論設定を指定し、shape補完やランダム重みで代用しない。

## 訓練約−5%とBD-rateの差の追加調査

20261104/174041モデルは、訓練と同じAE=0/SR=2では4フレーム平均−4.970181%を再現した。
しかし他のRD設定の削減は小さく、復号後PSNRも変化するため、6点のD1 BD-rateは+3.939761%。
PSNR差1 dB以内を同値に丸める処理は行わない。
独立実験でも、Native観測のSR整合だけではBD-rate約−5%を達成できなかった。
詳細・数値・今後の学習設計案は
[`20261115_bdrate_training_gap_analysis.md`](../../reports/20261115_bdrate_training_gap_analysis.md)。
追加分析Excelは `/data/maejima/log/independent_experiments/20261115_bdrate_training_gap_final/results.xlsx`。
既存48測定の再解析と圧縮前PSNRの追加実測を区別して記録し、元の結果を上書きしていない。
