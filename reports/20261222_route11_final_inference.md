# Route11 800更新モデルの推論・BD-rate評価

対象は /data/maejima/log/20261221/MyNetwork_train/SparsePCGC/231527_route11_4n8lu_n1 の latest.pth。800更新を完了した最終Checkpointを独立した評価フォルダへ複製し、決定的推論で最終Planを確定してからActual符号化・復号とOriginal GT基準のMPEG D1/D2を測定した。同一の整数入力とCodec契約に限り保存済みActualを再利用した。候補選択には実測D1/D2を使用していない。

## 評価条件

- 固定・開発Validationは各4フレーム×9量子化幅。補助確認は8i longdress・MVUB sarah各9点。独立Testは使用していない。
- Voxel Sizeは1、1.25、1.5、1.75、2、2.25、2.5、3、4。物理主streamと補助streamの合計bits、Original GTの点数を分母とするbppを使用した。
- Akimaを主指標、PCHIPを補助指標とした。各9点をすべて残し、非単調などの無効条件は厳格平均に改善として加算しない。
- 第1段は表中のanchorに相当する。rootはその前のRoot判断直後。全体は第2段を適用した最終出力。

## 同条件での平均BD-rate

| 分割 | 補間 | 旧Route10 D1／D2 (%) | Route11 800更新 D1／D2 (%) | 差 D1／D2 (ポイント) |
|---|---|---:|---:|---:|
| fixed | akima | -3.431876／-4.069209 | -2.995933／-4.195180 | +0.435943／-0.125971 |
| fixed | pchip | -3.474287／-4.061609 | -3.012262／-4.184802 | +0.462025／-0.123193 |
| development | akima | -3.536262／-4.406932 | -3.378022／-4.378627 | +0.158240／+0.028305 |
| development | pchip | -3.536382／-4.411550 | -3.380747／-4.378815 | +0.155635／+0.032735 |
| internal | akima | -3.581270／-3.846175 | -3.231639／-3.512917 | +0.349630／+0.333258 |
| internal | pchip | -3.525516／-3.866470 | -3.188831／-3.583476 | +0.336685／+0.282994 |

正式基準の全4指標を満たす採用条件は 未成立。既存最良モデルの登録は今回変更していない。差が正の項目は旧Route10からの悪化を表す。

## フレーム別のBD-rate

| 分割・フレーム | 補間 | 旧D1／D2 (%) | 第1段D1／D2 (%) | 最終D1／D2 (%) | 差D1／D2 (ポイント) |
|---|---|---:|---:|---:|---:|
| fixed・fixed/8i_longdress_longdress_vox10_1246_056db547 | akima | -3.148197／-3.381600 | -2.611999／-3.520516 | -2.798710／-3.695923 | +0.349487／-0.314323 |
| fixed・fixed/8i_longdress_longdress_vox10_1246_056db547 | pchip | -3.110225／-3.379731 | -2.597521／-3.507299 | -2.786563／-3.680703 | +0.323662／-0.300973 |
| fixed・fixed/8i_loot_loot_vox10_1195_04cb1da9 | akima | -2.306159／-3.608447 | -0.846371／-3.659548 | -0.947131／-3.780438 | +1.359028／-0.171991 |
| fixed・fixed/8i_loot_loot_vox10_1195_04cb1da9 | pchip | -2.666772／-3.672674 | -1.026870／-3.694942 | -1.147119／-3.825443 | +1.519654／-0.152770 |
| fixed・fixed/8i_redandblack_redandblack_vox10_1645_8d25fb67 | akima | -4.240983／-4.856966 | -4.252623／-5.106262 | -4.353836／-5.198198 | -0.112853／-0.341232 |
| fixed・fixed/8i_redandblack_redandblack_vox10_1645_8d25fb67 | pchip | -4.168953／-4.817809 | -4.206865／-5.058928 | -4.309055／-5.155046 | -0.140103／-0.337237 |
| fixed・fixed/8i_soldier_soldier_vox10_0731_3858a6cd | akima | -4.032166／-4.429823 | -3.766519／-4.005907 | -3.884055／-4.106160 | +0.148111／+0.323663 |
| fixed・fixed/8i_soldier_soldier_vox10_0731_3858a6cd | pchip | -3.951198／-4.376222 | -3.677178／-3.965066 | -3.806310／-4.078015 | +0.144888／+0.298208 |
| development・development/8i_longdress_longdress_vox10_1301_59162967 | akima | -3.622381／-3.891372 | -3.426958／-3.707360 | -3.436229／-3.720132 | +0.186152／+0.171240 |
| development・development/8i_longdress_longdress_vox10_1301_59162967 | pchip | -3.584756／-3.877329 | -3.413571／-3.689418 | -3.422665／-3.701010 | +0.162091／+0.176320 |
| development・development/8i_loot_loot_vox10_1152_9f7fd7c6 | akima | -3.291257／-3.392328 | -2.691398／-3.156387 | -2.737831／-3.199878 | +0.553426／+0.192450 |
| development・development/8i_loot_loot_vox10_1152_9f7fd7c6 | pchip | -3.276453／-3.397533 | -2.709293／-3.166428 | -2.745350／-3.201249 | +0.531104／+0.196284 |
| development・development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0 | akima | -3.526115／-5.541641 | -3.345087／-5.735078 | -3.471879／-5.862287 | +0.054236／-0.320646 |
| development・development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0 | pchip | -3.599429／-5.616562 | -3.384096／-5.798363 | -3.528412／-5.929105 | +0.071017／-0.312543 |
| development・development/8i_soldier_soldier_vox10_0687_7a2d41df | akima | -3.705296／-4.802387 | -3.779208／-4.647291 | -3.866150／-4.732210 | -0.160854／+0.070177 |
| development・development/8i_soldier_soldier_vox10_0687_7a2d41df | pchip | -3.684890／-4.754775 | -3.741533／-4.602195 | -3.826562／-4.683897 | -0.141672／+0.070878 |
| internal・longdress | akima | -3.965844／-4.267735 | -3.426369／-4.155093 | -3.492245／-4.222567 | +0.473599／+0.045168 |
| internal・longdress | pchip | -3.928404／-4.281988 | -3.395637／-4.178420 | -3.473190／-4.245303 | +0.455214／+0.036685 |
| internal・sarah | akima | -3.196696／-3.424614 | -2.566378／-2.381832 | -2.971034／-2.803267 | +0.225662／+0.621347 |
| internal・sarah | pchip | -3.122628／-3.450953 | -2.532929／-2.535277 | -2.904472／-2.921650 | +0.218156／+0.529303 |

## 結果の分析

800更新後は固定D2が改善した一方、固定D1と開発D1/D2が悪化した。正式モデルの採用条件を満たさず、両軸−5%にも到達していない。以下は今回の測定から確認できる範囲の原因と制約。

- 固定のlootではD1が旧−2.3062%から−0.9471%へ1.3590ポイント悪化した。第1段だけのD1は−0.8464%で、第2段はそこから約0.1008ポイント回復している。D1の主要な悪化は第1段の編集結果に既に現れている。
- 固定平均は第1段のみのD1 −2.8694%／D2 −4.0731%から、最終D1 −2.9959%／D2 −4.1952%へ改善した。開発平均も第1段のみの−3.3107%／−4.3115%から最終−3.3780%／−4.3786%へ改善した。第2段には上積みがあるが、旧Route10を上回る総合性能には至っていない。
- 固定redandblackは両軸で改善した。全系列に共通する劣化ではなく、形状と量子化条件によって変化が異なる。
- 訓練では定期Validationが無効で、最終Checkpointは最良の推論性能に基づいて選ばれていない。800更新中に全9点の悪化を検出して以前の更新へ戻す機会がなかった。
- 訓練全体がPhase 1だったため、今回のCheckpointは重点探索・安定化の段階を経験していない。これを悪化の唯一の原因と断定する対照実験は今回実施していない。

次の原因切り分けでは、同じ評価状態で初期／800更新の第1段と第2段を交換し、第1段のどのモジュールがlootのD1悪化を生んだか調べる必要がある。現在の結果だけで、学習率や訓練延長による改善を保証する根拠は得られていない。

## 行動選択と訓練の状況

- fixedの第2段の編集採用は19/36点。Keepでは第1段の編集結果を維持する。
- developmentの第2段の編集採用は16/36点。Keepでは第1段の編集結果を維持する。
- internalの第2段の編集採用は9/18点。Keepでは第1段の編集結果を維持する。

訓練は8 Episode×100 Stepで800更新。Step処理の合計は2.9867時間、平均13.44秒。全800更新でPhase 1、探索率18%、Temperature 1.25だった。探索日程は10,000 Stepで、Phase 2の開始は2,000更新。訓練平均RDや方策勾配損失と、今回の9点BD-rateは個別の指標として扱う。

MVUBの今回の確認対象はsarahの1フレーム。固定・開発の正式8フレームは8iであり、この結果からMVUB全系列の性能や−5%達成を判断できない。

## 出力・再現

- 評価用Checkpointは [step_000800.pth](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/step_000800.pth)。SHA-256は `af3331b08c372b9bf9d0a4906f0113c484b6d8d947d0a94bf1c35c153d3ddeb8`。
- 全90点の物理bits・bpp・PSNR・N0/N1/N2・選択Planは [全RD点CSV](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/all_rd_points.csv)。
- 補間別比較表は [BD-rate CSV](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/bdrate_comparison.csv)。
- 各点のstream／復号PLYの参照先、候補とスコアは /data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/各分割/points/ 以下の result.json。
- 再現した評価コマンドは [evaluate.sh](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/evaluate.sh)。

推論計算にはSOPA確定長と直接SRによる候補評価も含む。訓練Step時間を推論時間として扱わない。今回の推論全体の経過時間は評価開始・完了の記録に基づき下に示す。

評価の経過時間は 50.25分。Actualの新規実行数は282件。この数には第1段の観測や中間編集の符号化も含む。

初回の評価はActual上限220件で中断したため、独立した評価専用スクリプトで保存済みの完了点を読み取り、未完了点を測定して集計した。評価の上限は400件とし、実際は282件で完了した。[継続・集計コード](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/complete.py)

全90点について、第1段前のRoot・第1段後・最終出力の270レコードで物理streamサイズと総bitsの一致を確認した。[物理bitsの照合](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/physical_checks.json)

既存Checkpoint・設定・訓練CSVのSHA-256は評価前後で一致した。[保護確認](/data/maejima/log/independent_experiments/route11_final_20261222.4eYfwQ/source_after.txt)
