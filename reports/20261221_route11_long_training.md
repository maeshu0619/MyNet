# Route11長期訓練の診断

対象は `131432_route11_n10u43n2`。Hybridで64 Episode × 16 Step、計1,024更新が正常終了した。今回の調査ではログ・Checkpointの読み取りと候補生成・採点の再実行を行った。追加訓練とActual符号化は行っていない。

## 実測結果

| 比較 | 最初の128 Step | 最後の128 Step |
|---|---:|---:|
| 訓練で選んだ編集 | 68 | 5 |
| 実測RDが改善した編集 | 12 | 0 |
| 採点器のKeep確率の平均 | 48.74% | 97.86% |
| 実測RD損失の平均、Keep込み | +0.061617 | +0.006186 |
| 実測RD損失の平均、編集のみ | +0.115985 | +0.158363 |

全体ではKeep 895回、編集129件のうち改善26件、悪化102件、同値1件。Step平均2.27秒に対し、新規Actualを行ったStepの中央値は7.68秒。後半の平均時間と実測RD損失の低下は、主に編集を見送る割合の上昇で説明できる。

8回の内部評価では、8i longdress・MVUB sarahの各9点、計144判定がすべてKeepだった。全回のAkima D1／D2は **0.000%／0.000%**。同一系列・同一9点の旧Route10はlongdress **−3.966%／−4.268%**、sarah **−3.197%／−3.425%**。今回の `best_internal.pth` は、0%を最初に記録した128更新時点の保存である。 [訓練CSV](/data/maejima/log/20261221/MyNetwork_train/SparsePCGC/131432_route11_n10u43n2/training.csv)・[評価履歴](/data/maejima/log/20261221/MyNetwork_train/SparsePCGC/131432_route11_n10u43n2/validation.csv)・[旧Route10の系列別比較](/data/maejima/log/independent_experiments/route11_20261221.in5K4k/REPORT.md)

## 原因

1. **Actorと採点器の両方が編集を避ける方向へ更新された。** 内部評価と同じ18条件で重みを交換して再計算した。初期Actorは全18条件で合計33件の固有編集候補を提案したが、最終Actorは18条件すべてで編集候補を出さなかった。同じ33件を初期／最終採点器に渡すと、Keep確率は平均38.56%から99.81%へ上昇した。初期採点器も決定的な採択では18点すべてKeepだった。Actor／採点器の重みL2変化は3.713／5.333で、更新は実際に起きていた。この交換診断には候補の新規Actual測定を含めていない。 [候補生成と採点](/home/maejima/MasterEx/myNet/experiments/route11/run.py:70)・[評価時の採択](/home/maejima/MasterEx/myNet/experiments/route11/run.py:129)
2. **採択した一件を測る経路では、改善候補の学習機会も減る。** Keepは損失0で、採択しなかった候補の実測RDは得られない。採択結果と同一状態の移動平均との差が、提示した全提案の方策勾配に共通して使われるため、どの提案が有効だったかの信号が弱い。実測改善26件のうち、既存のリプレイ条件を通るのは6件。幅1.25の編集34件では幾何項が平均+0.1544で、圧縮項の平均+0.0135を上回った。悪化編集が多かったためKeepが選ばれやすくなり、編集の観測も減った。 [実測と勾配](/home/maejima/MasterEx/myNet/experiments/route11/run.py:179)・[リプレイ条件](/home/maejima/MasterEx/myNet/experiments/route11/run.py:169)
3. **旧方式の判断は今回の初期状態に入っていない。** 今回の設定ではRoute11のActorと採点器を新規初期化し、未編集の量子化点群から探索している。操作種別の再実装で探索空間は広がったが、旧Route10が学習した位置、編集量、N0/N1の組合せを選ぶ初期方策は引き継いでいない。 [初期化](/home/maejima/MasterEx/myNet/experiments/route11/run.py:390)・[未編集の開始状態](/home/maejima/MasterEx/myNet/experiments/route10/unified_run.py:141)・[旧モデルの依存重み](/home/maejima/MasterEx/myNet/experiments/route9_online/foundation.py:106)

## 次の設計

旧方式から始める方針は妥当。まず **旧Route10の最終Plan全体** を初期方策とし、新しい編集の追加分をゼロにして、学習前に旧CheckpointとPlan・物理bits・復号PLYが一致することを確認する。旧固定部だけを前に置いた場合の初期性能はRoute9側の性能になり、Route10が最後に加えた有効な移送を含まない。

最初は旧Planと追加編集の双方を同一フレーム・幅で実測し、**旧PlanからのD1/D2別のRD差**を学ぶ。推論の候補枠は増やさず、訓練の一部で両候補を測って個別の信用割当てを行う。幅1.25は別に評価する。追加編集が未学習フレームでも改善した後に旧側を段階的に解凍する。固定規則は合法な編集の実現を担当し、旧側の操作・位置・量の選択も学習可能な方策に接続する。現状の旧固定部には `requires_grad_(False)` と離散選択があるため、連結しただけでは全体の学習は始まらない。初期値の一致は検証できるが、共同学習後の性能は各9点で別途確認する。 [旧Route10の復元結果](/data/maejima/log/independent_experiments/route11_20261221.in5K4k/route10_verification.json)
