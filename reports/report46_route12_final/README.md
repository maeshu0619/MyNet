# Report46：独立した安定化共同学習経路

旧Report44/45、既存best、`experiments/route12`のソースは変更しない。入口は本ディレクトリの`formal.py`。今回の上限付き比較はjointと重み固定対照の各8曲線、horizon32、seed247、訓練3フレーム、開発4フレーム。旧Runの同契約physical/Codec previewだけを再利用する。保存Planを正解教師として選択しない。

## 維持する仕様

- 前処理644,062要素中508,102要素を全期間学習対象とする。Encoder432,096、操作head56,064、Adapter2,344、基本編集6群、追加Actor/Scorer。未使用Root672、観測別モード135,288は固定。Codec・訓練用参照モデルは別集計。
- 1 Episode=同一重みで9量子化点=9 Training Steps。曲線完成後に最大1共同更新ラウンド。AE0/SR2、元入力GT、main+必要sideの物理bits、strict Akima/PCHIPを維持。
- 合法性、N0/N1、候補数/順位/タイブレーク、Plan合成、決定論的推論は変更しない。
- 探索は初期epsilon.26、floor.08、horizon前半でcosine減衰。Gumbel/Amountの条件付きnoiseはReport44と同じ。epsilon.45/.60の既存比較は再計測せず参照する。高epsilonが一般に劣るとは主張しない。

## 変更した学習処理

`learning.py`を`entry.py`の厳密なソース契約で接続する。未知の元ソース形状は黙って実行せず停止する。

\[
J_{BD}=\tfrac14(B_1+B_2)+\tfrac12\max(B_1,B_2),\qquad
L_{PG}=\sum_q[(A^1_q-b^1_q)\log p^1_q+(A^2_q-b^2_q)\log p^2_q].
\]

`A`は既存の物理9点反実仮想信用。追加Actorの採択コインの条件付き平均化も維持する。`b`は**過去に完了した曲線のみ**の信用EMA（alpha.2）、フレーム/q/外生的探索コイン別。現在の操作量、選択位置、試行数、報酬をBaseline入力にしない。現在値を使う前にBaselineを読み、以後の曲線のために更新する。Baseline状態は既存Checkpointの`baselines`に保存。旧方策のlog確率を再利用しない。全列挙テストで期待勾配が変わらないことを確認する。

ScorerはPGではなく実測BD教師による学習。対象qのAnchorへの置換と候補への置換からD1/D2利得を得る。`L_scorer=Huber+.25 L_sign`、`L_sign=.1 softplus(-sign(g) prediction/.1)`。順位項は`.1 softplus((score_bad-score_good)/.1)`で、既存の微小な教師gapによる二重の信号縮小を除く。真のgapが1e-8以下のペアは区別しない。温度`.1`の単位はBD percentage point。総損失は`PG + inherited KL + .15 L_scorer + .04 L_rank`。BD目的値や報酬の補正・クリップ・偽の測定は行わない。Scorer補助が改善を阻害しないかは探索なしValidationで判断する。

学習率：基本1e-5、追加Actor1e-4、Scorer1e-3、観測head1e-6、Adapter/Encoder各1e-6。前25%は一定、その後cosineで初期LRの20%へ。全要素は引き続き学習可能。3 AdamW、WD0、モジュール別norm clip1。Scorerをsecond Optimizerの独立param groupに分け、登録の重複を検査する。推論で参照重みへの置換や強制は行わない。

## コマンド

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report46_route12_final/formal.py

# 設定検査のみ。GPU/訓練/Run生成なし。
$PY -B "$ENTRY" --dry-run

# 上限付き8曲線の開始。長期の推奨・採否はReport46の実測判定に従う。
$PY -B "$ENTRY" --curves 8 --horizon-curves 32 \
 --validation-every 4 --checkpoint-every 4 --budget 1000 \
 --reuse-run /data/maejima/log/20261231/MyNet_train/195607

# 比較専用：同じ初期値/探索/データ順、重み固定。
$PY -B "$ENTRY" --curves 8 --horizon-curves 32 \
 --validation-every 4 --checkpoint-every 4 --budget 1000 \
 --learn none --diagnostic --reuse-run /data/maejima/log/20261231/MyNet_train/195607

# RUNはこの入口で作成した同じRun。ソース/config/環境の不一致は拒否する。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS
$PY -B "$ENTRY" --run-root "$RUN" --resume

# 正式延長のCLI仕様。未承認で実行しない。GO判定とGPU割当に従う。
$PY -B "$ENTRY" --run-root "$RUN" --resume --curves 32 --budget 3000

DEV=development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df
$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate \
 --checkpoint "$RUN/best.pth" --series "$DEV" --output /absolute/NEW_best_evaluation --budget 240
$PY -B "$ENTRY" --run-root "$RUN" --mode infer \
 --checkpoint "$RUN/best.pth" --input-ply /absolute/input.ply \
 --voxel-size 1.75 --peak 1023 --output /absolute/NEW_inference --budget 50
$PY -B "$ENTRY" --run-root "$RUN" --mode plot --output /absolute/NEW_plots
```

開始/再開/評価/推論の実行済み・未実施の区別はReport46の検証表を参照。CLIの存在を実形状への汎化実証と混同しない。旧Runは旧入口/保存revisionで実行する。

## ログと採用

新規Runは実JST日時の`/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/`。`--log-root`か`ROUTE12_LOG_ROOT`で変更できる。resumeは同じRunへ追記する。元の9 PNG、Episode/Module/Action CSV、元の各9点のphysical/Plan/復号hash、主目的/補助/clip後勾配を維持する。Scorer群の実効LRはsecondの第2groupを記録する。PG値をBDそのものと説明しない。

bestは探索なし開発平均で両軸初期非劣化かつ統合BD改善したモデルのみ。初期/best/最終、全系列別の悪化も残す。独立Testを選択に利用しない。祖先の全学習履歴、未知系列汎化、複数seed、個別寄与、権利、論文編集は未確認または別作業である。

## 最終判定（更新）

全5比較の8曲線を完了した。新学習4方式はいずれも探索なし開発D1/D2が初期より悪化し、正式長期訓練は**NO-GO**。上記設計・コマンドの存在を推奨設定や達成済み性能とは扱わない。確定結果は`Report46.md`、実行可否と検証範囲は`FINAL_COMMANDS.md`を優先する。既存best8は比較専用で、新規初期化・教師・途中置換には使用していない。ただし現初期値は歴史的Route10標準16更新を継承しており、ランダム初期ではない。
