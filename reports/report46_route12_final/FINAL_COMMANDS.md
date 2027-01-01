# Report46：実装済みCLIと実行判定

**正式長期訓練はNO-GO。推奨できる成功設定は得られていない。** 下記の開始コマンドは上限付き試験の再現用であり、目標性能や安定収束の推奨ではない。Report44/45 best8を初期値や教師へ使用しない。現初期値は過去Route10標準16更新モデルと42.pthで、既存能力を継承する。歴代best全てを初期値禁止に含める場合、この初期値も再確定が必要。指定初期値を変更する未実装引数は提示しない。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report46_route12_final/calibrated.py

# 設定表示のみ。訓練を開始しない。
$PY -B "$ENTRY" --dry-run --curves 8 --horizon-curves 32 --validation-every 8 --scorer-steps 8

# Dの上限付き試験を再現する開始構文（実行済み設定だが性能悪化のため未推奨）。
# 初期値条件を確認するまで実行しない。新しい日時Runを作成する。
$PY -B "$ENTRY" --curves 8 --horizon-curves 32 --validation-every 8 \
 --checkpoint-every 4 --epsilon .26 --epsilon-floor .08 --temperature 1 \
 --amount-sigma-scale 1 --scorer-steps 8 --budget 1000 \
 --reuse-run /data/maejima/log/20261231/MyNet_train/195607

# 同じRunで中断から復元。実行済み上限8を越えて無断で延長しない。
RUN=/data/maejima/log/20270101/MyNet_train/003649
$PY -B "$ENTRY" --run-root "$RUN" --resume --curves 8

DEV=development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df
$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate --checkpoint "$RUN/best.pth" \
 --series "$DEV" --output /absolute/NEW_best_evaluation --reuse-run "$RUN" --budget 240

$PY -B "$ENTRY" --run-root "$RUN" --mode infer --checkpoint "$RUN/latest.pth" \
 --input-ply /absolute/input.ply --voxel-size 1.75 --peak 1023 \
 --output /absolute/NEW_inference --budget 50

$PY -B "$ENTRY" --run-root "$RUN" --mode plot --output /absolute/NEW_plots
```

A/Bは`formal.py`、D/Eは`calibrated.py`、Fは`cost_sensitive.py`で実行する。違う入口を使ったsource guardの不一致を無視しない。Fの実CLI復元とlatestによる4096点PLY推論は実行済み。Aの実CLI復元も実行済み。評価本体は全Runの開発Validationで実行済みだが、上記独立evaluateコマンドによる重複36条件再評価は省略した。新方式のbestは全て初期であり、学習成功の意味ではない。

32曲線への正式な開始コマンドは採否保留とする。horizon32の後半LR/epsilon境界はテスト済みだが、新方式の後半の実測安定性は未確認。初期値の適合、固定対照より良いgreedy BD、後半安定性が確認できた後に曲線数・予算を決める。

ログ例（D）：`/data/maejima/log/20270101/MyNet_train/003649/`。
`Loss.png`は共同更新Loss、性能の主図は`Validation_BD.png`と`Validation_BD_Objective.png`。
CSVは`Episode_metrics.csv`、`Module_updates.csv`、`Action_counts.csv`。追加教師更新はJSONの`scorer_refit`へ別記する。
