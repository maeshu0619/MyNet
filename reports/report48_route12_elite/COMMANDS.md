# 実装CLIと実行範囲

**従来best置換の正式長期訓練はNO-GO。以下は承認後の追加研究用コマンドであり、約−4%/−5%の性能実証済みコマンドではない。自動実行していない。** 試作入口とRunを混ぜない。現段階の最終候補は複数状態の実測教師をまとめる `train_batched.py`、対照は単一状態版 `train_final.py`。採否の実測値はReport48参照。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report48_route12_elite/train_batched.py

# 構文・設定のみ。実行済みdry-runはbatched64_dry_run.json。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --dry-run \
  --series loot,redandblack,david --horizon-curves 64 --curves 16 \
  --observer-stage full --seed 247 --budget 3000 \
  --validation-every 4 --checkpoint-every 4 \
  --epsilon 0.60 --epsilon-floor 0.08 \
  --elite-observer-updates 1 --elite-head-updates 32

# 承認後の新規研究Run。前処理は未学習constructorから。旧bestを初期化に使わない。
# 予定64曲線=576 Training Stepsを宣言し、まず16曲線=144 Stepsで停止する。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" \
  --series loot,redandblack,david --horizon-curves 64 --curves 16 \
  --observer-stage full --seed 247 --budget 3000 \
  --validation-every 4 --checkpoint-every 4 \
  --epsilon 0.60 --epsilon-floor 0.08 \
  --elite-observer-updates 1 --elite-head-updates 32
```

初期化は引数 `--initial-checkpoint` を持たず、新規モデル。Codecのみ既存固定重み。固定教師からの誘導はない。ε/温度/Amount sigma、LR、KL、教師line searchをREADMEで公開しており、教師や参照の存在を隠さない。

`--reuse-run /absolute/completed_RUN` を加えられるが、物理cacheのみ。初期重み・学習済み特徴・行動教師bankを旧Runから取り込む引数ではない。異なるNative/品質契約のcacheは再利用しない。

```bash
# 開始時に表示された実Runへ置換する。架空の日時をそのまま指定しない。
RUN=/absolute/path/to/the_new_run

# 同一入口・同一ソース・同一horizonで再開。まず宣言済み16曲線まで。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --run-root "$RUN" --resume --mode train \
  --curves 16 --budget 3000

# 開発結果と残り時間を確認して承認後にだけ延長する構文。
# horizon8の診断Runを64へ変更してはいけない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --run-root "$RUN" --resume --mode train \
  --curves 64 --budget 3000

DEV=development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df

# NEWの出力先を指定。訓練が同じRunを使用していない時に実行する。
# teacher bankはevaluate/inferで使わない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --run-root "$RUN" --mode evaluate \
  --checkpoint "$RUN/best.pth" --series "$DEV" \
  --output /absolute/NEW_best_evaluation --reuse-run "$RUN" --budget 300

# 任意PLY。input GT法線・正解Plan・旧教師は渡さない。
# CLIは存在するが、新GPU入口での物理推論結果を実測するまでは検証済みと呼ばない。
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  "$PY" -B "$ENTRY" --run-root "$RUN" --mode infer \
  --checkpoint "$RUN/latest.pth" --input-ply /absolute/input.ply \
  --voxel-size 1.75 --peak 1023 --output /absolute/NEW_inference --budget 30

"$PY" -B "$ENTRY" --run-root "$RUN" --mode plot --output /absolute/NEW_plots
```

実際のCPU比較・GPU比較は違うNative契約で保存してある。`train_guarded.py --cpu-diagnostic`をCUDA Runのresumeへ使わない。`train_final.py`のRunも`train_batched.py`へ途中変更しない。ソースmanifestの不一致を回避するための無効化は禁止。

既存の約−4%と同等のモデルへ置き換えるには、探索なし開発D1/D2双方の比較、固定対照、安定性、独立Test、第三者再現性の追加確認が必要。最良Checkpoint保存は探索なしの開発評価に限る。Lossや探索中の一時的に良い曲線ではbestを更新しない。
