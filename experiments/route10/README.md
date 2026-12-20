# Route10　点群圧縮の前処理

Route10は凍結Route9で編集した点群を起点に、整数X0上で複数のVoxelを合法に移送します。Actorが候補を提案し、採点器がD1・D2の予測利得から編集かKeepを選びます。学習の教師にはSparsePCGCで測定した物理総bitsと復号品質を使用します。

| 経路 | 設計と使い分け |
|---|---|
| 標準 `train.py --test_route 10` | 6ヘッドActorが移送先や編集量を段階的に選択。確定符号量と直接SRの幾何特徴で最大2候補を採点。既定の学習は方策勾配＋順位・保持損失。正式な最良数値はこの経路の16更新Checkpoint。 |
| 完成Plan版 `train.py --test_route 10 --plan-policy` | X2～X7の整数移送を1・2・4件組んだ合法な完成Planを用意。Actorは実測利得のペア順位学習、採点器はD1/D2の二軸Huber回帰。下記設定では上位2候補のSOPA確定長を採点に使用。 |
| 候補選択の試験版 `python -m experiments.route10.selection_run` | 上位2枠や誤採択を重視した損失を比較。`--selection` で `baseline`、`actor`、`scorer`、`joint` を切り替える。正式採用は見送り。 |

## 完成Plan版を開始・再開する

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA

# 5 Episode × 100 Stepまで学習。探索日程は1000 Stepを予定
python -B train.py --test_route 10 --plan-policy \
  --native-backend cpu --reference-gain --exact-rate \
  --episodes 5 --steps-per-episode 100 --schedule-steps 1000 --validate-every 1

# 起動時に表示された実行フォルダを設定し、通算10 Episodeまで延長
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実行フォルダ名
python -B train.py --test_route 10 --plan-policy --resume --run-root "$RUN" --episodes 10

# 停止後の内部Validationと図の再生成
OUT=$(mktemp -d)/eval_internal
python -B train.py --test_route 10 --plan-policy --mode evaluate \
  --run-root "$RUN" --group internal --output "$OUT"
python -B train.py --test_route 10 --plan-policy --mode plot --run-root "$RUN"
```

更新数は `--episodes × --steps-per-episode`。`--validate-every` は内部9点評価のEpisode間隔で、`0` は無効です。再開時は `latest.pth` からOptimizer・乱数・学習設定を復元し、開始時の探索日程とEpisode長を使います。旧16 Step/Episodeのrunを再開するときも保存済みの16が適用されます。新規Actualの通算上限は `--budget` で指定できます。

ログは `/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/` に保存します。`training.csv` と `MyNetwork_train.txt` はStepごと、`episodes.csv` と `total_loss.png` はEpisode終了時に更新します。完成Plan版を100 Step/Episodeで起動すると、500 Step時点の訓練図はEpisode平均5点です。`validation.csv` は実測した評価時点の記録です。

候補選択の試験版で同じ設定を使う場合は、先頭を `python -B -m experiments.route10.selection_run --selection scorer` に置き換えます。再開・評価・作図でも同じモジュールを使い、その試験版で作成したrunを指定します。 [短期対照の結果と再開例](/data/maejima/log/independent_experiments/route10_selection_20261220.t3JRAv/REPORT.md)

## 保護済みの最良Checkpoint

系列別の論文表は [bd_rate_best.tex](bd_rate_best.tex) にあります。標準Route10の `route10_000016.pth` を使った全9量子化条件の実測値です。固定ValidationのAkima D1/D2は −3.431876%／−4.069209%、開発Validationは −3.536262%／−4.406932%。 [Checkpointと正式評価の台帳](/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/manifest.json) · [系列別Akima・PCHIPの元データ](/data/maejima/log/independent_experiments/route10_20261218/bd_results.csv)

```bash
# 標準Route10を新規訓練する場合の例
python -B train.py --test_route 10 --episodes 8 --steps-per-episode 16 --validate-every 2

# 保護済みCheckpointの系列別評価を独立したフォルダで再現
REF=/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified
CP=/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth
EVAL=$(mktemp -d)
cp "$REF/config.json" "$EVAL/config.json"
python -B train.py --test_route 10 --mode evaluate --run-root "$EVAL" \
  --checkpoint "$CP" --reuse-run "$REF" --group allseries --output "$EVAL/allseries"
```
