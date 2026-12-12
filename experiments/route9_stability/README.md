# Route9 Stability

Route9 Onlineを対照とする独立経路。既存のRoot、分散Prune、11_fine_plus、top_existing、Native Codecと凍結42.pthを再利用する。実行先の `protected/` に検証済み依存重み・署名を保存する。`train.py --test_route 9` と既存Onlineの起動経路は保つ。

## 機構

- 採点器はD1/D2別の回帰と同一状態内の順位損失を組み合わせられる。構造特徴の有無を分ける。採択には両軸の予測コストの悪い側と、非負の校正オフセットを使う。固定閾値0.04は引き下げない。校正用の訓練形状は事前学習から外し、正式Validationや独立Testを校正に使わない。
- `spread` の実行可能集合はAmountのサンプル前に決める。間隔2を満たす座標パリティ群、境界を残すセル、実X0コストの上限から選ぶ。選択した中心は実編集にも含める。ほかの操作で要求Amountを実現できなければ、失敗を明示して編集前のPlanを返す。失敗に測定されたfallbackの報酬とActorの失敗コストはログで分ける。
- ActorはFamily・Amount・Where・配置潜在変数の対数確率を記録する。同一状態から独立に採った他サンプルをbaselineとし、過去のAdvantage RMSで正規化する。Phase 3の配置標準偏差に下限を設ける。初期広域探索を保持しつつ、条件を満たすと訓練済み成功Planの条件を4更新に最大1回再訪する。成功Plan開始の回は全置換の `spread` をマスクし、基準から開始する回に全置換の探索枠を残す。
- 真のPSNR範囲外は、候補とアンカーのどちらのどの指標かを記録する。採点器の教師から外す。Actor向けの探索ペナルティはActual報酬と別に記録する。
- 推論はネットワーク採点を最大2巡行い、Teacher RDO・GT復号品質・候補の実符号化で選び直さない。公開選定は固定・開発の全4指標が保護済みより非劣化で、1指標以上の実証改善を求める。

## 長期訓練

```bash
cd /home/maejima/MasterEx/myNet
set -o pipefail
PY=/home/maejima/miniconda3/envs/myOA/bin/python
AUDIT=/data/maejima/log/independent_experiments/route9_stability_20261212
RUN=/data/maejima/log/independent_experiments/route9_stability_long_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN"

"$PY" -B -m experiments.route9_stability.run train --run "$RUN" \
  --warm-actor "$AUDIT/audit/snapshot/last.pth" \
  --init-scorer "$AUDIT/scoring/rank_full.pth" --scorer rank_full \
  --packing legal --actor-update stable --curriculum paired \
  --updates 128 --seed 424 --actor-lr 0.00035 --value-lr 0.0008 \
  --exploration 0.30 --broad-floor 0.06 --start-phase 1 \
  --steps-per-episode 16 --save-every 16 --validate-every 128 \
  --actual-budget 900 --validation-budget 160 2>&1 | tee "$RUN/terminal.log"
```

新規で256または512更新を行う場合は、開始コマンドの `--updates`、`--actual-budget`、`--validation-budget` を変更する。Actual上限は累積件数。初期化済み構成を再利用するときは同じ `RUN` を指定し、seedや探索率などは保存済み設定から復元する。

```bash
"$PY" -B -m experiments.route9_stability.run train --run "$RUN" \
  --resume "$RUN/last.pth" --updates 256 --validate-every 128 \
  --actual-budget 1500 --validation-budget 320

"$PY" -B -m experiments.route9_stability.run train --run "$RUN" \
  --resume "$RUN/last.pth" --updates 512 --validate-every 128 \
  --actual-budget 2500 --validation-budget 640
```

学習設定の対照は別出力に分ける。`--scorer huber`、`--scorer rank_basic`、`--scorer local_rank` は、対応する事前学習checkpointを用いるか初期化指定を外す。`--packing legacy`、`--actor-update legacy` は旧方式の比較スイッチ。`--curriculum legacy` は再訪スケジューラを外す選択肢で、Phase移行自体は本経路の実測ゲートを使う。

## 正式評価・グラフ・推論

```bash
"$PY" -B -m experiments.route9_stability.run evaluate --run "$RUN" \
  --checkpoint "$RUN/last.pth" --group both --validation-budget 640
"$PY" -B -m experiments.route9_stability.run plot --run "$RUN"
"$PY" -B -m experiments.route9_stability.run select --run "$RUN"
"$PY" -B -m experiments.route9_stability.run infer --run "$RUN" \
  --release "$RUN/selected.json" \
  --input /data/maejima/data/ground/8i/loot/loot_vox10_1195.ply \
  --voxel-size 1.75 --output "$RUN/inference_loot_175"
```

比較試験のcheckpointを明示するには、推論の `--release` を `--checkpoint "$RUN/steps/000128.pth"` に置き換える。公開選定の採否とは別。訓練中の別プロセスで検証する場合は、別の `--run` と変更されないstep checkpointを指定する。

`training.jsonl` に候補ごとの確率・予測・Actual・採択・Regretを保存する。端末と `monitor/console.log` にEpisode・Step・秒数・Actual件数を毎更新出す。Episode終了時のCSVと縦並び図は `training.csv`、`episodes.csv`、`progress.png`、`episode_losses.png`。定期評価後に `validation.csv` も更新する。RNG・Optimizer・探索履歴・Archive・再訪位置は `last.pth` に保存する。

## 今回の比較

- `scoring` は旧128更新の254件を実測値に照合し、訓練形状単位の3分割で回帰・順位学習・特徴量・リスク校正を比較する。
- `diagnostic` は固定された訓練形状と幅で、同じ重みから旧生成・合法化のみ・探索分散の変更・有望Plan開始を比較し、限定数の候補をActualで測る。正式評価とは別の診断。
