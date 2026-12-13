# Route9 Integrated

Route9 Selectorの採点器とStabilityの合法な候補生成Actorを統合する独立ランナー。既存 `train.py --test_route 9` は従来経路のまま。統合版は `experiments.route9_integrated.run` を使う。

```text
点群・量子化幅 → 凍結Root・top_existingのPlan
  → 旧Selector同等の決定的候補集合 → D1/D2採点 → 基準保持または1候補を適用
             ↑
  訓練時のActual ← Stability Actorの確率的合法候補 → 方策勾配・採点器の学習
```

更新0は旧SelectorのActor、採点器の全パラメータと特徴正規化、校正、0.04の採択マージンを読み込む。採点・推論は既存Selectorへ互換形式で渡す。配備候補は既存最大2とActor提案最大2、基準から8 X2セル以内。推論では既存のNative特徴観測と最終Planの符号化を使う。訓練と採点は幅1.25、1.5、1.75、2.25、2.5、3.0。正式Validationは全9点。

Actorの独立抽選を実測し、同じ状態の他の抽選をbaselineにする。非法な生成は実行せず罰則を記録し、補間範囲外は採点器の教師から外す。広域探索はActorが学習し、採点器は配備候補と配備範囲の実測候補から回帰・順位を学ぶ。初期リプレイは署名を照合した訓練bank。Actorと採点器のAdamWは独立し、統合時に新規作成する。再開時は両方の状態を復元する。

## 128更新の開始と256・512更新への再開

以下を同じターミナルで実行する。`--updates` は累積更新数。`--actual-budget` と `--validation-budget` は用途別の累積新規符号化上限。学習率・seed・探索設定は新規runで指定し、再開時はcheckpointにある設定を使う。

統合版のログは、Route1と同じ `/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/` から開ける。起動時に日付フォルダ・端末ログ・実保存先を表示する。`--run` 省略時の新規訓練はこの日付フォルダに保存する。下の例のように `--run` を指定した場合、実データは指定先に保存し、日付フォルダに参照リンクを作る。日付フォルダからは個別の `*_route9_integrated.txt` や `*_epi_loss.png` も開ける。

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
RUN=$(mktemp -d /data/maejima/log/independent_experiments/route9_integrated_long_XXXXXX)
printf '%s\n' "$RUN"

"$PY" -B -m experiments.route9_integrated.run train --run "$RUN" \
  --updates 128 --seed 309 --actor-lr 0.00015 --value-lr 0.00010 \
  --exploration 0.30 --steps-per-episode 16 --save-every 16 \
  --validate-every 32 --actual-budget 1000 --validation-budget 500
```

128更新後、256更新まで続ける場合。

```bash
"$PY" -B -m experiments.route9_integrated.run train --run "$RUN" \
  --resume --updates 256 --save-every 16 --validate-every 32 \
  --actual-budget 2000 --validation-budget 950
```

256更新後、512更新まで続ける場合。

```bash
"$PY" -B -m experiments.route9_integrated.run train --run "$RUN" \
  --resume --updates 512 --save-every 16 --validate-every 32 \
  --actual-budget 4000 --validation-budget 1700
```

Ctrl+C、SIGTERM、予算到達で停止できる。`last.pth` は確定済みの全更新履歴を保持する。途中で物理評価だけ完了した候補は同じ座標・Codecであればキャッシュを再利用する。過去の特定stepからは新規runへ分岐する。

```bash
BRANCH=$(mktemp -d /data/maejima/log/independent_experiments/route9_integrated_branch_XXXXXX)
"$PY" -B -m experiments.route9_integrated.run train --run "$BRANCH" \
  --resume "$RUN/steps/000128.pth" --updates 256 --cache-from "$RUN" \
  --actual-budget 2000 --validate-every 32 --validation-budget 950
```

## 正式Validation・グラフ・選定

別端末でも `PY` と `RUN` を上と同じ値に設定する。`--checkpoint` を省略すると、その時点の `last.pth` を固定して評価する。訓練中の外部評価は、更新が確定してNative workerが解放されてから実行される。

```bash
"$PY" -B -m experiments.route9_integrated.run validate --run "$RUN" \
  --checkpoint "$RUN/steps/000128.pth" --validation-budget 950

tail -n 30 "$RUN/monitor/console.log"
# 訓練停止後にログと図を再生成
"$PY" -B -m experiments.route9_integrated.run plot --run "$RUN"
ls -lh "$RUN"/training.jsonl "$RUN"/training.csv "$RUN"/episodes.csv \
  "$RUN"/candidates.csv "$RUN"/progress.png "$RUN"/episode_losses.png \
  "$RUN"/validation.csv

"$PY" -B -m experiments.route9_integrated.run select --run "$RUN"
cat "$RUN/selected.json"
"$PY" -B -m experiments.route9_integrated.run infer --run "$RUN" \
  --input /data/maejima/data/ground/8i/loot/loot_vox10_1195.ply \
  --voxel-size 2.25 --output "$RUN/inference_$(date +%Y%m%d_%H%M%S)"
```

`validate` は固定・開発の各4フレーム×9点を使う。Akimaの全4指標が現在の選定値以上で、少なくとも一軸を改善した場合に選定を更新する。PCHIPと各点も `validation/` に保存する。試験重みは推論時に `--checkpoint "$RUN/steps/000128.pth"` で指定する。

`training.jsonl` は1行1更新の生ログ。`training.csv` はStep集計、`candidates.csv` は候補のWhere・Amount・予測・実測・採択、`episodes.csv` はEpisode平均。図は縦並び。途中Episodeは `complete=false` とする。図・CSVの異常は `monitor/plot_errors.log`、NaN・GPU異常・停止時の未確定stepは `last_event.json`。PNGは生成完了時に置き換える。

保存済みrunの日付別リンクを作る場合は `"$PY" -B -m experiments.route9_integrated.run publish-logs --run "$RUN"` を使う。元のログやcheckpointはその場所に残る。
