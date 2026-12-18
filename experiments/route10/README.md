# Route10　8i・MVUBのActual自己探索

Route9の公開済みActor64＋採点器64を凍結した起点とし、X3～X6の単一残存子を対象とした合法な整数移送を学ぶ。既存X2の空きX1への移送と、Rootが支持する空きX2の活性化を別のFamilyとする。ActorはFamily、階層、Source、Destination、Amount、Placementを選び、複数の競合しない移送を逐次組む。Placementは同じ受け皿X3内でNativeのX2占有が変わる場合に学習する。合法性と近傍探索範囲は決定的な制約。全座標の自由生成は対象外。

Actual報酬は無編集GTの同品質レートに対する各軸の対数差を計算し、凍結Route9との差の悪い軸を負号で返す。範囲外の標本は別ラベルと罰則で扱う。確定長と直接SRから、接近誤差、被覆不足、法線方向のずれを計算する。採点器は二軸のActual利得の品質残差を学習する。推論では候補を最大2件へ絞り、採点器の低い軸がKeepの得点0を超える場合に編集し、選択確定後にActualを行う。

## 開始・再開・評価

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA

# 日付別runを自動発行し、端末に保存先を表示
python -B train.py --test_route 10 --episodes 100 --steps-per-episode 16

# 先に小規模パイロット。探索スケジュールは長期用と分けられる
python -B train.py --test_route 10 --episodes 8 --steps-per-episode 16 --schedule-steps 128 --validate-every 2

# 512更新を予定し、まず256更新で途中評価。探索の日程は全512更新を基準にする
python -B train.py --test_route 10 --episodes 16 --steps-per-episode 16 --schedule-steps 512 --validate-every 2

# 初回に表示されたrunを指定。episodesは通算の上限
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/表示されたrun名
python -B train.py --test_route 10 --resume --run-root "$RUN" --episodes 32

# 全9系列・各9点。AkimaとPCHIPを両方保存
python -B train.py --test_route 10 --mode evaluate --run-root "$RUN" --group allseries --output "$RUN/eval_allseries"

# 旧固定・開発Validation。独立した出力先を指定
python -B train.py --test_route 10 --mode evaluate --run-root "$RUN" --group fixed --output "$RUN/eval_fixed"
python -B train.py --test_route 10 --mode evaluate --run-root "$RUN" --group development --output "$RUN/eval_dev"

# Actorと採点器の寄与を同じ2候補枠で比較
python -B train.py --test_route 10 --mode evaluate --run-root "$RUN" --ablation --series david sarah --output "$RUN/eval_ablation"

# 登録済みフレームへの単点推論と確定済みPlanの符号化
python -B train.py --test_route 10 --mode infer --run-root "$RUN" --series sarah --width 3 --output "$RUN/infer_sarah"
python -B train.py --test_route 10 --mode plot --run-root "$RUN"
```

既定は `--objective hybrid`、学習率0.008、初期探索率0.45、4更新に1度の順位用追加候補、5 Episodeごとの内部Validation。 `--objective pg` と `--objective pairs` はActorの目的関数を差し替える。 `--cached-train` を指定すると既測定の学習用3フレームへ絞る。 `--budget` は同じrunにおける新規Actualの通算上限で、追加する場合は再開時に指定できる。新規runで `--schedule-steps` を省略すると `--episodes × --steps-per-episode` に探索日程が合う。探索日程は保存され、再開時のEpisode上限の変更では動かない。先に停止してから延長する予定なら、開始時に `--schedule-steps` で最終の予定更新数を指定する。

既定の計測対象は元の研究ロスターに固定され、内部Validationの平均は厳格評価が成立した系列だけで算出する。既定の分割に独立Testのフレームは含まれない。旧固定・開発Validationは別コマンドの比較専用。ricardoの基準側での非単調性は保持し、厳格評価と参考積分値を区別する。

`MyNetwork_train.txt` と `training.csv` は毎更新、`episodes.csv` と縦並びの図はEpisodeごとに保存する。 `validation.csv` は実測した更新時点だけを記録する。 `latest.pth` は再開用、`episode_*.pth` は各Episodeの保存版、`best_research.pth` は内部で比較できた系列に基づく試験用である。すべて有効で両軸の採用条件を満たす場合にのみ `best.pth` を保存する。既存のRoute9公開Checkpointを入れ替える処理はない。

Route1と同じ `YYYYMMDD/MyNetwork_train/SparsePCGC/` 直下から、`HHMMSS_route10.txt`、`HHMMSS_route10_step_loss.png`、`HHMMSS_route10_epi_loss.png`、`HHMMSS_route10_training.csv` を開ける。各ファイルは実行フォルダ内の同じ記録を参照し、Episode終了時に図が更新される。既存runは `--mode plot --run-root "$RUN"` で図の再生成と日付別ファイルの公開ができる。ログのルートは `--log-root` またはRoute1と同じ `--log_root` で指定する。

`RD loss (-reward)` は記録されたRD報酬を符号反転して表示する。値が低いほどその条件でのRD成績が良く、評価範囲外のペナルティも反映する。Step図は生データと16更新移動平均を併記する。形状・幅・探索率が変わるため、Checkpointの性能は固定したフレームと幅を使うValidationのD1/D2で確認する。

`HHMMSS_route10_total_loss.png` はOptimizerに渡した全体損失だけの図で、生値と16更新移動平均を示す。方策勾配項はAdvantageと選択確率に依存するので、全体損失の上下と実測RD性能は別々に読む。

`--objective replay` は試験用の順位学習。実測で良否が確認できる全状態の順位損失を等重みで平均し、同じOptimizer更新へ入れる。順位は同じフレーム・Voxel Sizeの中で比較する。過去の行動は順位学習に用い、方策勾配にはそのStepで実際に選んだ行動を使用する。`replay` の既定学習率は0.003。通常の既定は `hybrid` で、再開では保存済みの目的関数と学習率を復元する。`replay` の評価は独立した新規runで行う。

広域探索の比較には新規runで `--curriculum coverage` または `--curriculum spatial` を指定できる。どちらも既定の初期探索率0.65と温度1.50から徐々に下げ、後半は成功候補近傍を優先する。`coverage` は試行の少ない移送元に、`spatial` は試行の少ない空間領域に探索確率を多く配る。どちらも合法候補からサンプルし、その混合確率を方策勾配に使用する。従来方式 `legacy` が既定である。保存済みrunを再開すると、そのrunの探索設定を復元する。

`--reuse-run` は同一版のRoute10から測定結果とプレビューを読み取り専用で再利用する。最新checkpointの履歴からCSVを復元するので、途中停止後も保存された更新だけが残る。別設定を検証する際は新規runを使用する。

## 短期試験からの再開

最新の検証済みrunは `/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified`。この短期runは `--cached-train`、幅3、8 Step/Episode、予定16更新で固定した診断用である。長い探索日程と複数幅で試すには新しく128更新のパイロットを開始する。標準の新規runは8学習フレームを使う。

本実装の再開Checkpointは `optimizer_version=2`。暫定試験のCheckpointは評価用として読み込める。学習済み評価の結果は推論で採択を凍結した時点のcheckpoint SHA-256で追跡できる。 `--retention-ablation` は初期Actorの候補1件と学習Actorの異なる候補1件を比べる追加診断。

短期runの `best_research.pth` は内部Validationで比較した8更新版。固定・開発Validationを完了したのは16更新版で、以下の明示指定で再現する。

```bash
RUN=/data/maejima/log/20261219/MyNetwork_train/SparsePCGC/001400_route10_verified
CP=/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth
OUT=$(mktemp -d)/route10_infer
python -B train.py --test_route 10 --mode infer --run-root "$RUN" --checkpoint "$CP" --series sarah --width 3 --output "$OUT"
```

128更新は幅3の短期実測に基づく単純換算で約7分。1600更新は約90分。異なる形状・幅の準備、Validation、GPU待機によって実時間は増える。保存再開、短期訓練、厳格BD-rate、系列別の未達要因は [実験レポート](/data/maejima/log/independent_experiments/route10_20261218/REPORT.md) に示す。
