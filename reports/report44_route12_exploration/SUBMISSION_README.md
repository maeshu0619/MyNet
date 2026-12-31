# Report44：提出用の実測9点BD共同学習

入口は本ディレクトリの `formal.py`。Report43/44のNetwork・候補生成・合法性・Plan合成・実測BD/RB更新を使い、ログと監査を追加する。False/Route10/half/shared/joint/従来full経路のソースを変更しない。過去Runは保存revisionで実行し、古いCheckpointをこの入口へ黙って移さない。

## 固定する設計と推奨設定

前処理644,062要素のうち、有効な508,102要素（78.8902%）を全期間学習対象とする。Root未使用672と観測別モード135,288は固定。外部Codec・参照モデル・bufferは別集計。基本6群、追加Actor Core/Residual/Scorer、観測head/Amount/Where/Encoder/Adapterを維持し、特定性能へ合わせるための重み置換や途中固定を行わない。

1 Episode=1曲線=同一重みの9量子化条件=9 Training Steps。最大1共同更新ラウンド/Episode（first/second/observerのAdamWを最大各1回）。正式な最初のRunは **32 Episode・288 Training Steps・horizon32・Validation8曲線ごと**を推奨する。これは実証済み8/16曲線と同じ減衰を保つ上限付き設定で、32曲線の性能達成は未確認。16曲線は8曲線を上回らないため、根拠なく64/128へ伸ばすことを推奨しない。長期訓練は利用者が開始する。

|項目|設定|
|---|---|
|訓練|宣言済みloot1102/redandblack1650/david0054の巡回、seed247|
|学習範囲|observer-stage full / learn jointを全期間維持|
|初期epsilon / floor|0.26 / 0.08|
|探索温度|base初期1.0、減衰後0.7230769。Where実温度は初期logit spread/Amount等に条件付き|
|連続Amount標準偏差|初期0.04、減衰後0.0226923、倍率1.0|
|減衰|cycle c（0始まり）に t=min(1,c/16), z=(1+cos(pi t))/2, epsilon=.08+.18z。16曲線完了後、curve17以降floor|
|共通条件付きnoise|f=(.08+.18z)/.26, T=.6+.4f, sigma=.015+.025f。頻度と幅を分離|
|学習率|基本1e-5、追加1e-4、観測head1e-5、Adapter/Encoder各1e-6|
|Optimizer / clip|3 AdamW、Weight Decay0、モジュール別norm clip1|
|主目的|実Codecのmain+side bits、元GT復号D1/D2、9点strict Akima BD。PCHIPも保存|
|補助|基本KL0.10、追加KL0.02、観測KL0.01、Scorer Huber0.15/Ranking0.04|
|無効曲線|全点と理由を保存し更新前停止。補完・都合のよい点の除外なし|

\[
J_{BD}=(B_{D1}+B_{D2})/4+\max(B_{D1},B_{D2})/2,
\quad L=L_{BD-PG}+L_{KL}+0.15L_{Huber}+0.04L_{rank}.
\]

非微分なCodecを通した通常の逆伝播ではない。同一方策の全9点を測定し、量子化条件別の反実仮想信用と実試行prefixのlog確率からPGを構成する。追加Actorは提案に条件付けた採択コインを、候補ごとの非線形9点BDを評価して平均化する。Scorerは実測BD利得による教師学習で、PG更新と区別する。固定prior/訓練用初期方策参照とKLの詳細はReport43/Report44を参照。過去のlog確率の無条件Replayはしない。目標BD数値や保存最良Planを訓練へ入力しない。

## 開始・再開

```bash
cd /home/maejima/MasterEx/myNet
PY=/home/maejima/miniconda3/envs/myOA/bin/python
ENTRY=reports/report44_route12_exploration/formal.py

# 設定と生成予定先のみ表示。訓練/Codec/Run作成はしない。
$PY -B "$ENTRY" --dry-run

# 利用者が開始する32曲線の推奨設定。GPU割当とhybrid適格性を先に確認する。
# CLI/CPUの短期疎通と、32曲線の性能実証は別である。
$PY -B "$ENTRY" --log-root /data/maejima/log \
 --curves 32 --horizon-curves 32 --validation-every 8 --checkpoint-every 8 \
 --series loot,redandblack,david --seed 247 --epsilon .26 --epsilon-floor .08 \
 --temperature 1 --amount-sigma-scale 1 --budget 3000
```

新規RunはJSTの実時刻から `/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS/` を予約し、開始時に `ROUTE12_RUN_ROOT` を表示する。同一秒の衝突時は次の実時刻まで待ち、既存Runを再利用しない。`--log-root` / `ROUTE12_LOG_ROOT` で親を設定可能。`--run-root /absolute/NEW` で明示する場合も既存ディレクトリは拒否する。

```bash
# RUNは表示された同じRunの絶対パス。保存設定/Backend/探索/horizon/LRを復元する。
RUN=/data/maejima/log/YYYYMMDD/MyNet_train/HHMMSS
$PY -B "$ENTRY" --run-root "$RUN" --resume

# 上限付き診断の累積到達点だけを増やす場合。
$PY -B "$ENTRY" --run-root "$RUN" --resume --curves 32
```

resumeは同じsource・実行環境を要求し、明示的なepsilon等の変更を拒否する。`--curves`は累積到達点、horizonは不変。初期モデル/Optimizer/RNG/観測参照/EMA/完了曲線を復元し、未完曲線の古いlog確率を使わない。consoleは追記し、日付が変わってもRunを移動しない。新規の日付・Runへ分岐する場合は新規訓練として扱う。

CPU短期診断は `--cpu-diagnostic --diagnostic --curves 2 --validation-every 0` 等を明記する。Validation無効を正式なbest選定と呼ばない。CPUとhybridは別の物理契約で、Backendを変えてresumeしない。他ユーザーGPU使用中はCPU診断だけを行う。

## Validation・best・任意PLY・再描画

```bash
DEV=development/8i_longdress_longdress_vox10_1301_59162967,development/8i_loot_loot_vox10_1152_9f7fd7c6,development/8i_redandblack_redandblack_vox10_1602_ea4dfeb0,development/8i_soldier_soldier_vox10_0687_7a2d41df

# same-revision Run。Backend等の保存設定も自動復元する。
$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate \
 --checkpoint "$RUN/latest.pth" --series "$DEV" --output /absolute/NEW_validation --budget 240

$PY -B "$ENTRY" --run-root "$RUN" --mode evaluate \
 --checkpoint "$RUN/best.pth" --series "$DEV" --output /absolute/NEW_best_evaluation --budget 240

$PY -B "$ENTRY" --run-root "$RUN" --mode infer \
 --checkpoint "$RUN/best.pth" --input-ply /absolute/input.ply \
 --voxel-size 1.75 --peak 1023 --output /absolute/NEW_inference --budget 50

# 保存JSONだけから指定PNG/CSVを再生成。Codecも訓練も行わない。
$PY -B "$ENTRY" --run-root "$RUN" --mode plot --output /absolute/NEW_plots
```

評価・inferの出力先は必ず未使用。CheckpointはそのRunに所属するものを使う。推論は入力PLY自身から候補を生成し、外部正解Plan/教師法線/9点GT品質による事後選択を行わない。`inference/edited_integer.ply` は量子化後整数座標であり、逆量子化済み物理座標ではない。peakは入力スケールに合わせる。未知の実形状への汎化性能は別途実証が必要。

## 記録とPNG

`submission.json`、`config.json`、`sources.json/source_snapshot`、`runtime_guard.json`、`provenance.json`、`console.log`、`execution_history.jsonl`を保持する。

`initial/latest/best.pth`、定期`curve_NNNNNN.pth`を分離。bestは探索なし開発4平均でD1/D2双方が初期非劣化かつJ改善した場合だけ更新する。初期bestは初期モデル。各系列の悪化も記録し、Testを選定に使わない。診断のValidation無効時はbestが初期のままである。

`curve_*.json/history.json`は実測点・物理hash・全損失・主目的/補助/総/clip後勾配・LR・実更新・時間・Actualを保持する。`Episode_metrics.csv`はEpisode番号、完了Training Step、Optimizer共同更新数、実際の全曲線Lossを1観測として保存する。`Action_counts.csv` と `Module_updates.csv` は操作群・モジュール別の監査表。観測Add/Adjustの潜在試行数と、基本/追加の選択回数は区別する。選択回数を直接のVoxel編集数とは呼ばない。

Episode終了時に以下を更新する。横軸は9,18,27,…の実完了Training Step。9個の架空PG Lossを作らず、欠測Validationを補完しない。

- `Loss.png` / `Loss_components.png`
- `Training_BD.png` / `Training_BD_Objective.png`
- `Validation_BD.png` / `Validation_BD_Objective.png`
- `Exploration.png` / `Action_distribution.png` / `Parameter_updates.png`

PNG/CSVは一時ファイルを検証してから原子的に置換する。異常時に直前の正常ファイルを残す。総Lossは実際の `pg+aux+.15*Huber+.04*ranking`。Huber/Rankingのraw値と重みを区別する。主目的/補助勾配は独立のautograd監査であり、監査用の追加損失やOptimizer更新は行わない。

## 提出・制限

実証済み短期性能と現時点の判定はReport44を参照。32曲線/−5%達成や新規hybrid適格性を達成済みと扱わない。第三者環境、祖先モデル履歴、公開権利、論文本体修正などの未達は `02_issue_plan.csv` / `DEPENDENCIES.md` に残す。全97件を完全解決したとは報告しない。

過去のReport43/44 full-BDログを指定9 PNGへ再描画する場合（新規Codec/訓練なし）:

```bash
$PY -B reports/report44_route12_exploration/replot_history.py --run-root /absolute/old_full_bd_run --output /absolute/NEW_old_plots
```

CPU条件の見積もりは32曲線で約8.63時間（学習・定期開発・過去のcold初期評価を合算）。競合等を含め9–13時間程度を確保する。hybrid時間は今回新規測定していない。最終GPU適格性・第三者可搬性等の制限をReport44/DEPENDENCIESで確認する。
