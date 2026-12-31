# Report37：Route12段階的共同微調整の実装・検証

2026-12-29。Report36の案B＋Dを独立経路へ実装。**正式採用・性能改善の確認は未完了。長期訓練は開始していない。** 以下の検証結果欄を参照し、CLIが実装されたことと正式性能の検証完了を区別する。

## 変更と学習経路

入口は`python -B train.py --test_route 12 --staged-joint-policy`。旧run.pyへの変更はこの明示分岐3行だけ。旧half/shared、Route10、Falseは元の分岐を維持する。新schemaは`route12-staged-joint-v1`。`joint_run.py`はshared runnerの独立複製、`joint_training.py`はshared updaterの独立複製。既存プロセスへ新経路のパッチは適用しない。

- `joint_entry.py`：新プロセスだけでfirst_plannerの判断ヘルパーを差し替える。
- `joint_trace.py`：同一候補・順序・特徴でFine/Top/Prune/Selectorの参照確率を評価。Rootは既存root_distributionのKLを利用。Local Actorは実標本のFamily/Amount/WhereとNormal配置をteacher forcingして初期方策を評価する。連続KLにも現在方策への勾配を保つ。
- `joint_training.py`：基本と後段のPG、Scorer教師、KLを作ってから二Optimizerを更新。段階、モジュールForward訪問、parameter使用要素、登録数、勾配非ゼロ数、更新要素/量を記録。Root未使用672はOptimizerから除外する。
- `joint_run.py`：初期開発評価、段階移行、開発Validation、best/latest/Episode保存、最終開発評価、PNG更新。モデル選択を開発に限定。固定/独立Testは明示的な別評価とする。
- `joint_ply.py`：登録名ではなくPLYから未編集Codec観測を新規構築し、完成Planと編集整数PLY/実ストリームを出力するadapter。PSNR教師、外部正解Plan、Archive、法線は要求しない。入力点数/座標の既存制限は維持。

## 段階と目的

0–10%：後段144残差＋Scorer。10–20%：後段coreも解凍。20–40%：基本Root/Selectorも解凍。40–100%：基本6群と後段core/residual/Scorerを共同更新。観測42/Codecは固定。段階境界と総horizonは保存される。requires_gradだけで実学習と判定せず、分岐被覆と勾配/更新を監査する。

研究目的はOriginal GT基準の最終J(Y)。基本のcost信号はJ(Y)−J(X)、後段はJ(Y)−J(A)（anchor baseline選択時）。更新前EMAを引いたcost Advantage×実標本log確率を最小化する。利得G1/G2/GTも別列へ保存する。Jは既存の二軸log同品質率のmean/max統合であり、単一点JをBD-rateとは呼ばない。範囲外statusも既存outcomeを継承する。

Scorerは実測二軸差のHuber(.15)＋順位(.04)、初段KL .1、後段KL .02が開始設定。基本PGとScorer補助は別の目的/勾配経路。halfの条件付き期待RDを主PGへ混ぜていない。過去経験を無条件の現在PGへ使わない。KLが.05超なら以後LR倍率を半減し、倍率はOptimizerへ保存。自動調整はこの保守的制御のみで、性能改善を保証しない。

固定42は過去625792 parameterの観測モデルに相当し、18270管理群より大きい。完全な現インスタンス総parameter数はなお未確定であり、state要素数を混ぜない。42を固定する理由は性能保持と未解決の原子確率対応・分散問題。全前処理重みを学習しているとは説明しない。

## 検証状況

- `tests_final.log`：15件合格。新規KL/Local連続分布/参照非登録に加え、既存shared、勾配、count metadataの回帰試験。
- CLI helpと全jointファイルの構文確認：合格。
- 厳格cache-only短期：未知の候補でCacheMiss。実測値を捏造せず停止。`cache4.log`。この失敗を性能検証成功と扱わない。
- CPU専用Actual短期：`cpu4.log`と独立RunのCheckpoint/CSVを参照。CPU契約はhybridと異なり正式Route10との性能/時間比較には使わない。CPU/hybrid等価性を今回新規に証明していない。
- 更新0キャッシュ再現：`zero_cache.log`参照。全18条件の正式回帰は未完了。
- 新しい任意PLY adapter：実装済み、今回の完全な未知PLY＋Codec試験は未完了。
- 連続/途中再開一致：旧sharedには証拠あり、新経路の実点群による完全一致は未完了。参照は保護初期から再構築し、Optimizer/乱数/EMA/履歴は既存checkpoint機構で復元する。

旧Run PID1897773とSR workerがGPUを使用中のため、新規GPU Forward/評価は起動していない。CPUは2threadの独立Codec。CPU基準9点の初回準備時間をwarm訓練Step時間と混ぜない。

## 正式評価・採否と残存課題

旧正式4指標（固定−3.431876/−4.069209、開発−3.536262/−4.406932）を保護する。新方式の正式4指標/学習後BD-rateは未測定。新しい学習効果、候補生成改善、−5%到達は主張しない。

次の優先検証：最終コードで4–8更新の実点群監査→同seed凍結/片段/joint対照→探索0の候補/選択/PlanとActual→開発全9点。Day5でjoint継続可否、Day7で正式モデル選定。改善根拠がなければ保護Route10を主結果、half/jointを正しく限定した比較とする。固定/独立Testを使って再選定しない。

追加の不足：任意PLY end-to-end、初期18条件、最終コードでの保存再開、Scorer誤採択/見逃し・順位精度の集計、cold/warm対照、全依存パラメータ集計、祖先42/Root等の完全分割・校正履歴、権利/公開再現性。従って**「正式訓練経路の性能検証まで完成」とは報告しない**。

## 教授97件と論文

`02_issue_plan.csv`は97件の原文/原locatorを保持し実装証拠と未検証事項を追記。計画やCLI実装だけで解決済みに変更しない。本文のVoxel移送/Merge/Restore/合法性/core構造は維持候補。3.4の旧Route8 PG・設定、4章Route8 78更新、5章の別モデル結果は採用実装と実測結果に合わせる必要がある。参考文献/AI規定/類似度/ライセンスはNetwork変更では解決しない。

## コマンドと保存先

実装CLIの開始・再開・評価・任意PLY・plotコマンドは[JOINT_README](../../experiments/route12/JOINT_README.md)。hybrid長期実行例は構文実装済みだが、上記回帰/短期判定後、GPU競合が解消した枠でユーザーが開始する。新しい空Runを指定し旧halfを上書きしない。

独立短期Run：`/data/maejima/log/independent_experiments/report37_joint_cpu4`、`report37_joint_cache4`、`report37_zero_cache`。日付別リンクは起動ログに記録。ソース退避：`sources_before.tar.gz`、既存差分：`git_before.txt`。正式な旧Checkpointは変更しない。


## 追加で完了した検証

1. CPU Actual4更新完了：Step時間230.33/94.83/66.25/12.48秒、新規Actual13/13/3/4（合計33、最初の18基準点等を含む）。実測Jは−.036328/−.034185/−.001774/−.026246。異なる入力/幅の系列なので学習曲線の改善比較には使わない。
2. 初期から4更新後の変更要素：Root7009、Fine1250、Local Actor2258、Selector1010、後段Actor726、Scorer554。Prune/Topは0。`cpu_updates.json`に重み差と全Stepを保存。これにより両段の実更新は確認できたが、未訪問/無勾配のPrune/Topの実効学習を保証しない。
3. 2Episode後の12PNGをPillowでverify済み。
4. loot幅1の更新0は、整数集合、X2、主/side、復号、N0/N1、bits、D1/D2、選択、基本Forward/shortlist等の全15チェックがTrue。`report37_zero_cache_q1/result.json`。幅3はcache miss、全18条件は未完了。
5. 未登録の合成768点PLYを幅1で推論し、`report37_custom_output/edited_integer.ply`と`result.json`を生成できた。正解Plan/法線/PSNRなし。これは入出力・Codec接続のスモーク試験であり、未知実形状のRD汎化やMerge/Restoreを含む幅3の性能試験ではない。

4更新Runは初期実装revision（LR first5e−7/second5e−5、second_baseline=state）。その後Forward監査強化・貪欲Selector回帰修正・既定LR/anchor baselineを反映した最終コードの短期/再開試験を別Run `report37_final_split` / `report37_final_continuous`へ分離した。異なる設定の結果を同一実験として合算しない。


## 最終コードの再開・推論検証と停滞診断

- `report37_final_split`の2＋2更新と`report37_final_continuous`の連続4更新で、model、Optimizer、専用RNG、Torch RNG、Python RNGが完全一致した（`resume_check.json`）。この試験は後述のPrune勾配ガード修正前のrevision。最終コードは主要source hashを照合し、不一致のままの再開を禁止する。
- 最終設定4更新（firstLR1e−5/secondLR1e−4/anchor baseline）のwarm連続時間は20.06/7.55/12.24/3.01秒、新規Actual0。`final_history.json`。最初のCPU cold試験と速度比をNetwork改良効果として比較しない。
- 固定loot/david幅3の2点、探索なし、最大2候補では初期/学習後とも平均J−0.0556088874、Regret0、4候補中両軸改善3、Keep0、選択Plan IDも同じ（`final_probe.json`）。**この短期試験で性能改善は検出されなかった**。現在の測定集合ではScorerが既に事後最良を選ぶので、Scorerの順位損失を下げるだけではさらに改善しない。
- 非ゼロの確率/重み変化と、argmaxの候補内容変化は別である。4更新で境界を越えなかったことを長期失敗とは断定しないが、更新数だけ増やす根拠にもならない。次は固定特徴のMargin/TVと生成候補そのものを測り、候補側に改善余地がある条件へ診断予算を集中する。
- Prune用ラッパーに合法生成器のno_gradを再有効化するガードが欠けていたため修正。周囲がno_gradでも実標本logpへgradが残る回帰試験を追加。これは旧経路の変更ではなく新ラッパーの修正。Prune/Topも学習範囲に入る`report37_coverage4`を別に実行した。
- Forward監査で、通常のnn.Module forward hookだけではActorの直接使用ParameterList残差を数え落とすため、訪問したdistribution headのdelta使用も記録するよう補正。従来ログのActor Forward要素630はcoreのみで、使用された残差を含む完全数ではない。値を加工して既存ログを置換せず、このrevision差を明記する。

正式hybridの全18条件、開発正式9点と学習改善の判定が終わるまで、本経路は実装済みの**実験候補**であり性能検証済み正式版ではない。長期コマンドの実行可能なCLIと、長期訓練を推奨できる実験的根拠を区別する。

### Prune修正後の4更新被覆試験

|モジュール|初期から変化した要素|L2差|
|---|---:|---:|
|first.root|7004|0.00156119512|
|first.prune|530|9.16692565e-05|
|first.fine|1282|0.000370309062|
|first.top|937|0.000289063095|
|first.local_actor|2364|0.000559151869|
|first.selector|1090|0.000521489314|
|second.actor|726|0.00458228636|
|second.scorer|554|0.0059749222|

`coverage_updates.json`参照。短期の分岐被覆と実更新の証拠であり、全形状の候補生成改善やBD-rate改善の証拠ではない。
