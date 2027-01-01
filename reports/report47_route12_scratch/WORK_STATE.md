# Report47 作業状態（2027-01-01、継続中）

ユーザー最新指示：未学習初期化を維持。4–8曲線を最終性能の判定にせず、学習効果があれば追加。固定対照、勾配・更新、良い行動の確率、探索なし開発Validationを優先。大規模再設計・不要な回帰繰返しを避ける。長期訓練は自動開始しない。

## 実装済み（旧ソース1073件は未変更）

- `train.py` + `initialization.py`：R46の既存full runnerをプロセス内で派生。全前処理644062要素を未学習コンストラクタで作り直し、508102要素を学習。42/Route10の重み、BN、Root正規化、Selector scale/offset、Top gate、参照モデルを継承しない。Corpusは旧資産を一時ロードするがForward前に全モジュールを置換することを明記。
- 観測の未使用NaN sentinelの状態等値比較を修正（有限値は厳密、新NaNは拒否）。元の53試験＋NaN1＝54 pass。`tests.py`5件、`direct_scorer_tests.py`3件 pass。旧回帰を不要にやり直さない。
- `direct_scorer.py`：独立オプション。626要素そのまま、Scorerだけslot18の未使用preferred-source0をNative rate入力へ置換（Actor入力は不変）。旧単点proxy出力offsetを除き実測BD利得を直接予測。Source manifest/receiptに別方式を記録。旧`train.py`のRunは同じ入口で継続可能。
- `resume_audit.py`：実CLIによる15状態復元一致、Actual0/追加更新0 (`restored_state_audit.json`)。旧Runの状態ファイル・weightsは不変。
- 未登録4096点PLYのCPU編集/符号化/復号成功。`/data/maejima/log/independent_experiments/report47_unregistered_inference/inference/result.json`、29920bits、teacher_used=false。訓練loot間引きであり未知系列汎化の証拠ではない。

## Run（全CPU。GPUは他ユーザーPID1166711が使用、干渉しない）

親 `/data/maejima/log/20270101/MyNet_train/`。seed247、horizon8、loot1102のみ、9点/曲線。Source guardを壊さないため **train.py/initialization.py/direct_scorer.pyは稼働Runの検証が終わるまで編集しない**。

|ラベル|Run|完了/目標|探索/備考|
|---|---|---|---|
|low|132958|4/4完了|epsilon .26→.08|
|low frozen|133708|4/4完了|同設定、重み不変|
|high|133948|4完了→8へ追加中|epsilon .60→.08、スケジュール/horizon変更なし|
|high frozen|134118|4/4完了|同設定、重み不変|
|rates|135506|2/2完了|highと同探索、LRのみ拡大。greedyはhigh2と完全一致、採用しない|
|direct|142742|2/2完了|DirectBDScorer、highと同LR/探索。greedy評価中|

低LR：first1e-5, actor1e-4, scorer1e-3, obs/adapter/encoder1e-6。rates：first/actor1e-3, scorer1e-3, heads1e-5, adapter/encoder1e-4。全期間学習可能、途中置換なし。

## 確認した実測

すべて**CPU loot訓練フレーム上のgreedy**、正式hybridの4フレーム平均と混ぜない。

|時点|D1%|D2%|J_BD%|
|---|---:|---:|---:|
|未学習初期（旧Scorer）|-.01393932296|-.01315011016|-.01334741336|
|low4|-.10928739715|-.11968519829|-.11188684744|
|high2|-.64922755103|-.62783847891|-.63318574694|
|high4|上と完全一致|上と完全一致|上と完全一致|
|rates2|high2と完全一致|同左|同左|
|low frozen4|初期と完全一致|同左|同左|

high2と4は全9点のPlan/streams/decoded/bits/PSNRも一致 (`greedy2_vs4.json`)。初期→high2は5/9物理出力が変化。初期→low4は9/9。greedy比較は**学習効果の証拠**だが、旧約−4%・未知系列・長期収束は未達。

high2：Encoder主PG非ゼロ382648、実更新373417、norm .003901；全基本6群/追加Actorにも主PGあり。Scorer主PG0で実測BD教師の補助更新。high4まで全11群の実更新確認。head最大4554.19、4/4clip、高分散は残る。

low1はobserver探索0、proposal探索は不適格q1.5だけで追加Actor主PG0。low3のEncoder norm8.6e-8、Adam epsilon支配100%。ただしhigh2は十分大きいので全期間の勾配消失と断定しない。LR拡大でgreedy改善は増えなかった。

high4のScorer：72ペア中50正答（初期同入力も50）、良い22候補中14見逃し（改善なし）。これがdirect opt-inの理由。良い候補の平均Δlogp：high4 +.00018162、rates2 +.00089794、low4 -.00011504。採集中の同じ状態で初期Actorと比較した値、固定入力の最終一括評価ではない。

保存済みの同CPU/同GT品質契約の比較基準：Report41 v6 learned comparisonのloot D1 -3.4891983222 / D2 -3.4408111017。`cpu_comparison_reference.json`で9実測row、native contract7fd3...、quality contract dd1665...、bits一致を確認。**今回新規再評価ではない**。現在のscratchはまだ下回る。

教授C5/C6/No20原文は事前学習の禁止ではなく由来・データ・初期化を明記する要求。97件CSVは旧判定を引継ぎ、解決を増やしていない（1:2件、2:14、3:65、4:9、5:3、6:4）。新経路は現在のユーザー追加条件。旧本文・権利・独立Test等を解決済みにしない。

## 現在走っている追加検証

- high8 train：session **6996**、log `cpu_high_to8.log`、budget220。
- 開発4フレーム after4：session **25678**、log `dev4_after4_launch.log`、output `/data/maejima/log/independent_experiments/report47_cpu_dev4_after4/`。
- 開発4フレーム 未学習初期：session **76230**、log `dev4_initial_launch.log`、output `/data/maejima/log/independent_experiments/report47_cpu_dev4_initial/`。
- direct greedy2：session **52126**、log `greedy_direct_launch.log`、output Run142742/greedy_latest/。

after4開発評価はhigh8訓練とSource lockを競合させないため、`/data/maejima/log/independent_experiments/report47_cpu_validation_source4/`にconfig/submission/sources/runtime_guard/fresh receipt/不変curve_000004.pthをコピーした**読取専用評価ソース**から実行。`evaluation_source.json`に親/sha/学習禁止を記録。新規訓練の初期値ではない。

開発フレーム：longdress1301、loot1152、redandblack1602、soldier0687、各9点。developmentでありTestではない。CPUとhybridを混ぜない。

時間上限の任意質問を非同期送信済み：「約1時間／2–3時間／時刻指定」。回答待ちで作業を止めない。長期訓練は未開始。

## 次にすること

1. 上記4試験を完了まで確認。Directが効果なしなら採用しない。high8も途中評価と最終の両方を保存し、8だけで最終能力を断定しない。
2. high8完了後 `--mode evaluate --checkpoint curve_000008.pth --series loot --output ROOT/greedy_8` でgreedyを確認。追加開発評価の必要性はafter4の成否/時間で判断。
3. `analyze.py`に必要ならdirect optional/greedy_8対応を追加（分析helperはsource seal対象外）。全raw値を保持して図表作成。現実の未計測Validationは補完しない。
4. developmentの初期/after4両軸、各系列を比較。性能目標未達・hybrid未検証・独立Testなしを隠さない。
5. Report47/README/97件台帳を最終更新。`Report47.md`は今は暫定で、§4に結果の追記が必要。source1073のhash再確認。全回帰の不要な再実行はしない。
6. 提出可否/長期実行の判定と**実装済CLIだけ**のコマンドを提示。目標−4到達を保証しない。最新ユーザーは短期改善があれば追加検証を要望している。

初期化/Source整合は達成、学習によるgreedy改善は実測、正式性能到達・一般的収束・全97解決は未達という区別を維持する。


## 最新再開点 2027-01-01T17:37:51.475577

通常Amount highの8曲線完了・greedy8完了。D1−0.649227551/D2−0.627838479で2/4/8の全9点Plan・符号列・復号が一致。high8_physical_behavior.csvでq>=2の基本Stop→Prune、120〜160bits削減を確認。
CPU開発4初期は完了：D1−0.03825958665/D2−0.03505258211。通常high4の開発4はsession25678で最終soldier評価中。正常終了後に全4平均を回収する。
broad Amount（固定二次priorのみ除去、旧ソース不変更）：A165701/F165702。更新0の9点全項目一致、Fの2曲線後モデル/観測state完全不変。A2 greedyはread-only評価source2でD1−0.6661731307/D2−0.9574348859。旧Amountのhigh2より両軸良い。物理結果は /data/maejima/log/independent_experiments/report47_broad_cpu_greedy2/。
Aは4曲線までsession84968で実行中。Fは4完了後、session32440で8へ延長中（cap220）。broad_extension8_plan.jsonでA4 valid/finite＋greedy両軸初期比改善をA8延長条件として宣言。学習率/epsilon等は変えない。正式長期訓練ではない。
A4完了後にgreedy4評価と、immutable curve4のread-only cloneから開発4評価を優先する。通常high8開発のdevelopment8_plan.jsonは未実行。より有望な新Amountの開発評価を優先し、未実行と記す。A4条件成立なら同じhorizon8のまま8へ、最後greedy8。
Report47.md/README.md/COMMANDS.mdを更新中。COMMANDSはCPU追加研究用64計画・正式採用NO-GOを区別。コマンド4種dry-run合格command_checks.json、base64もcpu64_dry_run.json。source1073変更0、旧12資産＋42＋Route10_16の既知hash一致。
97行の新対応列を更新。状態件数は既存判定のまま1:2/2:14/3:65/4:9/5:3/6:4。全件解決としない。
未完：開発4 final、broad4/8 greedyと開発、最終collect_results.py出力（新規dir）、候補確率監査broad、提出判定・commands最終設定、Reportのpending記述更新。GPUは他ユーザー使用、全てCPU。

### 追記：通常Amount開発評価・新しい確率監査
通常Amountの開発4初期/4/8は全て完了。平均D1/D2初期−0.03825958665/−0.03505258211 →4/8とも−0.26394725827/−0.26468075169、J−0.26002602282。4frame全て両軸改善。development4_step36_vs72.jsonはphysical36/36一致、Planhash35/36一致（残りもadd/remove座標同じ）。after8新Actual1。
broad A4は完了（Actual94、curve1..4のnewActual84）。session81588でRun165701/greedy_4評価中。immutable source4 clone作成済み、session19426で /data/maejima/log/independent_experiments/report47_broad_cpu_dev4_after4/ 評価中。A8はgreedy4ゲート通過後、まだ開始していない。F8は完了session32440回収済、Actual55、全更新0。
amount_learning_audit.pyを追加。broad2の全27Amount binが0→7。初回q4探索Amount=(5,3,7)、first_credit−0.0159073、観測coinのみon。良い試行のAdjust bin7が同じepsilon.6/temp1で3.75%→43.7599%の周辺確率へ。探索内は6.25→6.26646%なので、argmax支流の変化を条件分布の鋭い収束と混同しない。good_observer_trace.json、broad2_amount_probability_audit.json。完成Plan全体の確率や単独bin最適性ではない。
broad4_candidate_audit.json：22positive中11増加/4減少、平均Δlogp+.00017087。broad4_scorer_audit.json：positive22中予測非正15（初期16）。
collect_results.pyを拡張：after4/8の通常とbroadの開発グラフも保存。最後にNEW出力dirで実行。runtime_source_check.jsonは補助スクリプト変更後に必要なら再生成（train/init/broadのsealed3sourceは変更なし）。


## 最終回収 2027-01-02 JST
- 上限8のbroad学習・固定対照・開発4の4/8評価を完了。稼働中の本作業の訓練/評価はない。
- broad開発4：4曲線 D1=-0.49318777476763054 / D2=-0.6376735186538651 / J=-0.5293092107391892。8曲線 -0.48965142546779256 / -0.6317318923948263 / -0.525171542199551。選定は4曲線、development_selection.json。Run bestを書換えていない。
- results_final/measurements.json と2枚の比較PNGを作成。Report47/README/COMMANDS/全97台帳を更新。
- cached_cpu.py の独立1曲線（Run234858）は元broad1と全9点・勾配hash・モデル・Optimizer・RNG厳密一致（runtime_equivalence.json）。502.34秒、新Actual23。元496.31秒、新Actual10でwarm条件が違うため公平な全体速度比とは扱わない。
- SR microbenchmarkはcold/warm全4件で出力厳密一致。q1 58.58→0.76秒、q1.75 21.10→0.34秒。全体50%以上短縮は未実証。
- cached_cpu保存復元15状態一致、追加Actual0/更新0（cached_cpu_restored_state_audit.json）。全Run源コード契約一致（final_runtime_contracts.json）。旧1073源コード・14資産不変。
- 正式モデル置換/所定性能/高速性を全て満たすGOは出していない。GPUは他ユーザー使用、CPU診断のみ。旧約−4%未到達、97件全解決ではない。
- 次の追加研究用はcached_cpuの新Run、予定horizon64・まず16曲線上限・3訓練フレーム・Validation8。dry-run済み、自動開始していない。CPU2の初期化済みRun181915はbroad_amount.pyでのみ再開。入口/Native契約を混ぜない。
